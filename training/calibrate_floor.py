"""Measure where a Creative4AI MiniLang model's similarities stop meaning anything, and store that
floor in the model file (header field "min_similarity"). Strata drops semantic hits below it.

Measured on pairs the model can be judged on:
  unrelated  question vs a random other GooAQ answer, STS-B pairs rated <= 0.5 of 5
  related    question vs its own GooAQ answer, STS-B pairs rated >= 4 of 5
  legal      (with --legal) LawSap topic phrasings vs their provisions, and vs random provisions
The floor is the 95th percentile of the unrelated query-vs-document scores: 19 of 20 unrelated
documents fall below it. The script prints how many related pairs stay above it, and the trade-off
at other percentiles. The floor removes noise; it cannot tell apart texts on a neighbouring topic
(a one-word query like "refund" scores 0.3+ against any customer-support note), so callers who
need stricter results pass their own min_score.

    python training/calibrate_floor.py models/creative4ai-minilang.smod [--legal] [--write]
"""
import argparse, json, random, struct, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_creative4ai_minilang as T
from finetune_legal import load_smod

DATA = Path(__file__).resolve().parent / "data"


@torch.no_grad()
def embed(model, tok, texts, dev):
    out = []
    for i in range(0, len(texts), 256):
        out.append(model.embed(*T.batchify(tok, texts[i:i + 256], dev)).float().cpu())
    return torch.cat(out)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--legal", action="store_true", help="also measure LawSap queries vs provisions, and use them for the floor")
    ap.add_argument("--write", action="store_true", help="store the floor in the model file")
    args = ap.parse_args()
    random.seed(7)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = Path(args.model)
    header, sd = load_smod(path)
    tok = T.Tokenizer(header["vocab"])
    cfg = {**T.CFG, **{k: header["config"][k] for k in ["hidden", "layers", "heads", "intermediate", "max_tokens", "eps"]}}
    model = T.Encoder(len(tok.vocab), cfg)
    model.load_state_dict(sd)
    model.to(dev).eval()

    import pyarrow.parquet as pq
    t = pq.read_table(sorted(DATA.glob("gooaq-*.parquet"))[-1]).to_pydict()
    pairs = [(q, a) for q, a in zip(t["question"], t["answer"]) if q and a]
    pairs = random.sample(pairs, 4000)  # about 1 in 5 GooAQ pairs was in training; the unrelated pairs never were
    Q, A = embed(model, tok, [p[0] for p in pairs], dev), embed(model, tok, [p[1] for p in pairs], dev)
    related = (Q * A).sum(-1).tolist()
    perm = list(range(len(pairs)))
    random.shuffle(perm)
    unrelated = (Q * A[perm]).sum(-1).tolist()
    sts = T.load_sts("test")
    lo = [(a, b) for a, b, s in sts if s <= 0.5]
    hi = [(a, b) for a, b, s in sts if s >= 4.0]
    sims = lambda ps: (embed(model, tok, [p[0] for p in ps], dev) * embed(model, tok, [p[1] for p in ps], dev)).sum(-1).tolist()
    sts_lo, sts_hi = sims(lo), sims(hi)

    print(f"{header['name']}")
    print(f"  question vs random answer   p50 {pct(unrelated, 50):.3f}  p95 {pct(unrelated, 95):.3f}  p99 {pct(unrelated, 99):.3f}")
    print(f"  question vs its answer      p5  {pct(related, 5):.3f}  p25 {pct(related, 25):.3f}  p50 {pct(related, 50):.3f}")
    print(f"  STS-B rated <= 0.5          p50 {pct(sts_lo, 50):.3f}  p95 {pct(sts_lo, 95):.3f}   ({len(sts_lo)} pairs)")
    print(f"  STS-B rated >= 4            p5  {pct(sts_hi, 5):.3f}  p50 {pct(sts_hi, 50):.3f}   ({len(sts_hi)} pairs)")
    noise = unrelated
    rel = related
    if args.legal:
        docs = json.load(open(DATA / "lawsap-provisions.json", encoding="utf-8"))
        intents = json.load(open(DATA / "lawsap-intents.json", encoding="utf-8"))
        ids = list(docs)
        D = embed(model, tok, [docs[i]["text"] for i in ids], dev)
        pos = {i: n for n, i in enumerate(ids)}
        qs, gold = [], []
        for x in intents:
            g = [pos[i] for i in x["ids"] if i in pos]
            for p in x["phrases"] + [x["label"]]:
                if g:
                    qs.append(p)
                    gold.append(g)
        S = embed(model, tok, qs, dev) @ D.T
        legal_rel = [max(S[r, g].tolist()) for r, g in enumerate(gold)]
        legal_noise = [S[r, random.randrange(len(ids))].item() for r in range(len(qs)) for _ in range(5)]
        print(f"  legal query vs random provision  p50 {pct(legal_noise, 50):.3f}  p95 {pct(legal_noise, 95):.3f}")
        print(f"  legal query vs its provision     p5  {pct(legal_rel, 5):.3f}  p25 {pct(legal_rel, 25):.3f}  p50 {pct(legal_rel, 50):.3f}"
              "   (includes topics the legal model was tuned on)")
        noise, rel = legal_noise, legal_rel
    print("  candidate floors (unrelated cut / related kept):")
    for q in (90, 95, 97.5, 99):
        f = pct(noise, q)
        print(f"    p{q:<4} {f:.3f}   cuts {sum(x < f for x in noise) / len(noise):6.1%}   keeps {sum(x >= f for x in rel) / len(rel):6.1%}")
    floor = round(pct(noise, 95), 3)
    kept = sum(x >= floor for x in rel) / len(rel)
    cut = sum(x < floor for x in noise) / len(noise)
    print(f"floor {floor}: cuts {cut:.1%} of unrelated documents, keeps {kept:.1%} of related ones")

    if args.write:
        b = path.read_bytes()
        hl = struct.unpack("<I", b[8:12])[0]
        h = json.loads(b[12:12 + hl])
        h["min_similarity"] = floor
        h["min_similarity_method"] = "95th percentile of query-vs-unrelated-document similarity" + (" (LawSap)" if args.legal else " (GooAQ)")
        nh = json.dumps(h).encode()
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(b"STRATAM1" + struct.pack("<I", len(nh)) + nh + b[12 + hl:])
        tmp.replace(path)
        print(f"wrote min_similarity {floor} into {path}")


if __name__ == "__main__":
    main()
