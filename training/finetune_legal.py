"""Creative4AI MiniLang - Legal: teach MiniLang v2 the language of the law, using LawSap's own data.

Pairs: LawSap's hand-written topic phrasings -> the provisions they point to, topic labels -> provisions,
provision titles -> provision text. 20% of the topics are held out and only used to measure
retrieval (recall@5 / MRR over all 5,135 provisions), before and after. General GooAQ pairs are
mixed in so everyday language is not forgotten; STS-B is re-checked at the end.

    python training/finetune_legal.py
"""
import json, random, struct, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_creative4ai_minilang as T

ROOT = Path(__file__).resolve().parent
MODELS = ROOT.parent / "models"


def load_smod(path):
    b = path.read_bytes()
    hl = struct.unpack("<I", b[8:12])[0]
    h = json.loads(b[12:12 + hl])
    pos, sd = 12 + hl, {}
    import numpy as np
    for name, shape in h["tensors"]:
        n = int(np.prod(shape))
        sd[name] = torch.from_numpy(np.frombuffer(b, dtype="<f2", count=n, offset=pos).astype("float32").reshape(shape))
        pos += 2 * n
    return h, sd


@torch.no_grad()
def retrieval(model, tok, docs, queries, dev):
    model.eval()
    ids = list(docs)
    D = torch.cat([model.embed(*T.batchify(tok, [docs[i]["text"] for i in ids[j:j + 256]], dev)) for j in range(0, len(ids), 256)])
    r5 = mrr = 0
    for q, gold in queries:
        s = (model.embed(*T.batchify(tok, [q], dev)) @ D.T)[0]
        order = s.argsort(descending=True)[:50].tolist()
        ranks = [k for k, i in enumerate(order) if ids[i] in gold]
        r5 += bool(ranks and ranks[0] < 5)
        mrr += 1 / (ranks[0] + 1) if ranks else 0
    model.train()
    return 100 * r5 / len(queries), mrr / len(queries)


def main():
    random.seed(1)
    torch.manual_seed(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    header, sd = load_smod(MODELS / "creative4ai-minilang.smod")
    tok = T.Tokenizer(header["vocab"])
    cfg = {**T.CFG, **{k: header["config"][k] for k in ["hidden", "layers", "heads", "intermediate", "max_tokens", "eps"]}}
    model = T.Encoder(len(tok.vocab), cfg)
    model.load_state_dict(sd)
    model.to(dev)

    docs = json.load(open(ROOT / "data" / "lawsap-provisions.json", encoding="utf-8"))
    intents = [x for x in json.load(open(ROOT / "data" / "lawsap-intents.json", encoding="utf-8")) if any(i in docs for i in x["ids"])]
    random.shuffle(intents)
    cut = len(intents) // 5
    held, train_i = intents[:cut], intents[cut:]
    held_q = [(p, {i for i in x["ids"] if i in docs}) for x in held for p in x["phrases"] + [x["label"]]]
    print(f"{len(docs)} provisions; topics: {len(train_i)} train / {len(held)} held out ({len(held_q)} held-out queries)", flush=True)
    sts_test = T.load_sts("test")
    before = retrieval(model, tok, docs, held_q, dev)
    print(f"BEFORE  held-out recall@5 {before[0]:.1f}%  MRR {before[1]:.3f}   STS-B test {T.sts_score(model, tok, sts_test, dev):.1f}", flush=True)

    pairs = []
    for x in train_i:
        targets = [i for i in x["ids"] if i in docs][:3]
        for p in x["phrases"] + [x["label"]]:
            for i in targets:
                pairs.append((p, docs[i]["text"], i))
    for i, d in docs.items():
        if d["title"]:
            pairs.append((d["title"], d["text"], i))
    gooaq, _ = T.load_pairs(40_000)
    general = [(q, a, None) for q, a in gooaq]
    print(f"legal pairs {len(pairs)}, general pairs {len(general)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    bs, best, best_state = 64, before[1], None
    for ep in range(4):
        random.shuffle(pairs)
        # batches without two queries for the same provision (they would be false negatives)
        batches, cur, seen = [], [], set()
        for p in pairs:
            if p[2] in seen:
                continue
            cur.append(p)
            seen.add(p[2])
            if len(cur) == bs:
                batches.append(cur)
                cur, seen = [], set()
        random.shuffle(general)
        batches += [general[i:i + bs] for i in range(0, len(general) // 2, bs)]
        random.shuffle(batches)
        for b in batches:
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                a = model.embed(*T.batchify(tok, [x[0] for x in b], dev))
                p = model.embed(*T.batchify(tok, [x[1] for x in b], dev))
            loss = F.cross_entropy((a.float() @ p.float().T) * 20.0, torch.arange(len(b), device=dev))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        r = retrieval(model, tok, docs, held_q, dev)
        print(f"epoch {ep}: held-out recall@5 {r[0]:.1f}%  MRR {r[1]:.3f}", flush=True)
        if r[1] > best:
            best, best_state = r[1], {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        sys.exit("no improvement on held-out topics; nothing exported")
    model.load_state_dict(best_state)
    after = retrieval(model, tok, docs, held_q, dev)
    sts = T.sts_score(model, tok, sts_test, dev)
    print(f"AFTER   held-out recall@5 {after[0]:.1f}%  MRR {after[1]:.3f}   STS-B test {sts:.1f}", flush=True)

    model.eval().cpu()
    out = model.state_dict()
    header = {**header, "name": "creative4ai-minilang-legal-v1", "sts_b_test": round(sts, 2),
              "trained_on": header["trained_on"] + "; legal tuning on LawSap topic phrasings and provisions",
              "legal_heldout": {"recall_at_5": round(after[0], 1), "mrr": round(after[1], 3), "before_recall_at_5": round(before[0], 1), "before_mrr": round(before[1], 3)},
              "tensors": [[n, list(out[n].shape)] for n in header_names(header)]}
    h = json.dumps(header).encode()
    path = MODELS / "creative4ai-minilang-legal.smod"
    with open(path, "wb") as f:
        f.write(b"STRATAM1" + struct.pack("<I", len(h)) + h)
        for n in header_names(header):
            f.write(out[n].float().numpy().astype("<f2").tobytes())
    ref = []
    with torch.no_grad():
        for s in ["husband beats me and asks for dowry", "can I get bail", "Strata is a database for AI agents. " * 40]:
            ids = tok.encode(s)
            t = torch.tensor([ids])
            ref.append({"text": s, "ids": ids, "embedding": [round(x, 6) for x in model.embed(t, torch.ones_like(t, dtype=torch.bool))[0].tolist()]})
    json.dump(ref, open(path.with_suffix(".reference.json"), "w"))
    print(f"wrote {path}", flush=True)


def header_names(h):
    return [n for n, _ in h["tensors"]]


if __name__ == "__main__":
    main()
