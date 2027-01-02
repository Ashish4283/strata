"""Creative4AI MiniLang - Legal: teach MiniLang v2 the language of the law, using LawSap's own data.

Pairs: LawSap's hand-written topic phrasings -> the provisions they point to, topic labels -> provisions,
provision titles -> provision text. Topics are split 70 / 15 / 15: train, dev (picks the best epoch)
and test (reported, never used for any choice). Dev and test queries that also appear word for word
among the training queries are dropped. Retrieval is measured as recall@5 / MRR over all 5,135
provisions. General GooAQ pairs are mixed in so everyday language is not forgotten; STS-B is
re-checked at the end.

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
    n_test, n_dev = len(intents) * 15 // 100, len(intents) * 15 // 100
    test_i, dev_i, train_i = intents[:n_test], intents[n_test:n_test + n_dev], intents[n_test + n_dev:]

    # Training pairs: (query, positive text, conflict keys). Two pairs whose keys overlap never share
    # a batch: phrasings of one topic, or a topic and another of its correct provisions, would
    # otherwise be trained as wrong answers for each other.
    pairs = []
    for t, x in enumerate(train_i):
        gold = [i for i in x["ids"] if i in docs]
        keys = frozenset([f"t:{t}"] + [f"p:{i}" for i in gold])
        for p in x["phrases"] + [x["label"]]:
            for i in gold[:3]:
                pairs.append((p, docs[i]["text"], keys))
    for i, d in docs.items():
        if d["title"]:
            pairs.append((d["title"], d["text"], frozenset([f"p:{i}"])))
    norm = lambda q: " ".join(T.words_of(q))
    train_q = {norm(p[0]) for p in pairs}

    def queries(topics):
        out, dropped = [], 0
        for x in topics:
            gold = {i for i in x["ids"] if i in docs}
            for p in x["phrases"] + [x["label"]]:
                if norm(p) in train_q:
                    dropped += 1
                else:
                    out.append((p, gold))
        return out, dropped

    dev_q, dev_drop = queries(dev_i)
    test_q, test_drop = queries(test_i)
    print(f"{len(docs)} provisions; topics {len(train_i)} train / {len(dev_i)} dev / {len(test_i)} test; "
          f"queries dev {len(dev_q)} test {len(test_q)} (dropped as seen in training: {dev_drop} dev, {test_drop} test)", flush=True)
    sts_test = T.load_sts("test")
    before_dev, before = retrieval(model, tok, docs, dev_q, dev), retrieval(model, tok, docs, test_q, dev)
    print(f"BEFORE  test recall@5 {before[0]:.1f}%  MRR {before[1]:.3f}   (dev MRR {before_dev[1]:.3f})   STS-B test {T.sts_score(model, tok, sts_test, dev):.1f}", flush=True)

    gooaq, _ = T.load_pairs(40_000)
    general = [(q, a, frozenset()) for q, a in gooaq]
    print(f"legal pairs {len(pairs)}, general pairs {len(general)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    bs, best, best_state = 64, before_dev[1], None
    for ep in range(4):
        random.shuffle(pairs)
        batches = pack(pairs, bs)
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
        r = retrieval(model, tok, docs, dev_q, dev)
        print(f"epoch {ep}: {len(batches)} legal batches; dev recall@5 {r[0]:.1f}%  MRR {r[1]:.3f}", flush=True)
        if r[1] > best:
            best, best_state = r[1], {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        sys.exit("no improvement on dev topics; nothing exported")
    model.load_state_dict(best_state)
    after = retrieval(model, tok, docs, test_q, dev)
    sts = T.sts_score(model, tok, sts_test, dev)
    print(f"AFTER   test recall@5 {after[0]:.1f}%  MRR {after[1]:.3f}   (dev MRR {best:.3f})   STS-B test {sts:.1f}", flush=True)

    model.eval().cpu()
    out = model.state_dict()
    header = {**header, "name": header["name"].replace("creative4ai-minilang", "creative4ai-minilang-legal"), "sts_b_test": round(sts, 2),
              "trained_on": header["trained_on"] + "; legal tuning on LawSap topic phrasings and provisions",
              "legal_test": {"recall_at_5": round(after[0], 1), "mrr": round(after[1], 3), "before_recall_at_5": round(before[0], 1),
                             "before_mrr": round(before[1], 3), "queries": len(test_q), "topics": len(test_i)},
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


def pack(pairs, bs, max_open=16):
    """First-fit packing into batches of `bs` whose conflict keys do not overlap."""
    done, open_ = [], []
    for p in pairs:
        for b in open_:
            if not (b[1] & p[2]):
                b[0].append(p)
                b[1].update(p[2])
                if len(b[0]) == bs:
                    done.append(b[0])
                    open_.remove(b)
                break
        else:
            if len(open_) < max_open:
                open_.append(([p], set(p[2])))
    return done


if __name__ == "__main__":
    main()
