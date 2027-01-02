"""Train Creative4AI MiniLang from scratch: our tokenizer, our architecture, our weights.

Nothing pre-trained is used. Steps:
  1. learn a WordPiece vocabulary from the training text (our own algorithm, below)
  2. build a small BERT-style encoder with random weights
  3. pre-train it with masked-language modelling on the training sentences
  4. train sentence embeddings contrastively on NLI pairs (entailment = similar,
     contradiction = hard negative, other sentences in the batch = negatives)
  5. measure on the STS benchmark, export models/creative4ai-minilang.smod for Strata's Rust runtime

Data (v2): AllNLI (SNLI CC BY-SA 4.0 + MultiNLI), GooAQ question->answer pairs (Apache-2.0),
Stack Exchange duplicate-question titles (CC BY-SA 4.0). STS-B (dev/test) only for evaluation.
PyTorch is only the training tool; inference is Strata's own Rust code (src/model.rs).

    python training/train_creative4ai_minilang.py [--quick]
"""
import argparse, collections, csv, gzip, json, math, random, struct, sys, time, unicodedata
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT.parent / "models"
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
CFG = dict(vocab=16000, hidden=256, layers=4, heads=4, intermediate=1024, max_tokens=128, eps=1e-12)

# ------------------------------------------------------------------ tokenizer (mirrors src/model.rs exactly)
FROM = "àáâãäåāăąçćĉċčďđèéêëēĕėęěĝğġģĥħìíîïĩīĭįıĵķĺļľŀłñńņňòóôõöøōŏőŕŗřśŝşšţťŧùúûüũūŭůűųŵýÿŷźżž"
TO = "aaaaaaaaacccccddeeeeeeeeegggghhiiiiiiiiijklllllnnnnooooooooorrrsssstttuuuuuuuuuuwyyyzzz"
assert len(FROM) == len(TO), "accent table: every letter in FROM needs exactly one letter in TO"
FOLD = dict(zip(FROM, TO))
RUST_WS = set("\t\n\x0b\x0c\r\x85")


def is_punct(c):
    u = ord(c)
    return (33 <= u <= 47 or 58 <= u <= 64 or 91 <= u <= 96 or 123 <= u <= 126 or 0x2000 <= u <= 0x206F
            or 0x3000 <= u <= 0x303F or 0xFF01 <= u <= 0xFF0F or c in "¡§«¶·»¿")


def is_cjk(c):
    u = ord(c)
    return (0x4E00 <= u <= 0x9FFF or 0x3400 <= u <= 0x4DBF or 0x20000 <= u <= 0x2A6DF or 0xF900 <= u <= 0xFAFF
            or 0x2F800 <= u <= 0x2FA1F)


def words_of(text):
    clean = []
    for c in text:
        if c in "\0\ufffd" or (unicodedata.category(c) == "Cc" and c not in RUST_WS):
            continue
        if is_cjk(c):
            clean += [" ", c, " "]
            continue
        for l in c.lower():
            if 0x300 <= ord(l) <= 0x36F:
                continue
            clean.append(FOLD.get(l, l))
    out = []
    for w in "".join(clean).split():
        cur = ""
        for c in w:
            if is_punct(c):
                if cur:
                    out.append(cur)
                    cur = ""
                out.append(c)
            else:
                cur += c
        if cur:
            out.append(cur)
    return out


class Tokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.ids = {w: i for i, w in enumerate(vocab)}
        self.cls, self.sep, self.unk, self.pad, self.mask = (self.ids[x] for x in ["[CLS]", "[SEP]", "[UNK]", "[PAD]", "[MASK]"])

    def encode(self, text, max_tokens=CFG["max_tokens"]):
        ids = [self.cls]
        limit = max_tokens - 1
        for w in words_of(text):
            if len(ids) >= limit:
                break
            if len(w) > 100:
                ids.append(self.unk)
                continue
            pieces, start, ok = [], 0, True
            while start < len(w):
                end, found = len(w), None
                while start < end:
                    s = w[start:end] if start == 0 else "##" + w[start:end]
                    if s in self.ids:
                        found = self.ids[s]
                        break
                    end -= 1
                if found is None:
                    ok = False
                    break
                pieces.append(found)
                start = end
            if not ok:
                ids.append(self.unk)
                continue
            for p in pieces:
                if len(ids) >= limit:
                    break
                ids.append(p)
        ids.append(self.sep)
        return ids


def learn_vocab(sentences, size):
    """Our WordPiece vocabulary learner: every character (as a word start and as a ## piece), then
    the substrings that save the most characters (frequency x length), whole words first."""
    words = collections.Counter(w for s in sentences for w in words_of(s))
    chars = collections.Counter()
    pieces = collections.Counter()
    for w, f in words.items():
        for i, c in enumerate(w):
            chars[c if i == 0 else "##" + c] += f
        if len(w) > 1:
            pieces[w] += f * len(w) * 2  # whole words are worth most
        for i in range(len(w)):
            for j in range(i + 2, min(len(w), i + 8) + 1):
                if i == 0 and j == len(w):
                    continue
                pieces[w[i:j] if i == 0 else "##" + w[i:j]] += f * (j - i)
    vocab = list(SPECIALS) + [c for c, f in chars.most_common() if f >= 3]
    seen = set(vocab)
    for p, _ in pieces.most_common():
        if len(vocab) >= size:
            break
        if p not in seen:
            vocab.append(p)
            seen.add(p)
    return vocab


# ------------------------------------------------------------------ model (tensor names match src/model.rs)
class Layer(nn.Module):
    def __init__(self, d, h, di, eps):
        super().__init__()
        self.h = h
        self.attention = nn.Module()
        self.attention.self = nn.Module()
        self.attention.self.query, self.attention.self.key, self.attention.self.value = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.attention.output = nn.Module()
        self.attention.output.dense, self.attention.output.LayerNorm = nn.Linear(d, d), nn.LayerNorm(d, eps=eps)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(d, di)
        self.output = nn.Module()
        self.output.dense, self.output.LayerNorm = nn.Linear(di, d), nn.LayerNorm(d, eps=eps)

    def forward(self, x, pad_mask):
        b, n, d = x.shape
        s = self.attention.self
        split = lambda t: t.view(b, n, self.h, d // self.h).transpose(1, 2)
        q, k, v = split(s.query(x)), split(s.key(x)), split(s.value(x))
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=pad_mask[:, None, None, :], dropout_p=0.1 if self.training else 0.0)
        att = att.transpose(1, 2).reshape(b, n, d)
        a = self.attention.output.LayerNorm(x + F.dropout(self.attention.output.dense(att), 0.1, self.training))
        f = self.output.dense(F.gelu(self.intermediate.dense(a)))
        return self.output.LayerNorm(a + F.dropout(f, 0.1, self.training))


class Encoder(nn.Module):
    def __init__(self, vocab_size, c):
        super().__init__()
        d = c["hidden"]
        self.embeddings = nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(vocab_size, d)
        self.embeddings.position_embeddings = nn.Embedding(c["max_tokens"], d)
        self.embeddings.token_type_embeddings = nn.Embedding(1, d)
        self.embeddings.LayerNorm = nn.LayerNorm(d, eps=c["eps"])
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([Layer(d, c["heads"], c["intermediate"], c["eps"]) for _ in range(c["layers"])])
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, ids, mask):
        e = self.embeddings
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = e.word_embeddings(ids) + e.position_embeddings(pos)[None] + e.token_type_embeddings.weight[0]
        x = F.dropout(e.LayerNorm(x), 0.1, self.training)
        for layer in self.encoder.layer:
            x = layer(x, mask)
        return x

    def embed(self, ids, mask):
        h = self.forward(ids, mask)
        m = mask.unsqueeze(-1).float()
        return F.normalize((h * m).sum(1) / m.sum(1), dim=-1)


_ENC = {}


def batchify(tok, texts, device):
    enc = []
    for t in texts:
        e = _ENC.get(t)
        if e is None:
            e = _ENC[t] = tok.encode(t)
        enc.append(e)
    n = max(map(len, enc))
    ids = torch.full((len(enc), n), tok.pad, dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, : len(e)] = torch.tensor(e)
    return ids.to(device), (ids != tok.pad).to(device)


# ------------------------------------------------------------------ data
def load_nli():
    rows = list(csv.DictReader(gzip.open(DATA / "AllNLI.tsv.gz", "rt", encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    train = [r for r in rows if r["split"] == "train"]
    by_anchor = collections.defaultdict(lambda: {"entailment": set(), "contradiction": set()})
    for r in train:
        if r["label"] in ("entailment", "contradiction"):
            by_anchor[r["sentence1"]][r["label"]].add(r["sentence2"])
    triples = []
    for a, d in by_anchor.items():
        if d["entailment"] and d["contradiction"]:
            for p in sorted(d["entailment"]):
                triples.append((a, p, random.choice(sorted(d["contradiction"]))))
    sentences = sorted({r["sentence1"] for r in train} | {r["sentence2"] for r in train})
    return sentences, triples


def load_pairs(n_gooaq=600_000):
    import pyarrow.parquet as pq
    g = []
    for f in sorted(DATA.glob("gooaq-*.parquet")):
        t = pq.read_table(f).to_pydict()
        g += list(zip(t["question"], t["answer"]))
    random.shuffle(g)
    g = [(q, a) for q, a in g[:n_gooaq] if q and a]
    t = pq.read_table(DATA / "se-title-title.parquet").to_pydict()
    se = [(a, b) for a, b in zip(t["title1"], t["title2"]) if a and b and a != b]
    return g, se


def load_sts(split):
    rows = csv.reader(gzip.open(DATA / "stsbenchmark.tsv.gz", "rt", encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)
    next(rows)
    return [(r[6], r[7], float(r[5])) for r in rows if r[0] == split]


@torch.no_grad()
def sts_score(model, tok, pairs, device):
    model.eval()
    sims = []
    for i in range(0, len(pairs), 256):
        chunk = pairs[i:i + 256]
        a = model.embed(*batchify(tok, [p[0] for p in chunk], device))
        b = model.embed(*batchify(tok, [p[1] for p in chunk], device))
        sims += (a * b).sum(-1).tolist()
    model.train()
    return spearmanr(sims, [p[2] for p in pairs]).correlation * 100


# ------------------------------------------------------------------ training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline")
    ap.add_argument("--mlm-epochs", type=float, default=1)
    ap.add_argument("--nli-epochs", type=int, default=2)
    args = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    sentences, triples = load_nli()
    gooaq, se = load_pairs(20000 if args.quick else 600_000)
    if args.quick:
        sentences, triples, se = sentences[:20000], triples[:20000], se[:20000]
    print(f"pairs: {len(gooaq)} GooAQ question/answer, {len(se)} Stack Exchange duplicates", flush=True)
    # Language pre-training sees every kind of text the model will meet. load_nli returns the
    # sentences sorted (for a repeatable order), so shuffle before cutting: a plain slice would
    # keep only sentences starting with "A".
    random.shuffle(sentences)
    sentences = sentences[: 400_000 if not args.quick else 20000] + [x for p in gooaq[:300_000] for x in p] + [x for p in se for x in p]
    print(f"{len(sentences)} sentences, {len(triples)} training triples, device {dev}", flush=True)

    vocab = learn_vocab(sentences, CFG["vocab"])
    tok = Tokenizer(vocab)
    unk = sum(i == tok.unk for s in sentences[:5000] for i in tok.encode(s)) / sum(len(tok.encode(s)) for s in sentences[:5000])
    print(f"vocabulary {len(vocab)} pieces, unknown-token rate {unk:.3%} ({time.time()-t0:.0f}s)", flush=True)

    model = Encoder(len(vocab), CFG).to(dev)
    print(f"parameters {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    dev_sts, test_sts = load_sts("dev"), load_sts("test")
    print(f"STS-B dev before training (random weights): {sts_score(model, tok, dev_sts, dev):.1f}", flush=True)

    # 1) masked-language pre-training
    head = nn.Linear(CFG["hidden"], len(vocab)).to(dev)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=5e-4, weight_decay=0.01)
    bs = 128
    steps = int(len(sentences) * args.mlm_epochs / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=max(steps, 1), pct_start=0.06)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    for step in range(steps):
        batch = random.sample(sentences, bs)
        ids, mask = batchify(tok, batch, dev)
        labels = ids.clone()
        sel = (torch.rand(ids.shape, device=dev) < 0.15) & mask & (ids != tok.cls) & (ids != tok.sep)
        labels[~sel] = -100
        r = torch.rand(ids.shape, device=dev)
        inp = ids.clone()
        inp[sel & (r < 0.8)] = tok.mask
        rnd = sel & (r >= 0.8) & (r < 0.9)
        inp[rnd] = torch.randint(len(SPECIALS), len(vocab), (int(rnd.sum()),), device=dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            hid = model(inp, mask)[sel]  # only the masked positions need the vocabulary layer
            loss = F.cross_entropy(head(hid).float(), labels[sel])
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"mlm step {step}/{steps} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
    print(f"STS-B dev after language pre-training: {sts_score(model, tok, dev_sts, dev):.1f}", flush=True)

    # 2) contrastive sentence-embedding training (in-batch negatives + hard negatives)
    bs = 128 if not args.quick else 64
    def make_batches():
        out = []
        for data, kind in [(triples, "nli"), (gooaq, "pair"), (se, "pair")]:
            d = data[:]
            random.shuffle(d)
            out += [(kind, d[i:i + bs]) for i in range(0, len(d) - bs + 1, bs)]
        random.shuffle(out)
        return out

    steps_per_epoch = len(make_batches())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=max(steps_per_epoch * args.nli_epochs, 1), pct_start=0.1)
    best, best_state = -1.0, None
    for ep in range(args.nli_epochs):
        for i, (kind, b) in enumerate(make_batches()):
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                a = model.embed(*batchify(tok, [x[0] for x in b], dev))
                others = [x[1] for x in b] + ([x[2] for x in b] if kind == "nli" else [])
                pn = model.embed(*batchify(tok, others, dev))
            logits = (a.float() @ pn.float().T) * 20.0
            loss = F.cross_entropy(logits, torch.arange(len(b), device=dev))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if i % 500 == 0:
                print(f"nli epoch {ep} step {i}/{steps_per_epoch} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
        s = sts_score(model, tok, dev_sts, dev)
        print(f"epoch {ep}: STS-B dev {s:.1f}", flush=True)
        if s > best:
            best, best_state = s, {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:  # --nli-epochs 0 keeps the pre-trained weights
        model.load_state_dict(best_state)
    test = sts_score(model, tok, test_sts, dev)
    print(f"FINAL STS-B test (Spearman x100): {test:.1f}   (dev best {best:.1f})", flush=True)
    # Retrieval sanity check on support-style questions (not used for training).
    docs = ["The customer wants their money back for the yearly subscription", "How do I change my login credentials?",
            "Our office is closed on national holidays", "Shipping to Europe takes about a week"]
    qs = ["refund annual plan", "forgot password", "are you open on Christmas", "delivery time to Germany"]
    with torch.no_grad():
        model.eval()
        D = model.embed(*batchify(tok, docs, dev)); Q = model.embed(*batchify(tok, qs, dev))
        hits = (Q @ D.T).argmax(1).tolist()
    print(f"support check: {sum(h == i for i, h in enumerate(hits))}/4 correct {hits}", flush=True)

    # 3) export for Strata's Rust runtime
    OUT.mkdir(exist_ok=True)
    model.eval().cpu()
    sd = model.state_dict()
    names = list(sd)
    header = {"name": "creative4ai-minilang-v3" + ("-quick" if args.quick else ""), "license": "Creative4AI proprietary (trained from scratch by Creative4AI)",
              "trained_on": "AllNLI (SNLI + MultiNLI), GooAQ, Stack Exchange duplicates; evaluated on STS-B", "sts_b_test": round(test, 2),
              "config": {**{k: CFG[k] for k in ["hidden", "layers", "heads", "intermediate", "max_tokens", "eps"]}, "max_pos": CFG["max_tokens"], "lowercase": True},
              "vocab": vocab, "tensors": [[n, list(sd[n].shape)] for n in names]}
    h = json.dumps(header).encode()
    path = OUT / ("creative4ai-minilang-quick.smod" if args.quick else "creative4ai-minilang.smod")
    with open(path, "wb") as f:
        f.write(b"STRATAM1" + struct.pack("<I", len(h)) + h)
        for n in names:
            f.write(sd[n].float().numpy().astype("<f2").tobytes())
    ref = []
    with torch.no_grad():
        for s in ["How do I change my login credentials?", "forgot password", "Café crème brûlée, naïve résumé!",
                  "Mañana el niño comerá più crème; Łódź, Škoda, ŧest", "A man is playing a guitar.",
                  "Strata is a database for AI agents. " * 40]:
            ids = tok.encode(s)
            t = torch.tensor([ids])
            ref.append({"text": s, "ids": ids, "embedding": [round(x, 6) for x in model.embed(t, torch.ones_like(t, dtype=torch.bool))[0].tolist()]})
    json.dump(ref, open(path.with_suffix(".reference.json"), "w"))
    print(f"wrote {path} ({path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.0f}s total", flush=True)


if __name__ == "__main__":
    main()
