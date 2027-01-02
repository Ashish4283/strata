"""Creative4AI MiniLang harness: score models on real LawSap questions, so every version is compared by numbers.

For each model it starts a private Strata on a scratch folder, loads every LawSap act provision
(the same documents the live site uses), asks each question in legal_questions.jsonl and checks
where the right section lands. It reports, per model:
  meaning   - Strata search by meaning alone
  words     - Strata keyword (BM25) search alone (same for every model; the floor to beat)
  hybrid    - Strata words + meaning
  lawsap    - LawSap's own library search (hand-made phrases + synonyms), without and with meaning,
              exactly as production merges them (needs --lawsap)
Scores: hit@1, hit@3, hit@10 (share of questions with a right section in the top 1/3/10), MRR.

    python harness.py --models ../models/creative4ai-minilang-legal.smod ../models/creative4ai-minilang.smod none
                      [--lawsap C:/Projects/lawsap-strata] [--show]

"none" runs without a model (hash embedder). Results go to harness/results/<time>.json.
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STRATA = os.path.join(HERE, "..", "..", "target", "release", "strata.exe" if os.name == "nt" else "strata")
PORT = 7099


def call(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def provisions(root):
    data = os.path.join(root, "server", "data")
    acts = {os.path.basename(f)[:-5]: json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(data, "acts", "*.json")))}
    acts["cpc"] = json.load(open(os.path.join(data, "cpc.json"), encoding="utf-8"))
    for a, d in acts.items():   # same text as tools/strata-index-acts.py in LawSap
        for lid, it in d["items"].items():
            if it.get("kind") == "order" or it.get("repealed"):
                continue
            title = it.get("title") or ""
            ctx = [x for x in [it.get("group"), it.get("chapter") or it.get("part") or it.get("division")] if x]
            body = " ".join(p if isinstance(p, str) else json.dumps(p, ensure_ascii=False) for p in it.get("paras") or [])
            text = ". ".join([title] + ctx + [body])[:1500]
            if text.strip():
                yield {"id": lid if a == "cpc" else f"{a}:{lid}", "act": a, "title": title, "text": text}


def score(ranked, right):
    rank = next((i + 1 for i, x in enumerate(ranked) if x in right), None)
    return {"rank": rank, "h1": rank == 1, "h3": bool(rank and rank <= 3), "h10": bool(rank and rank <= 10), "rr": 1 / rank if rank else 0}


def summary(rows):
    n = len(rows)
    return {k: round(sum(r[k] for r in rows) / n, 3) for k in ("h1", "h3", "h10", "rr")}


def meaning_cut(rows):   # the live LawSap cutoff (server/index.js meaningIds)
    cut = max(0.42, (rows[0]["score"] if rows else 0) - 0.06)
    return [r["doc"]["id"] for r in rows if r["score"] >= cut]


def run_model(model, docs, questions):
    folder = tempfile.mkdtemp(prefix="minilang-harness-")
    env = dict(os.environ, STRATA_MODEL=model)
    p = subprocess.Popen([STRATA, "serve", folder, "--port", str(PORT), "--redis-port", str(PORT + 1)], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                st = call("/api/stats"); break
            except Exception:
                time.sleep(0.2)
        else:
            sys.exit("Strata did not start")
        call("/api/index", {"coll": "law", "path": "text", "text": True})
        t = time.time()
        for i in range(0, len(docs), 256):
            call("/api/insert", {"coll": "law", "doc": docs[i:i + 256]})
        load_s = time.time() - t
        out, times = [], []
        for q in questions:
            got = {}
            for mode in ("semantic", "keyword", "hybrid"):
                t = time.time()
                r = call("/api/search", {"coll": "law", "path": "text", "query": q["q"], "k": 30, "mode": mode})
                times.append(time.time() - t)
                got[mode] = r["rows"]
            out.append(got)
        return st["embedder"], load_s, sum(times) / len(times) * 1000, out
    finally:
        try:
            call("/api/shutdown", {})
            p.wait(10)
        except Exception:
            p.kill()
        shutil.rmtree(folder, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--lawsap", default="C:/Projects/lawsap-strata", help="a LawSap checkout (acts + server/library.js)")
    ap.add_argument("--questions", default=os.path.join(HERE, "legal_questions.jsonl"))
    ap.add_argument("--show", action="store_true", help="print each question's result")
    a = ap.parse_args()
    questions = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    docs = list(provisions(a.lawsap))
    lib = os.path.join(a.lawsap, "server", "library.js")
    print(f"{len(questions)} questions, {len(docs)} provisions\n")
    report, table = {"questions": len(questions), "provisions": len(docs), "models": {}}, []
    for model in a.models:
        name, load_s, ms, got = run_model(model if model == "none" else os.path.abspath(model), docs, questions)
        res = {}
        for mode, key in (("semantic", "meaning"), ("keyword", "words"), ("hybrid", "hybrid")):
            res[key] = [score([r["doc"]["id"] for r in g[mode]], set(q["ids"])) for g, q in zip(got, questions)]
        if os.path.exists(lib):
            tmp = tempfile.mkdtemp()
            inp, outp = os.path.join(tmp, "in.json"), os.path.join(tmp, "out.json")
            json.dump([{"q": q["q"], "meaning": meaning_cut(g["semantic"])} for g, q in zip(got, questions)], open(inp, "w"))
            subprocess.run(["node", os.path.join(HERE, "lawsap_search.mjs"), lib, inp, outp], check=True, cwd=os.path.dirname(lib))
            ls = json.load(open(outp))
            res["lawsap old"] = [score(x["old"], set(q["ids"])) for x, q in zip(ls, questions)]
            res["lawsap + meaning"] = [score(x["new"], set(q["ids"])) for x, q in zip(ls, questions)]
            shutil.rmtree(tmp)
        report["models"][name] = {"file": model, "load_seconds": round(load_s, 1), "search_ms": round(ms, 1),
                                  "scores": {k: summary(v) for k, v in res.items()},
                                  "per_question": [{"q": q["q"], **{k: res[k][i]["rank"] for k in res}} for i, q in enumerate(questions)]}
        for k, v in res.items():
            table.append((name, k, summary(v)))
        print(f"{name}: loaded in {load_s:.0f}s, {ms:.1f} ms a search")
        if a.show:
            for row in report["models"][name]["per_question"]:
                print("  ", "  ".join(f"{k}={row[k] or '-'}" for k in res), " ", row["q"])
    print(f"\n{'model':34} {'search':18} hit@1  hit@3  hit@10  MRR")
    for name, k, s in table:
        print(f"{name:34} {k:18} {s['h1']:.2f}   {s['h3']:.2f}   {s['h10']:.2f}    {s['rr']:.2f}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", time.strftime("%Y%m%d-%H%M%S") + ".json")
    json.dump(report, open(path, "w", encoding="utf-8"), indent=1)
    print("\nsaved", path)


if __name__ == "__main__":
    main()
