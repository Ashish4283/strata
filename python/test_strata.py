"""Tests for the Python package. Run: python python/test_strata.py"""
import math, os, random, shutil, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__))
import strata

d = tempfile.mkdtemp(prefix="strata-py-")
try:
    db = strata.open(d)
    ids = db.insert("people", [{"name": "Ada", "age": 36}, {"name": "Alan", "age": 41}])
    assert ids == [0, 1], ids
    db.index("people", "age")
    assert [x[1]["name"] for x in db.find("people", {"age": (">", 40)})] == ["Alan"]
    db.update("people", 0, {"name": "Ada", "age": 37})
    assert [v["age"] for _, v in db.history("people", 0)] == [36, 37]
    assert db.get("people", 99) is None
    try:
        db.insert("bad name!", {})
        raise SystemExit("expected an error")
    except strata.StrataError as e:
        assert e.status == 400

    random.seed(1)
    db.vector_index("memories", "embedding")
    for i in range(300):
        a = i / 300 * 2 * math.pi
        db.remember(f"memory {i}", [math.cos(a), math.sin(a), 0.1], topic="even" if i % 2 == 0 else "odd")
    best = db.recall([1, 0, 0.1], k=3)
    assert best[0]["text"] == "memory 0", best[0]
    assert all(m["topic"] == "odd" for m in db.recall([1, 0, 0.1], k=3, where={"topic": "odd"}))

    db.kv.set("session", "active", ex=60)
    assert db.kv.get("session") == "active" and 0 < db.kv.ttl("session") <= 60
    assert db.kv.incr("hits", 5) == 5
    db.kv.hset("user:1", {"name": "Ada"})
    assert db.kv.hgetall("user:1") == {"name": "Ada"}

    # text-only memories: Strata embeds them itself (Creative4AI MiniLang if installed, else hashing)
    embedder = db.stats()["embedder"]
    db.remember("The customer asked for a refund on the annual plan", coll="notes", user="u1")
    db.remember("Password reset link was sent", coll="notes", user="u2")
    db.remember("Annual plan refunds take five business days", coll="notes", user="u1")
    hits = db.recall("refund annual plan", k=2, coll="notes")
    assert {h["user"] for h in hits} == {"u1"}, hits
    assert all(h["user"] == "u2" for h in db.recall("refund", k=5, coll="notes", where={"user": "u2"}))
    # nothing in the notes is about the weather: the similarity floor leaves no semantic hit
    assert db.search("notes", "weather forecast for Paris", mode="semantic") == [], (embedder, db.search("notes", "weather forecast for Paris", mode="semantic"))
    assert db.search("notes", "refund", mode="semantic", min_score=0.99) == []
    kw = db.search("notes", "password", mode="keyword")
    assert len(kw) == 1 and "Password" in kw[0][2]["text"]
    if embedder != "hash":  # meaning, not words: no note says "money back"
        top = db.search("notes", "how do I get my money back", k=1, mode="semantic")
        assert top and "refund" in top[0][2]["text"].lower(), top
    for i in range(30):
        db.insert("many", {"n": i, "even": i % 2 == 0})
    assert [d["n"] for _, d in db.find_all("many", {"even": True}, batch=4)] == list(range(0, 30, 2))

    # transactions: all or nothing
    with db.transaction() as tx:
        tx.insert("acct", {"bal": 100})
        tx.insert("acct", {"bal": 0})
    assert tx.ids == [0, 1]
    try:
        with db.transaction() as tx:
            tx.update("acct", 0, {"bal": 50})
            tx.update("acct", 1, {"bal": 50})
            raise RuntimeError("abort")
    except RuntimeError:
        pass
    assert db.get("acct", 0)["bal"] == 100
    try:
        with db.transaction() as tx:
            tx.update("acct", 0, {"bal": 0})
            tx.delete("acct", 42)  # does not exist: whole batch refused
    except strata.StrataError:
        pass
    assert db.get("acct", 0)["bal"] == 100

    for s in range(5):
        db.log_step("ep1", s, {"x": s}, "right", reward=1.0 if s == 4 else 0.0)
    out = os.path.join(d, "train.jsonl")
    assert db.export_jsonl("experience", out) == 5
    db.close()

    db = strata.open(d)  # reopen: data, graph and RAM keys come back
    assert db.get("people", 0)["age"] == 37
    assert db.recall([1, 0, 0.1], k=1)[0]["text"] == "memory 0"
    assert db.kv.get("hits") == "5"
    db.close()
    print("python package: all checks passed")
finally:
    shutil.rmtree(d, ignore_errors=True)
