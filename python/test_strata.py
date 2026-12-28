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
