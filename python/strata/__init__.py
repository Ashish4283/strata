"""Creative4AI Strata for Python: an AI-native database that runs inside your process.

    import strata
    db = strata.open("agent-memory")
    db.vector_index("memories", "embedding")
    db.remember("user prefers short answers", embedding=[...], topic="style")
    db.recall([...], k=5)
    db.kv.set("session:42", "active", ex=3600)
    db.close()

No server: the Rust engine is loaded as a shared library (strata.dll / libstrata.so / libstrata.dylib).
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import quote

__version__ = "0.3.0"
__all__ = ["open", "Strata", "StrataError"]


class StrataError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"{message} ({status})")
        self.status = status


def _lib_name() -> str:
    if sys.platform == "win32":
        return "strata.dll"
    if sys.platform == "darwin":
        return "libstrata.dylib"
    return "libstrata.so"


def _load() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    candidates = [os.environ.get("STRATA_LIB", ""), here / _lib_name(), here.parent.parent / "target" / "release" / _lib_name()]
    for c in candidates:
        if c and Path(c).is_file():
            lib = ctypes.CDLL(str(c))
            lib.strata_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
            lib.strata_open.restype = ctypes.c_void_p
            lib.strata_call.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
            lib.strata_call.restype = ctypes.c_void_p
            lib.strata_free.argtypes = [ctypes.c_void_p]
            lib.strata_close.argtypes = [ctypes.c_void_p]
            lib.strata_last_error.restype = ctypes.c_void_p
            return lib
    raise OSError(f"cannot find {_lib_name()}: build it with `cargo build --release` or set STRATA_LIB")


_LIB: ctypes.CDLL | None = None


def _filters(where: Any) -> list:
    """{"age": 40} means age = 40; {"age": (">", 40)} uses an operator; a list passes through."""
    if not where:
        return []
    if isinstance(where, list):
        return where
    out = []
    for path, cond in where.items():
        if isinstance(cond, tuple) and len(cond) == 2:
            out.append({"path": path, "op": cond[0], "value": cond[1]})
        else:
            out.append({"path": path, "op": "=", "value": cond})
    return out


class _KV:
    """The Redis-style RAM store. Any Redis command works through `db.kv(...)`."""

    def __init__(self, db: "Strata"):
        self._db = db

    def __call__(self, *args: Any) -> Any:
        return self._db._call("POST", "/api/kv", {"cmd": [str(a) for a in args]})["result"]

    def set(self, key: str, value: Any, ex: int | None = None, px: int | None = None) -> None:
        extra = ["EX", ex] if ex is not None else ["PX", px] if px is not None else []
        self("SET", key, value if isinstance(value, str) else json.dumps(value), *extra)

    def get(self, key: str) -> str | None:
        return self("GET", key)

    def incr(self, key: str, by: int = 1) -> int:
        return int(self("INCRBY", key, by))

    def delete(self, *keys: str) -> int:
        return int(self("DEL", *keys))

    def expire(self, key: str, seconds: int) -> bool:
        return bool(self("EXPIRE", key, seconds))

    def ttl(self, key: str) -> int:
        return int(self("TTL", key))

    def keys(self, pattern: str = "*") -> list[str]:
        return self("KEYS", pattern)

    def lpush(self, key: str, *values: Any) -> int:
        return int(self("LPUSH", key, *values))

    def rpush(self, key: str, *values: Any) -> int:
        return int(self("RPUSH", key, *values))

    def lpop(self, key: str) -> str | None:
        return self("LPOP", key)

    def lrange(self, key: str, start: int = 0, stop: int = -1) -> list[str]:
        return self("LRANGE", key, start, stop)

    def hset(self, key: str, mapping: dict) -> int:
        flat = [x for kv in mapping.items() for x in kv]
        return int(self("HSET", key, *flat))

    def hget(self, key: str, field: str) -> str | None:
        return self("HGET", key, field)

    def hgetall(self, key: str) -> dict[str, str]:
        flat = self("HGETALL", key)
        return dict(zip(flat[::2], flat[1::2]))

    def save(self) -> None:
        self("SAVE")


class Strata:
    def __init__(self, path: str | os.PathLike, durable: bool = False):
        """durable=True fsyncs every write (survives power loss); False survives a process crash."""
        global _LIB
        if _LIB is None:
            _LIB = _load()
        self._lib = _LIB
        self._h = self._lib.strata_open(os.fspath(path).encode(), 1 if durable else 0)
        if not self._h:
            p = self._lib.strata_last_error()
            msg = ctypes.string_at(p).decode()
            self._lib.strata_free(p)
            raise StrataError(500, f"cannot open {path}: {msg}")
        self.kv = _KV(self)

    # -- plumbing
    def _call(self, method: str, target: str, body: Any = None) -> Any:
        if not self._h:
            raise StrataError(500, "database is closed")
        data = b"" if body is None else json.dumps(body, separators=(",", ":")).encode()
        p = self._lib.strata_call(self._h, method.encode(), target.encode(), data)
        try:
            raw = ctypes.string_at(p).decode()
        finally:
            self._lib.strata_free(p)
        status, _, text = raw.partition("\n")
        out = json.loads(text)
        if status != "200":
            raise StrataError(int(status), out.get("error", "error"))
        return out

    def close(self) -> None:
        if self._h:
            self._lib.strata_close(self._h)
            self._h = None

    def __enter__(self) -> "Strata":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # -- documents
    def insert(self, coll: str, doc: dict | list) -> int | list[int]:
        r = self._call("POST", "/api/insert", {"coll": coll, "doc": doc})
        return r["ids"] if "ids" in r else r["id"]

    def get(self, coll: str, id: int) -> dict | None:
        try:
            return self._call("GET", f"/api/doc?coll={quote(coll)}&id={int(id)}")["doc"]
        except StrataError as e:
            if e.status == 404:
                return None
            raise

    def update(self, coll: str, id: int, doc: dict) -> None:
        self._call("POST", "/api/update", {"coll": coll, "id": int(id), "doc": doc})

    def delete(self, coll: str, id: int) -> bool:
        return self._call("POST", "/api/delete", {"coll": coll, "id": int(id)})["deleted"]

    def find(self, coll: str, where: Any = None, limit: int = 100) -> list[tuple[int, dict]]:
        r = self._call("POST", "/api/find", {"coll": coll, "filters": _filters(where), "limit": limit})
        return [(x["id"], x["doc"]) for x in r["rows"]]

    def scan(self, coll: str, batch: int = 500) -> Iterable[tuple[int, dict]]:
        after = None
        while True:
            q = f"/api/list?coll={quote(coll)}&limit={batch}" + (f"&after={after}" if after is not None else "")
            rows = self._call("GET", q)
            for x in rows:
                yield x["id"], x["doc"]
            if len(rows) < batch:
                return
            after = rows[-1]["id"]

    def nearest(self, coll: str, vector: Sequence[float], k: int = 5, path: str = "embedding", where: Any = None) -> list[tuple[int, float, dict]]:
        r = self._call("POST", "/api/nearest", {"coll": coll, "path": path, "vector": list(map(float, vector)), "k": k, "filters": _filters(where)})
        return [(x["id"], x["score"], x["doc"]) for x in r["rows"]]

    def index(self, coll: str, path: str) -> None:
        self._call("POST", "/api/index", {"coll": coll, "path": path})

    def vector_index(self, coll: str, path: str = "embedding") -> None:
        self._call("POST", "/api/index", {"coll": coll, "path": path, "vector": True})

    def history(self, coll: str, id: int) -> list[tuple[int, dict | None]]:
        return [(x["seq"], x["doc"]) for x in self._call("GET", f"/api/history?coll={quote(coll)}&id={int(id)}")]

    def as_of(self, coll: str, id: int, seq: int) -> dict | None:
        return self._call("GET", f"/api/asof?coll={quote(coll)}&id={int(id)}&seq={int(seq)}")["doc"]

    def collections(self) -> list[dict]:
        return self._call("GET", "/api/collections")

    def stats(self) -> dict:
        return self._call("GET", "/api/stats")

    def compact(self) -> None:
        self._call("POST", "/api/compact", {})

    # -- agent memory
    def remember(self, text: str, embedding: Sequence[float], coll: str = "memories", **meta: Any) -> int:
        """Store one memory: text + embedding + any metadata (topic=..., user=...)."""
        doc = {"text": text, "embedding": list(map(float, embedding)), "at": time.time(), **meta}
        return self.insert(coll, doc)

    def recall(self, embedding: Sequence[float], k: int = 5, coll: str = "memories", where: Any = None) -> list[dict]:
        """The k most similar memories, best first, each with its similarity score."""
        return [{"id": i, "score": s, **{a: b for a, b in d.items() if a != "embedding"}} for i, s, d in self.nearest(coll, embedding, k, "embedding", where)]

    # -- learning loop
    def log_step(self, episode: str, step: int, observation: Any, action: Any, reward: float = 0.0, coll: str = "experience", **extra: Any) -> int:
        """Record one step an agent took (what it saw, what it did, what it got)."""
        return self.insert(coll, {"episode": episode, "step": step, "observation": observation, "action": action, "reward": reward, "at": time.time(), **extra})

    def export_jsonl(self, coll: str, out_path: str | os.PathLike, where: Any = None) -> int:
        """Write a collection (optionally filtered) as JSON Lines for training. Returns rows written."""
        n = 0
        with builtins_open(out_path, "w", encoding="utf-8") as f:
            rows = self.find(coll, where, limit=10_000) if where else self.scan(coll)
            for _id, doc in rows:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                n += 1
        return n


import builtins as _builtins

builtins_open = _builtins.open


def open(path: str | os.PathLike, durable: bool = False) -> Strata:  # noqa: A001 - mirrors sqlite3.connect style
    """Open (or create) a Strata database folder inside this process."""
    return Strata(path, durable)
