"""Creative4AI Strata for Python: an AI-native database that runs inside your process.

    import strata
    db = strata.open("agent-memory")
    db.vector_index("memories", "embedding")
    db.remember("user prefers short answers", embedding=[...], topic="style")
    db.recall([...], k=5)
    db.kv.set("session:42", "active", ex=3600)
    db.close()

No server: the Rust engine is loaded as a shared library (strata.dll / libstrata.so / libstrata.dylib).

Text search understands meaning when the Creative4AI MiniLang model file (creative4ai-minilang.smod)
is installed; it ships separately from this package. Strata looks for it at STRATA_MODEL (a file or
a folder; "none" turns it off), next to this package, in ~/.strata/models and in ./models. Without
it, text search uses keywords plus a hashing embedder.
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

__version__ = "0.6.0"
__all__ = ["open", "Strata", "StrataError", "Transaction", "ollama_embedder"]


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


MODEL_FILE = "creative4ai-minilang.smod"


def _load() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    if not os.environ.get("STRATA_MODEL"):
        # The engine itself searches next to the program (python.exe here), ~/.strata/models and
        # ./models; these places only make sense from Python.
        for m in [here / MODEL_FILE, here.parent.parent / "models" / MODEL_FILE]:
            if m.is_file():
                os.environ["STRATA_MODEL"] = str(m)  # read by the engine when it first embeds
                break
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

    def find(self, coll: str, where: Any = None, limit: int = 100, after: int | None = None) -> list[tuple[int, dict]]:
        """Documents matching `where`, by id (at most 10,000 per call; pass the last id as `after` for more)."""
        body = {"coll": coll, "filters": _filters(where), "limit": limit}
        if after is not None:
            body["after"] = int(after)
        r = self._call("POST", "/api/find", body)
        return [(x["id"], x["doc"]) for x in r["rows"]]

    def find_all(self, coll: str, where: Any = None, batch: int = 1000) -> Iterable[tuple[int, dict]]:
        """Every document matching `where`, page by page."""
        after = None
        while True:
            rows = self.find(coll, where, batch, after)
            yield from rows
            if len(rows) < batch:
                return
            after = rows[-1][0]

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

    def embed(self, text: str | list[str]) -> list[float] | list[list[float]]:
        """Vectors from Strata's built-in model (Creative4AI MiniLang when installed)."""
        if isinstance(text, str):
            return self._call("POST", "/api/embed", {"text": text})["vectors"][0]
        return self._call("POST", "/api/embed", {"texts": list(text)})["vectors"]

    def text_index(self, coll: str, path: str = "text") -> None:
        """Full-text index: BM25 keywords + built-in embeddings (no model needed)."""
        self._call("POST", "/api/index", {"coll": coll, "path": path, "text": True})

    def search(self, coll: str, query: str, k: int = 10, path: str = "text", mode: str = "hybrid",
               vector: Sequence[float] | None = None, vector_path: str = "embedding", where: Any = None,
               min_score: float | None = None) -> list[tuple[int, float, dict]]:
        """Search a text-indexed field. mode: hybrid (default), keyword or semantic.
        Pass `vector` (your model's embedding of the query) to fuse with your own vector field.
        `min_score` drops semantic hits less similar than this (default: the model's measured floor)."""
        body = {"coll": coll, "path": path, "query": query, "k": k, "mode": mode, "filters": _filters(where), "vector_path": vector_path}
        if vector is not None:
            body["vector"] = list(map(float, vector))
        if min_score is not None:
            body["min_score"] = float(min_score)
        return [(x["id"], x["score"], x["doc"]) for x in self._call("POST", "/api/search", body)["rows"]]

    def transaction(self) -> "Transaction":
        """`with db.transaction() as tx: tx.insert(...); tx.update(...)` — all or nothing."""
        return Transaction(self)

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
    def _memory_ready(self, coll: str, with_vectors: bool) -> None:
        names = {c["name"]: c["indexes"] for c in self.collections()}
        idx = names.get(coll, [])
        if "text (text)" not in idx:
            self.text_index(coll, "text")
        if with_vectors and "embedding (vector)" not in idx:
            self.vector_index(coll, "embedding")

    def remember(self, text: str, embedding: Sequence[float] | None = None, coll: str = "memories", **meta: Any) -> int:
        """Store one memory: text, optional embedding from your model, any metadata (topic=..., user=...).
        Without an embedding, Strata's built-in text index still makes it searchable."""
        doc = {"text": text, "at": time.time(), **meta}
        if embedding is not None:
            doc["embedding"] = list(map(float, embedding))
        self._memory_ready(coll, embedding is not None)
        return self.insert(coll, doc)

    def recall(self, query: str | Sequence[float], k: int = 5, coll: str = "memories", where: Any = None,
               embedding: Sequence[float] | None = None, min_score: float | None = None) -> list[dict]:
        """The k most relevant memories, best first. `query` is text (hybrid search; add `embedding`
        to fuse your model's vectors) or a vector (pure vector search)."""
        strip = lambda d: {a: b for a, b in d.items() if a != "embedding"}
        if isinstance(query, str):
            self._memory_ready(coll, False)
            rows = self.search(coll, query, k, "text", "hybrid", embedding, "embedding", where, min_score)
        else:
            rows = self.nearest(coll, query, k, "embedding", where)
        return [{"id": i, "score": s, **strip(d)} for i, s, d in rows]

    # -- learning loop
    def log_step(self, episode: str, step: int, observation: Any, action: Any, reward: float = 0.0, coll: str = "experience", **extra: Any) -> int:
        """Record one step an agent took (what it saw, what it did, what it got)."""
        return self.insert(coll, {"episode": episode, "step": step, "observation": observation, "action": action, "reward": reward, "at": time.time(), **extra})

    def export_jsonl(self, coll: str, out_path: str | os.PathLike, where: Any = None) -> int:
        """Write a collection (optionally filtered) as JSON Lines for training. Returns rows written."""
        n = 0
        with builtins_open(out_path, "w", encoding="utf-8") as f:
            rows = self.find_all(coll, where) if where else self.scan(coll)
            for _id, doc in rows:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                n += 1
        return n


class Transaction:
    """Collects writes and commits them atomically when the `with` block ends without error."""

    def __init__(self, db: Strata):
        self._db = db
        self._writes: list[dict] = []
        self.ids: list[int | None] = []

    def insert(self, coll: str, doc: dict) -> None:
        self._writes.append({"op": "insert", "coll": coll, "doc": doc})

    def update(self, coll: str, id: int, doc: dict) -> None:
        self._writes.append({"op": "update", "coll": coll, "id": int(id), "doc": doc})

    def delete(self, coll: str, id: int) -> None:
        self._writes.append({"op": "delete", "coll": coll, "id": int(id)})

    def commit(self) -> list[int | None]:
        if self._writes:
            self.ids = self._db._call("POST", "/api/batch", {"writes": self._writes})["ids"]
        self._writes = []
        return self.ids

    def __enter__(self) -> "Transaction":
        return self

    def __exit__(self, exc_type: Any, *rest: Any) -> None:
        if exc_type is None:
            self.commit()
        else:
            self._writes = []  # error inside the block: nothing is written


def ollama_embedder(model: str = "nomic-embed-text", url: str = "http://127.0.0.1:11434"):
    """Return embed(text) -> list[float] using a local Ollama model (real meaning, not just words)."""
    import urllib.request

    def embed(text: str) -> list[float]:
        req = urllib.request.Request(f"{url}/api/embeddings", data=json.dumps({"model": model, "prompt": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["embedding"]

    return embed


import builtins as _builtins

builtins_open = _builtins.open


def open(path: str | os.PathLike, durable: bool = False) -> Strata:  # noqa: A001 - mirrors sqlite3.connect style
    """Open (or create) a Strata database folder inside this process."""
    return Strata(path, durable)
