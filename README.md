# Creative4AI Strata (prototype 0.5)

An AI-native document database written from scratch in Rust, with no third-party crates.
Design: the "Creative4AI Strata: design document" (this is an early cut of milestones M1–M3).

## What works today
- **Own JSON engine**: strict parser (escapes, surrogate pairs, depth limit), compact writer, paths like `a.b[2].c`.
- **Write-ahead log** with a CRC-32 per record; every change is logged (and fsynced) before it is applied.
- **Crash recovery**: a torn or corrupt record at the end of the log is detected and cut off, never served.
- **Versioned documents**: every version kept; `history` and `asof` read the past (back to the last compaction).
- **Secondary indexes** on any JSON path (equality and range), kept in step with updates and deletes.
- **Queries**: `= != > >= < <= contains` (strings and arrays), combined with `and`.
- **Vector search**: exact cosine top-k, optionally filtered in the same query.
- **Compaction**: atomic snapshot + empty log; ids are never reused.
- **Durability modes**: `Always` (fsync each write, default), `Flush`, `Manual`.

## Build and run
```
cargo test --release           # 11 tests: JSON, CRC, reopen, torn tail, corruption, time travel, indexes, vectors, compaction
cargo build --release
target/release/strata ./data   # interactive shell; `help` lists commands
target/release/strata ./data -c bench 100000
```

## First benchmark (laptop, release build, 100,000 docs with 32-d vectors)
| Operation | Result |
|---|---|
| Insert, fsync every 1,000 docs | ~86,000 docs/s |
| Point read by id | ~0.3 µs |
| Indexed filter (country = IN and score > 90) | ~10 ms for 2,000 rows |
| Filtered vector top-10 (exact scan over 20,000) | ~30 ms |
| Reopen and replay the log | ~0.4 s |

## New in 0.2
- **Documents live on disk.** RAM holds only an index of where each version sits; bodies are read from the snapshot or log on demand.
- **RAM key-value store (Redis-style):** strings, counters, lists, hashes, expiry (`EX`/`PX`/`EXPIRE`/`TTL`), `KEYS` with patterns.
  Saved into the database (collection `_kv`) every 10 s when changed and on `SAVE`; reloaded at start.
- **Document cache** in RAM in front of disk reads (`--cache` documents, default 100,000).
- **`strata serve <dir>`** starts two ports on 127.0.0.1:
  - `http://127.0.0.1:7070/` web UI: collections, browse, query builder, vector search, editor, history / as-of, key-value console.
    The same port serves a JSON API (`/api/stats`, `/api/collections`, `/api/list`, `/api/doc`, `/api/history`, `/api/asof`,
    `POST /api/insert|update|delete|index|find|nearest|compact|kv`, `/api/kv/keys`).
  - `6380` speaks the Redis protocol, so `redis-cli -p 6380` and Redis client libraries work.
    Bridge commands reach the documents: `DOC.GET coll id` (through the cache), `DOC.INSERT coll {json}`,
    `DOC.FIND coll path op value ... LIMIT n`, `DOC.DEL coll id`, `DOC.COLLECTIONS`.
- There is no sign-in yet: keep it on 127.0.0.1.

## New in 0.5: Creative4AI MiniLang, our own language model, built in
- **Creative4AI MiniLang** turns text into meaning vectors inside Strata. It needs no Python, no Ollama and no internet.
  - **Built from scratch:** our own tokenizer (16k pieces, learned by `training/train_creative4ai_minilang.py`),
    our own 4-layer 256-d encoder (7.3M parameters) starting from random weights, and our own Rust runtime (`src/model.rs`).
  - **Training:** masked-language pre-training, then contrastive training on NLI, GooAQ question→answer pairs and
    Stack Exchange duplicate questions (open-licence data). 48 minutes on an RTX 3050 laptop GPU.
  - **Quality:** STS-B test 77.6 (Spearman ×100), checked again through the Rust runtime.
    For scale: averaged GloVe ≈ 58; SBERT-base trained on NLI, 15× larger, ≈ 77.
  - **Speed:** about 600 sentences/s on a laptop CPU using all cores; one sentence takes 6 ms.
- **MiniLang Legal** adds training on LawSap topic phrasings and provisions (`training/finetune_legal.py`).
  On held-out topics, the right provision appears in the top 5 for 45.7% of queries, up from 33.3% (searching 5,135 provisions by meaning alone).
- **Model files** (`models/*.smod`, ~15 MB) are not in this public repository. Strata looks for `creative4ai-minilang.smod`
  in `$STRATA_MODEL`, next to the program, or in `models/`. Without it, text indexes fall back to the hashing embedder.
- `POST /api/embed` and `db.embed(text)` return vectors from our model. The Redis port now batches replies to pipelined
  commands (3.9 µs per GET pipelined on the laptop).

## New in 0.4: AI-native features
- **Text search built in.** `tindex <coll> <path>` / `db.text_index(coll, path)` builds a BM25 keyword index *and*
  Strata's own embeddings (word, word-pair and letter-trigram hashing, 256-d, no model, no network).
  `db.search(coll, "refund for annual plan")` ranks by **hybrid** (both fused by reciprocal rank), `keyword` or `semantic`.
- **Real meaning when you want it:** pass your model's query vector (`vector=`) and Strata fuses it with BM25.
  `strata.ollama_embedder("nomic-embed-text")` gives embeddings from a local Ollama model. Test:
  "forgot password" → "How do I change my login credentials?", which keyword search cannot find.
- **Agent memory with no setup:** `db.remember("text")` and `db.recall("question")` create the indexes themselves.
  Vectors are optional.
- **Transactions:** `db.write_batch([...])` (Rust), `POST /api/batch`, `with db.transaction() as tx:` (Python).
  The log marks each transaction's beginning and end. After a crash, a transaction without its end marker is dropped
  completely (tested by cutting the log mid-transaction). A batch that refers to a missing document is refused before anything is written.
- **Hot-document cache inside the engine:** parsed documents stay in RAM (50,000 per collection by default, `set_hot_docs`).
  On the laptop, a filter on a field with no index over 20k docs took 60 ms from disk and 14 ms with the cache.
- Web interface: **Text search** tab; "Add index" offers field, text or vector.

## New in 0.3
- **Fast vector index (HNSW), written from scratch.** `vindex <coll> <path>` (shell), `db.vector_index(...)` (Python),
  `create_vector_index` (Rust). Up to 20,000 vectors it compares the query with every vector held in RAM (exact);
  above that it walks the graph. Laptop, 100k × 32-d: 1.1 ms per search, 100% of the true top 10, 444× faster than reading from disk.
  The graph is saved to disk on close and compaction, so reopening takes 0.5 s instead of rebuilding.
- **Python package** (`python/strata`): runs inside the process through `strata.dll` / `libstrata.so`, no server.
  Documents, filters, vectors, history, the RAM key-value store, plus agent helpers:
  `remember`, `recall`, `log_step`, `export_jsonl`.
- **Compared with MariaDB and Redis** on our VPS: see [BENCHMARK.md](BENCHMARK.md).

### Python quick start
```python
# cargo build --release   (builds target/release/strata.dll or libstrata.so)
import strata                                   # python/ on sys.path, or pip install ./python with the library copied in
db = strata.open("agent-memory")                # durable=True to fsync every write
db.vector_index("memories")                     # on field "embedding"
db.remember("user prefers short answers", embedding=vec, topic="style")
db.recall(query_vec, k=5, where={"topic": "style"})
db.kv.set("session:42", "active", ex=3600)
db.log_step("episode-7", 3, observation={...}, action="jump", reward=1.0)
db.export_jsonl("experience", "train.jsonl")
db.close()
```

## Not yet (next milestones)
Single writer, no MVCC transactions, no sign-in or TLS, no replication,
key-value store is in RAM between saves (up to 10 s of key writes can be lost in a crash).
