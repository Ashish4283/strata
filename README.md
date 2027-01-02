# Creative4AI Strata (prototype 0.6)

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

## New in 0.6: checked from end to end, safer to run
A full review of the engine, the server, the model runtime and the training scripts found 24 problems in 0.5;
all are fixed, together with the ones listed below that turned up while fixing them. 44 Rust tests and the
Python tests pass, with and without the model.

- **Creative4AI MiniLang ships separately.** Model files are never in this repository or in the Python wheel.
  Strata looks for `creative4ai-minilang.smod` here, in order: `STRATA_MODEL` (a file or a folder; `none` turns the
  model off), next to the program and in its `models/` folder, `~/.strata/models/`, then `./models/`.
  `strata serve` prints which model it uses, or why it uses none; so does `GET /api/stats` (`embedder_status`).
  A damaged or mismatched file is refused with a clear message, never half-used.
- **Model v3** (trained again after fixing an off-by-one in the accent table and the data order): STS-B 77.2 on the
  test set, 82.8 on the dev set. **MiniLang Legal v3**, scored on 33 LawSap topics kept out of training and model selection
  (179 queries): the right provision is in the top 5 for 45.3% of queries, up from 38.0%, MRR 0.257 → 0.319.
  The 45.7% given for 0.5 was measured on a held-out set that shared queries with training; this is the clean figure.
- **Long texts are read to the end.** A text longer than the model's 128 tokens gets one vector per overlapping window
  (up to 64 windows, about 6,000 words); a document scores as its best window. 0.5 read only the first ~100 words.
- **Measured noise floor.** `training/calibrate_floor.py` measures where each model's similarity stops meaning anything
  and stores it in the model file: 0.194 for MiniLang (95% of unrelated documents score below it, 99.7% of related ones
  above), 0.225 for MiniLang Legal on LawSap data. Semantic hits below it are dropped; `min_score` sets your own.
  Limits: the floor removes noise, not neighbouring topics. A one-word query such as "refund" scores 0.3 or more against
  any customer-support note, and the paraphrase "how do I get my money back" scores 0.32 against a note about refunds,
  so no single floor separates them.
- **Sign-in.** With `STRATA_PASSWORD` or `--password-file`, Redis clients must `AUTH` (Redis error codes `NOAUTH` /
  `WRONGPASS`, so client libraries work) and HTTP clients send `Authorization: Bearer <password>`; the web UI asks for it.
  `strata serve` refuses to listen beyond localhost without a password (`--insecure-no-password` overrides on a trusted network).
- **Web-page attacks blocked** on a local server: requests must be addressed to localhost (DNS rebinding), a foreign
  `Origin` is refused unless allowed with `--allow-origin`, POST needs `Content-Type: application/json` (CSRF), and the
  Redis port closes connections that speak HTTP (the cross-protocol attack on Redis). `--max-clients` (default 1,000)
  turns away connections beyond the limit.
- **One slow client cannot stall the server.** Redis commands are parsed outside the lock and only complete ones run;
  replies to earlier commands are sent before a protocol error closes the connection. Embedding requests run outside the lock.
- **Crash safety.** A failed or partial log write is cut back out of the file; a failed fsync stops writes until reopen
  (as PostgreSQL does); a change that is logged but cannot be applied also stops writes. Sequence numbers and ids are only
  used up by writes that reached the log. Records larger than 64 MB are refused instead of damaging the log.
- **Big databases open and compact in steady memory.** The log and snapshot are streamed record by record; embeddings
  are computed in batches on all cores while opening.
- **Key-value saves are incremental and atomic.** Only changed keys are written, in one transaction, so a crash during a
  save never loses the store. Strata's own `_kv` collection can be read but not changed by clients.
- **Saved vector graphs are tied to their data.** A graph file records its index, its model and the last change it holds;
  one that is older than the snapshot, newer than the log, or built by other model weights is rebuilt.
  Graphs mostly made of deleted nodes are rebuilt when saved.
- **Runs unattended.** The log is compacted automatically when it passes `--compact-at` MB (default 1,024) and twice the
  snapshot; Ctrl-C or SIGTERM saves everything and exits cleanly.
- **Paged queries:** `find` takes `after` (the last id of the previous page); Python `find_all` walks every page, so
  `export_jsonl` with a filter no longer stops at 10,000 rows.

## Node.js: Strata inside your Node process
`node/` is the Node package (`@creative4ai/strata`, no dependencies). The Rust engine loads straight into Node
through Node-API, so there is no server and no network hop. Every method is async (it runs on Node's worker
threads, so a search never blocks the event loop) and has a Sync twin for hot paths. TypeScript types are included.

```js
const strata = require('@creative4ai/strata');     // cd node && npm run build   (builds strata.node)
const db = strata.open('data');                    // one process per folder; share it with `strata serve`
const id = await db.insert('cases', { court: 'Bombay HC', status: 'listed' });
db.getSync('cases', id);
await db.textIndex('law', 'text');
await db.search('law', 'can I get bail', { k: 5, where: { act: 'bnss' } });
db.kv.setSync('session:42', 'active', { ex: 3600 });
await db.remember('client prefers Hindi', { user: 'u7' });
await db.recall('which language does the client want?', { where: { user: 'u7' } });
```

Measured on the laptop (`node bench.js`), in-process vs the same Strata over HTTP:

| Operation | In-process (Sync) | Over HTTP |
|---|---|---|
| Read a document by id | 8.5 µs | 828 µs |
| Key-value set / get | 6.2 / 5.0 µs | 921 / 819 µs |
| Meaning search, top 5 of 10,000 | 10.4 ms | 11.0 ms (the model's work dominates) |

Adding a document to a meaning-indexed collection costs about 3 ms (the model reads it); other inserts take microseconds.
The model ships separately as the `@creative4ai/minilang` package, which Strata finds by itself.

## Build and run
```
cargo test --release           # 44 tests (plus: python python/test_strata.py, node node/test.js): engine, crash recovery, graphs, model runtime, key-value, server guards, sign-in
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
- Sign-in arrived in 0.6 (see above).

## New in 0.5: Creative4AI MiniLang, our own language model, built in
- **Creative4AI MiniLang** turns text into meaning vectors inside Strata. It needs no Python, no Ollama and no internet.
  - **Built from scratch:** our own tokenizer (16k pieces, learned by `training/train_creative4ai_minilang.py`),
    our own 4-layer 256-d encoder (7.3M parameters) starting from random weights, and our own Rust runtime (`src/model.rs`).
  - **Training:** masked-language pre-training, then contrastive training on NLI, GooAQ question→answer pairs and
    Stack Exchange duplicate questions (open-licence data). 48 minutes on an RTX 3050 laptop GPU.
  - **Quality (v2):** STS-B test 77.6 (Spearman ×100), checked again through the Rust runtime. v3 in 0.6: 77.2.
    For scale: averaged GloVe ≈ 58; SBERT-base trained on NLI, 15× larger, ≈ 77.
  - **Speed:** about 600 sentences/s on a laptop CPU using all cores; one sentence takes 6 ms.
- **MiniLang Legal** adds training on LawSap topic phrasings and provisions (`training/finetune_legal.py`).
  0.5 reported 45.7% top-5 on held-out topics, but that set shared queries with training; see 0.6 for the clean figure.
- **Model files** (`*.smod`, ~15 MB) are not in this public repository; see 0.6 for where Strata looks for them.
  Without one, text indexes fall back to the hashing embedder.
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
- One writer at a time (writes are serialised); no MVCC snapshots for long readers.
- One shared password, no users or roles; no TLS (across machines, use an SSH tunnel or a TLS proxy such as nginx).
- No replication or backups built in (copy the folder while the server is stopped, or after `SAVE`).
- The key-value store lives in RAM between saves: up to 10 s of key writes can be lost in a crash.
- Filters on fields with no index read every document (a rare filter on a large collection is slow, never wrong:
  filtered text and vector searches widen their candidate pool until they have k results).
- No SQL, no joins.
