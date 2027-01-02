# Strata vs MariaDB vs Redis

Run on 29 Dec 2026 with Strata 0.3–0.4, on our production VPS: 1 CPU core and 4 GB RAM. Live projects were running at the same time (load around 1.3 before the test), so absolute numbers are noisy. All three databases were measured on the same machine, from the same Python client, with the same data. Raw numbers are in [python/bench-vps-2026-12-29.json](python/bench-vps-2026-12-29.json). The script is [python/bench_vs_mariadb_redis.py](python/bench_vs_mariadb_redis.py).

- **Data:** 20,000 JSON documents; 10,000 vectors of 384 dimensions (the size of common text embeddings).
- **Durability:** both databases make every commit durable. MariaDB's InnoDB flushes to disk on each commit, and Strata was opened with `durable=True`.
- **Connections:** MariaDB is reached over its local socket. Strata runs inside the Python process.

## Documents (Strata vs MariaDB 10.11)

| Test | MariaDB | Strata | |
|---|---|---|---|
| Insert 20k docs (batches of 500) | 27 µs/doc | **11 µs/doc** | Strata 2.4× faster |
| Read one doc by id | 96 µs | **18 µs** | Strata 5.4× faster |
| Filter on an indexed field + a JSON field (400 rows) | 15.6 ms | **12.8 ms** | about the same |
| Filter on a nested JSON field with no index | **21.6 ms** | 56.7 ms | MariaDB 2.6× faster |
| Update one doc + durable commit | 679 µs | **666 µs** | the same (the disk flush dominates) |
| Storage for 20k docs | 4.2 MB | **3.3 MB** | Strata smaller, and it keeps the old versions too |

## Vectors (meaning search), 10k × 384-d, top 10

| | MariaDB 10.11 | Strata |
|---|---|---|
| Built-in vector search | none in 10.11 (MariaDB 11.7 and later have it) | yes |
| Top-10 search | 3.08 s (load every row into Python and compare) | **7.3 ms, 100% correct** (about 420× faster) |
| Index build | n/a | 15.8 s, saved to disk; reopening loads it instead of rebuilding |

## Key-value (Strata vs Redis 7.0)

| Test | Redis | Strata, Redis port | Strata, in-process |
|---|---|---|---|
| SET, one at a time | 70 µs | 66 µs | **12 µs** |
| GET, one at a time | 57 µs | 60 µs | **11 µs** |
| INCR | 57 µs | 54 µs | n/a |
| GET, pipelined | **10 µs** | 18 µs | n/a |

Over the network, Strata's Redis port is about as fast as Redis, except that Redis is faster for pipelined batches. Used inside the agent process, Strata is about 5× faster because there is no network round trip.

**Fair comparison note:** these are the versions running on our VPS (MariaDB 10.11, Redis 7.0). MariaDB 11.7+ has a
built-in vector index, and Redis 8 includes vector search; against them the 420× vector gap would shrink to a comparison
of two indexes. The test is also small (20k documents, one core): it says nothing about many concurrent writers or data
far larger than RAM, where MariaDB is designed to shine.

## Features MariaDB and Redis don't have

- Every past version of a document is kept and readable (`history`, `as_of`). This lets a training run be repeated exactly.
- Documents, vectors and a key-value store in one 1 MB engine, inside the agent's own process.
- A memory and learning-loop API for agents: `remember`, `recall`, `log_step`, `export_jsonl`.

## Where MariaDB and Redis are still better

- MariaDB: SQL joins, many concurrent writers, transactions, users and permissions, replication, and decades of production hardening.
- Redis: faster pipelined batches; clustering, pub/sub, streams and sorted sets.
- Strata's filters on fields with no index are slower the first time, because each document is read from disk and parsed.
  Since 0.4, a cache keeps parsed documents in RAM: on the laptop the same filter went from 60 ms (cold) to 14 ms (cached). This has not been re-measured on the VPS.
- Strata has one shared password (since 0.6), but no users, roles or TLS.
