"""Strata vs MariaDB vs Redis, same machine, same Python client, same data.

Needs: pymysql, redis (pip), a scratch MariaDB database `strata_bench` with a user whose password
is in BENCH_MYSQL_PASS, Redis on 6379, and `strata serve` on 6380 (for the Redis-protocol test).
Touches only database `strata_bench` and Redis keys starting with `stratabench:`.

    python bench_vs_mariadb_redis.py [docs] [vectors] [dim]
"""
import json, math, os, random, shutil, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pymysql
import redis
import strata

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
NV = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
DIM = int(sys.argv[3]) if len(sys.argv) > 3 else 384
random.seed(42)
COUNTRIES = ["US", "UK", "IN", "DE", "FR"]
results = []


def row(test, sys_name, seconds, ops, note=""):
    results.append({"test": test, "system": sys_name, "seconds": round(seconds, 4), "ops": ops,
                    "per_op_us": round(seconds * 1e6 / max(ops, 1), 2), "ops_per_s": round(ops / seconds) if seconds else None, "note": note})
    print(f"{test:<34} {sys_name:<22} {seconds:8.3f} s  {seconds*1e6/max(ops,1):10.1f} µs/op  {note}", flush=True)


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return time.perf_counter() - t, out


docs = [{"name": f"company {i}", "country": COUNTRIES[i % 5], "score": i % 100,
         "tags": ["ai", "saas"] if i % 3 == 0 else ["services"], "profile": {"employees": i % 500, "city": f"city{i % 50}"}}
        for i in range(N)]
reads = [random.randrange(N) for _ in range(N)]

# ---------------------------------------------------------------- MariaDB
my = pymysql.connect(unix_socket="/run/mysqld/mysqld.sock", user="stratabench", password=os.environ["BENCH_MYSQL_PASS"],
                     database="strata_bench", autocommit=False)
c = my.cursor()
c.execute("DROP TABLE IF EXISTS docs")
c.execute("""CREATE TABLE docs (id BIGINT PRIMARY KEY, doc JSON NOT NULL,
             country VARCHAR(8) AS (JSON_VALUE(doc, '$.country')) VIRTUAL, INDEX(country)) ENGINE=InnoDB""")
my.commit()


def my_insert():
    for i in range(0, N, 500):
        c.executemany("INSERT INTO docs (id, doc) VALUES (%s, %s)", [(j, json.dumps(docs[j])) for j in range(i, min(i + 500, N))])
        my.commit()


s, _ = timed(my_insert); row("insert (batches of 500, durable)", "MariaDB 10.11", s, N)


def my_get():
    for i in reads:
        c.execute("SELECT doc FROM docs WHERE id=%s", (i,))
        json.loads(c.fetchone()[0])


s, _ = timed(my_get); row("point read by id", "MariaDB 10.11", s, N)
s, r = timed(lambda: (c.execute("SELECT id, doc FROM docs WHERE country='IN' AND JSON_VALUE(doc,'$.score') > 90"), c.fetchall())[1])
row("filter: indexed field + JSON field", "MariaDB 10.11", s, 1, f"{len(r)} rows")
s, r = timed(lambda: (c.execute("SELECT id, doc FROM docs WHERE JSON_VALUE(doc,'$.profile.city')='city7'"), c.fetchall())[1])
row("filter: nested JSON, no index", "MariaDB 10.11", s, 1, f"{len(r)} rows")


def my_update():
    for i in reads[:2000]:
        c.execute("UPDATE docs SET doc=JSON_SET(doc,'$.score',%s) WHERE id=%s", (7, i))
        my.commit()


s, _ = timed(my_update); row("update one doc + commit", "MariaDB 10.11", s, 2000)
c.execute("ANALYZE TABLE docs"); c.fetchall()
c.execute("SELECT data_length+index_length FROM information_schema.tables WHERE table_schema='strata_bench' AND table_name='docs'")
my_bytes = c.fetchone()[0]

# ---------------------------------------------------------------- Strata (embedded, durable)
d = tempfile.mkdtemp(prefix="strata-bench-")
db = strata.open(d, durable=True)
db.index("docs", "country")


def st_insert():
    for i in range(0, N, 500):
        db.insert("docs", docs[i:i + 500])


s, _ = timed(st_insert); row("insert (batches of 500, durable)", "Strata (embedded)", s, N)
s, _ = timed(lambda: [db.get("docs", i) for i in reads]); row("point read by id", "Strata (embedded)", s, N)
s, r = timed(lambda: db.find("docs", {"country": "IN", "score": (">", 90)}, limit=100000))
row("filter: indexed field + JSON field", "Strata (embedded)", s, 1, f"{len(r)} rows")
s, r = timed(lambda: db.find("docs", {"profile.city": "city7"}, limit=100000))
row("filter: nested JSON, no index", "Strata (embedded)", s, 1, f"{len(r)} rows")


def st_update():
    for i in reads[:2000]:
        doc = dict(docs[i]); doc["score"] = 7
        db.update("docs", i, doc)


s, _ = timed(st_update); row("update one doc + commit", "Strata (embedded)", s, 2000, "keeps old version too")
st_bytes = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))

# ---------------------------------------------------------------- vectors
vecs = [[random.gauss(0, 1) for _ in range(DIM)] for _ in range(NV)]
queries = [[random.gauss(0, 1) for _ in range(DIM)] for _ in range(10)]


def cos_top(q, rows, k=10):
    qn = math.sqrt(sum(x * x for x in q))
    sc = []
    for i, v in rows:
        sc.append((sum(a * b for a, b in zip(q, v)) / (qn * math.sqrt(sum(x * x for x in v))), i))
    sc.sort(reverse=True)
    return [i for _, i in sc[:k]]


c.execute("DROP TABLE IF EXISTS vecs")
c.execute("CREATE TABLE vecs (id BIGINT PRIMARY KEY, v JSON NOT NULL)")
for i in range(0, NV, 500):
    c.executemany("INSERT INTO vecs VALUES (%s,%s)", [(j, json.dumps(vecs[j])) for j in range(i, min(i + 500, NV))])
my.commit()


def my_vec():
    out = []
    for q in queries:
        c.execute("SELECT id, v FROM vecs")
        out.append(cos_top(q, [(i, json.loads(v)) for i, v in c.fetchall()]))
    return out


s, truth = timed(my_vec); row(f"vector top-10 ({NV}x{DIM}-d)", "MariaDB + Python scan", s, len(queries), "no vector type in 10.11")

for i in range(0, NV, 500):
    db.insert("vecs", [{"embedding": vecs[j], "n": j} for j in range(i, min(i + 500, NV))])
s, _ = timed(lambda: db.vector_index("vecs", "embedding")); row("vector index build (HNSW)", "Strata (embedded)", s, NV)
s, got = timed(lambda: [[x[2]["n"] for x in db.nearest("vecs", q, 10)] for q in queries])
recall = sum(len(set(a) & set(b)) for a, b in zip(got, truth)) / (10 * len(queries))
row(f"vector top-10 ({NV}x{DIM}-d)", "Strata (embedded)", s, len(queries), f"recall {recall:.0%}")

# ---------------------------------------------------------------- key-value: Redis vs Strata
K = 20_000
keys = [f"stratabench:k{i}" for i in range(K)]
rd = redis.Redis(host="127.0.0.1", port=6379)
sr = redis.Redis(host="127.0.0.1", port=6380)
for name, cli in [("Redis 7.0", rd), ("Strata (Redis port)", sr)]:
    s, _ = timed(lambda: [cli.set(k, "v" * 32) for k in keys]); row("KV SET (network, one by one)", name, s, K)
    s, _ = timed(lambda: [cli.get(k) for k in keys]); row("KV GET (network, one by one)", name, s, K)
    s, _ = timed(lambda: [cli.incr("stratabench:counter") for _ in range(K)]); row("KV INCR (network)", name, s, K)
    def piped():
        p = cli.pipeline(transaction=False)
        for k in keys:
            p.get(k)
        p.execute()
    s, _ = timed(piped); row("KV GET pipelined", name, s, K)
    for i in range(0, K, 1000):
        cli.delete(*keys[i:i + 1000])
    cli.delete("stratabench:counter")
s, _ = timed(lambda: [db.kv.set(k, "v" * 32) for k in keys]); row("KV SET (in-process)", "Strata (embedded)", s, K)
s, _ = timed(lambda: [db.kv.get(k) for k in keys]); row("KV GET (in-process)", "Strata (embedded)", s, K)

# ---------------------------------------------------------------- what MariaDB/Redis cannot do
db.update("docs", 1, {**docs[1], "score": 99})
s, h = timed(lambda: db.history("docs", 1)); row("read every past version of a doc", "Strata (embedded)", s, 1, f"{len(h)} versions; MariaDB/Redis: not kept")

db.close()
st_bytes2 = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
shutil.rmtree(d, ignore_errors=True)
c.execute("DROP TABLE docs"); c.execute("DROP TABLE vecs"); my.commit(); my.close()
print(f"\nstorage for {N} docs: MariaDB {my_bytes/1e6:.1f} MB, Strata {st_bytes/1e6:.1f} MB (incl. log of every version)")
json.dump({"n": N, "nv": NV, "dim": DIM, "results": results, "mariadb_bytes": my_bytes, "strata_bytes": st_bytes},
          open(os.environ.get("BENCH_OUT", "bench.json"), "w"), indent=1)
