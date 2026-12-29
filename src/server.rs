//! `strata serve`: one process holding the database, the RAM key-value store and the
//! document cache, reachable two ways:
//!   * HTTP on 127.0.0.1:7070 — a JSON API and the web UI (served at `/`)
//!   * RESP on 127.0.0.1:6380 — the Redis protocol, so `redis-cli -p 6380` and any Redis
//!     client library can talk to it. `DOC.*` commands reach the on-disk documents.
//! Both share one `Store`, so a key set over RESP is visible in the UI and vice versa.

use crate::db::{Db, Filter, Op, SearchMode, Write as DbWrite};
use crate::json::Value;
use crate::kv::{DocCache, Item, Kv};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const UI: &str = include_str!("ui.html");

pub struct Store {
    pub db: Db,
    pub kv: Kv,
    pub cache: DocCache,
    /// KV writes since the last save to disk.
    pub kv_dirty: u64,
    pub started: Instant,
}

impl Store {
    pub fn new(db: Db, cache_docs: usize) -> io::Result<Store> {
        let mut kv = Kv::default();
        kv.load_from(&db)?;
        Ok(Store { db, kv, cache: DocCache::new(cache_docs), kv_dirty: 0, started: Instant::now() })
    }

    /// Read-through: RAM cache first, disk on a miss.
    pub fn doc(&mut self, coll: &str, id: u64) -> io::Result<Option<Value>> {
        if let Some(v) = self.cache.get(coll, id) {
            return Ok(Some(v));
        }
        let v = self.db.get(coll, id)?;
        if let Some(v) = &v {
            self.cache.put(coll, id, v.clone());
        }
        Ok(v)
    }

    pub fn save_kv(&mut self) -> io::Result<usize> {
        let n = self.kv.save_to(&mut self.db)?;
        self.kv_dirty = 0;
        Ok(n)
    }
}

type Shared = Arc<Mutex<Store>>;

fn lock(s: &Shared) -> std::sync::MutexGuard<'_, Store> {
    s.lock().unwrap_or_else(|p| p.into_inner())
}

pub fn serve(store: Store, host: &str, http_port: u16, resp_port: u16) -> io::Result<()> {
    let shared: Shared = Arc::new(Mutex::new(store));
    let http = TcpListener::bind((host, http_port))?;
    let resp = TcpListener::bind((host, resp_port))?;
    println!("Strata serving");
    println!("  web UI + JSON API  http://{host}:{http_port}/");
    println!("  Redis protocol     {host}:{resp_port}   (try: redis-cli -p {resp_port})");

    // Autosave the RAM key-value store every 10 s when it changed.
    let s = shared.clone();
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(10));
        let mut st = lock(&s);
        if st.kv_dirty > 0 {
            if let Err(e) = st.save_kv() {
                eprintln!("kv autosave failed: {e}");
            }
        }
    });

    let s = shared.clone();
    thread::spawn(move || {
        for conn in resp.incoming().flatten() {
            let s = s.clone();
            thread::spawn(move || {
                let _ = resp_conn(conn, &s);
            });
        }
    });

    for conn in http.incoming().flatten() {
        let s = shared.clone();
        thread::spawn(move || {
            let _ = http_conn(conn, &s);
        });
    }
    Ok(())
}

// ---------------------------------------------------------------- commands (RESP + HTTP)

pub enum Reply {
    Ok(String),
    Err(String),
    Int(i64),
    Bulk(Option<String>),
    Arr(Vec<Reply>),
}

impl Reply {
    fn write_resp(&self, out: &mut Vec<u8>) {
        match self {
            Reply::Ok(s) => out.extend_from_slice(format!("+{s}\r\n").as_bytes()),
            Reply::Err(s) => out.extend_from_slice(format!("-ERR {}\r\n", s.replace(['\r', '\n'], " ")).as_bytes()),
            Reply::Int(n) => out.extend_from_slice(format!(":{n}\r\n").as_bytes()),
            Reply::Bulk(None) => out.extend_from_slice(b"$-1\r\n"),
            Reply::Bulk(Some(s)) => {
                out.extend_from_slice(format!("${}\r\n", s.len()).as_bytes());
                out.extend_from_slice(s.as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            Reply::Arr(a) => {
                out.extend_from_slice(format!("*{}\r\n", a.len()).as_bytes());
                for r in a {
                    r.write_resp(out);
                }
            }
        }
    }

    pub fn to_value(&self) -> Value {
        match self {
            Reply::Ok(s) => Value::Str(s.clone()),
            Reply::Err(s) => obj(vec![("error", Value::Str(s.clone()))]),
            Reply::Int(n) => Value::Num(*n as f64),
            Reply::Bulk(None) => Value::Null,
            Reply::Bulk(Some(s)) => Value::Str(s.clone()),
            Reply::Arr(a) => Value::Arr(a.iter().map(|r| r.to_value()).collect()),
        }
    }
}

fn bulk(s: impl Into<String>) -> Reply {
    Reply::Bulk(Some(s.into()))
}

fn strs(v: Vec<String>) -> Reply {
    Reply::Arr(v.into_iter().map(bulk).collect())
}

fn int_arg(s: &str) -> Result<i64, String> {
    s.parse().map_err(|_| "value is not an integer or out of range".to_string())
}

/// Run one Redis-style command. Arguments are already split.
pub fn command(st: &mut Store, args: &[String]) -> Reply {
    match command_inner(st, args) {
        Ok(r) => r,
        Err(e) => Reply::Err(e),
    }
}

fn command_inner(st: &mut Store, args: &[String]) -> Result<Reply, String> {
    let Some(name) = args.first() else { return Err("empty command".into()) };
    let name = name.to_ascii_uppercase();
    let a = &args[1..];
    let need = |n: usize| if a.len() < n { Err(format!("wrong number of arguments for '{}'", name.to_lowercase())) } else { Ok(()) };
    let kv_err = |e: crate::kv::KvError| e.to_string();
    let writes = matches!(
        name.as_str(),
        "SET" | "DEL" | "INCR" | "INCRBY" | "DECR" | "DECRBY" | "EXPIRE" | "PEXPIRE" | "PERSIST" | "FLUSHALL" | "FLUSHDB"
            | "LPUSH" | "RPUSH" | "LPOP" | "RPOP" | "HSET" | "HDEL"
    );
    if writes {
        st.kv_dirty += 1;
    }
    let kv = &mut st.kv;
    Ok(match name.as_str() {
        "PING" => if a.is_empty() { Reply::Ok("PONG".into()) } else { bulk(a[0].clone()) },
        "ECHO" => { need(1)?; bulk(a[0].clone()) }
        "SELECT" | "CLIENT" | "READONLY" => Reply::Ok("OK".into()),
        "COMMAND" => Reply::Arr(Vec::new()),
        "SET" => {
            need(2)?;
            let mut ttl = None;
            let mut i = 2;
            while i < a.len() {
                match a[i].to_ascii_uppercase().as_str() {
                    "EX" if i + 1 < a.len() => { ttl = Some(int_arg(&a[i + 1])?.max(0) as u64 * 1000); i += 2; }
                    "PX" if i + 1 < a.len() => { ttl = Some(int_arg(&a[i + 1])?.max(0) as u64); i += 2; }
                    o => return Err(format!("unsupported SET option {o}")),
                }
            }
            kv.set(&a[0], &a[1], ttl);
            Reply::Ok("OK".into())
        }
        "GET" => { need(1)?; Reply::Bulk(kv.get(&a[0]).map_err(kv_err)?) }
        "DEL" => { need(1)?; Reply::Int(a.iter().filter(|k| kv.del(k)).count() as i64) }
        "EXISTS" => { need(1)?; Reply::Int(a.iter().filter(|k| kv.exists(k)).count() as i64) }
        "INCR" => { need(1)?; Reply::Int(kv.incr_by(&a[0], 1).map_err(kv_err)?) }
        "DECR" => { need(1)?; Reply::Int(kv.incr_by(&a[0], -1).map_err(kv_err)?) }
        "INCRBY" => { need(2)?; Reply::Int(kv.incr_by(&a[0], int_arg(&a[1])?).map_err(kv_err)?) }
        "DECRBY" => { need(2)?; Reply::Int(kv.incr_by(&a[0], -int_arg(&a[1])?).map_err(kv_err)?) }
        "EXPIRE" => { need(2)?; Reply::Int(kv.expire(&a[0], int_arg(&a[1])?.max(0) as u64 * 1000) as i64) }
        "PEXPIRE" => { need(2)?; Reply::Int(kv.expire(&a[0], int_arg(&a[1])?.max(0) as u64) as i64) }
        "PERSIST" => { need(1)?; Reply::Int(kv.persist(&a[0]) as i64) }
        "TTL" => { need(1)?; let t = kv.ttl_ms(&a[0]); Reply::Int(if t < 0 { t } else { (t + 999) / 1000 }) }
        "PTTL" => { need(1)?; Reply::Int(kv.ttl_ms(&a[0])) }
        "KEYS" => strs(kv.keys(a.first().map(|s| s.as_str()).unwrap_or("*"))),
        "TYPE" => { need(1)?; Reply::Ok(kv.item(&a[0]).map(|i| i.kind()).unwrap_or("none").into()) }
        "DBSIZE" => Reply::Int(kv.len() as i64),
        "FLUSHALL" | "FLUSHDB" => { kv.flush(); Reply::Ok("OK".into()) }
        "LPUSH" | "RPUSH" => { need(2)?; Reply::Int(kv.push(&a[0], &a[1..], name == "LPUSH").map_err(kv_err)? as i64) }
        "LPOP" | "RPOP" => { need(1)?; Reply::Bulk(kv.pop(&a[0], name == "LPOP").map_err(kv_err)?) }
        "LRANGE" => { need(3)?; strs(kv.range(&a[0], int_arg(&a[1])?, int_arg(&a[2])?).map_err(kv_err)?) }
        "LLEN" => { need(1)?; Reply::Int(kv.range(&a[0], 0, -1).map_err(kv_err)?.len() as i64) }
        "HSET" => {
            need(3)?;
            if a.len() % 2 == 0 { return Err("wrong number of arguments for 'hset'".into()); }
            let pairs: Vec<(String, String)> = a[1..].chunks(2).map(|c| (c[0].clone(), c[1].clone())).collect();
            Reply::Int(kv.hset(&a[0], &pairs).map_err(kv_err)? as i64)
        }
        "HGET" => { need(2)?; Reply::Bulk(kv.hget(&a[0], &a[1]).map_err(kv_err)?) }
        "HDEL" => { need(2)?; Reply::Int(kv.hdel(&a[0], &a[1..]).map_err(kv_err)? as i64) }
        "HGETALL" => {
            need(1)?;
            match kv.item(&a[0]) {
                None => Reply::Arr(Vec::new()),
                Some(Item::Hash(h)) => {
                    let mut f: Vec<_> = h.into_iter().collect();
                    f.sort();
                    strs(f.into_iter().flat_map(|(k, v)| [k, v]).collect())
                }
                Some(_) => return Err(crate::kv::KvError::WrongType.to_string()),
            }
        }
        "SAVE" | "BGSAVE" => { st.save_kv().map_err(|e| e.to_string())?; Reply::Ok("OK".into()) }
        "INFO" => bulk(info(st)),
        // Bridge into the on-disk document store.
        "DOC.GET" => {
            need(2)?;
            let id = int_arg(&a[1])? as u64;
            Reply::Bulk(st.doc(&a[0], id).map_err(|e| e.to_string())?.map(|v| v.to_json()))
        }
        "DOC.INSERT" => {
            need(2)?;
            let doc = Value::parse(&a[1..].join(" ")).map_err(|e| format!("bad JSON: {e:?}"))?;
            Reply::Int(st.db.insert(&a[0], doc).map_err(|e| e.to_string())? as i64)
        }
        "DOC.DEL" => {
            need(2)?;
            let id = int_arg(&a[1])? as u64;
            st.cache.invalidate(&a[0], id);
            Reply::Int(st.db.delete(&a[0], id).map_err(|e| e.to_string())? as i64)
        }
        "DOC.FIND" => {
            // DOC.FIND coll [path op value]... [LIMIT n]
            need(1)?;
            let mut fs = Vec::new();
            let mut limit = 100;
            let mut i = 1;
            while i < a.len() {
                if a[i].eq_ignore_ascii_case("LIMIT") && i + 1 < a.len() {
                    limit = int_arg(&a[i + 1])?.max(0) as usize;
                    i += 2;
                    continue;
                }
                if i + 2 >= a.len() { return Err("expected path op value".into()); }
                let op = Op::parse(&a[i + 1]).ok_or_else(|| format!("unknown operator {}", a[i + 1]))?;
                fs.push(Filter::new(&a[i], op, Value::parse(&a[i + 2]).unwrap_or_else(|_| Value::Str(a[i + 2].clone()))));
                i += 3;
            }
            let rows = st.db.find(&a[0], &fs, limit).map_err(|e| e.to_string())?;
            Reply::Arr(rows.into_iter().map(|(id, v)| Reply::Arr(vec![Reply::Int(id as i64), bulk(v.to_json())])).collect())
        }
        "DOC.COLLECTIONS" => strs(st.db.collections().into_iter().map(|c| c.0).collect()),
        _ => return Err(format!("unknown command '{}'", args[0])),
    })
}

fn info(st: &mut Store) -> String {
    let s = st.db.stats();
    format!(
        "# Server\r\nstrata_version:0.2\r\nuptime_in_seconds:{}\r\n# Keyspace\r\nkeys:{}\r\nkv_unsaved_writes:{}\r\n# Documents\r\ncollections:{}\r\ndocuments:{}\r\nversions:{}\r\nseq:{}\r\nlog_bytes:{}\r\nsnap_bytes:{}\r\n# Cache\r\ncached_docs:{}\r\ncache_hits:{}\r\ncache_misses:{}\r\n",
        st.started.elapsed().as_secs(), st.kv.len(), st.kv_dirty, s.collections, s.documents, s.versions, s.seq,
        s.log_bytes, s.snap_bytes, st.cache.len(), st.cache.hits, st.cache.misses
    )
}

// ---------------------------------------------------------------- RESP connection

fn resp_conn(conn: TcpStream, s: &Shared) -> io::Result<()> {
    conn.set_nodelay(true)?;
    let mut w = conn.try_clone()?;
    let mut r = BufReader::with_capacity(64 * 1024, conn);
    let mut out = Vec::with_capacity(64 * 1024);
    loop {
        // Wait for the next command without holding the lock.
        let Some(first) = read_resp(&mut r)? else { return Ok(()) };
        let mut quit = false;
        {
            // Pipelining: run every command already received under one lock, reply in one write.
            let mut st = lock(s);
            let mut args = first;
            loop {
                if !args.is_empty() {
                    if args[0].eq_ignore_ascii_case("QUIT") {
                        out.extend_from_slice(b"+OK\r\n");
                        quit = true;
                        break;
                    }
                    command(&mut st, &args).write_resp(&mut out);
                }
                if r.buffer().is_empty() || out.len() > 1 << 20 {
                    break;
                }
                match read_resp(&mut r)? {
                    Some(a) => args = a,
                    None => {
                        quit = true;
                        break;
                    }
                }
            }
        }
        w.write_all(&out)?;
        out.clear();
        if quit {
            return Ok(());
        }
    }
}

fn read_line(r: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    Ok(Some(line.trim_end_matches(['\r', '\n']).to_string()))
}

/// One command: a RESP array of bulk strings, or an inline line (`SET a 1`).
fn read_resp(r: &mut impl BufRead) -> io::Result<Option<Vec<String>>> {
    let Some(line) = read_line(r)? else { return Ok(None) };
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "bad RESP");
    if let Some(n) = line.strip_prefix('*') {
        let n: usize = n.parse().map_err(|_| bad())?;
        if n > 1_000_000 {
            return Err(bad());
        }
        let mut args = Vec::with_capacity(n);
        for _ in 0..n {
            let head = read_line(r)?.ok_or_else(bad)?;
            let len: usize = head.strip_prefix('$').and_then(|x| x.parse().ok()).ok_or_else(bad)?;
            if len > 512 * 1024 * 1024 {
                return Err(bad());
            }
            let mut buf = vec![0u8; len + 2];
            r.read_exact(&mut buf)?;
            buf.truncate(len);
            args.push(String::from_utf8(buf).map_err(|_| bad())?);
        }
        Ok(Some(args))
    } else {
        Ok(Some(line.split_whitespace().map(|s| s.to_string()).collect()))
    }
}

// ---------------------------------------------------------------- HTTP connection

struct Request {
    method: String,
    path: String,
    query: Vec<(String, String)>,
    body: Vec<u8>,
}

fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() && s.is_char_boundary(i + 3) => {
                match u8::from_str_radix(&s[i + 1..i + 3], 16) {
                    Ok(x) => { out.push(x); i += 2; }
                    Err(_) => out.push(b'%'),
                }
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn read_request(r: &mut BufReader<TcpStream>) -> io::Result<Option<Request>> {
    let Some(first) = read_line(r)? else { return Ok(None) };
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut len = 0usize;
    loop {
        let Some(h) = read_line(r)? else { return Ok(None) };
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if len > 64 * 1024 * 1024 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "body too large"));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    let (path, q) = target.split_once('?').unwrap_or((&target, ""));
    let query = q
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (pct_decode(k), pct_decode(v))
        })
        .collect();
    Ok(Some(Request { method, path: path.to_string(), query, body }))
}

fn http_conn(conn: TcpStream, s: &Shared) -> io::Result<()> {
    conn.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut w = conn.try_clone()?;
    let mut r = BufReader::new(conn);
    while let Some(req) = read_request(&mut r)? {
        let (status, ctype, body) = if req.method == "GET" && (req.path == "/" || req.path == "/index.html") {
            (200, "text/html; charset=utf-8", UI.to_string())
        } else {
            match api(&req, s) {
                Ok(v) => (200, "application/json", v.to_json()),
                Err((code, msg)) => (code, "application/json", obj(vec![("error", Value::Str(msg))]).to_json()),
            }
        };
        let reason = match status { 200 => "OK", 400 => "Bad Request", 404 => "Not Found", _ => "Internal Server Error" };
        let head = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n",
            body.len()
        );
        w.write_all(head.as_bytes())?;
        w.write_all(body.as_bytes())?;
    }
    Ok(())
}

fn obj(fields: Vec<(&str, Value)>) -> Value {
    Value::Obj(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

type ApiResult = Result<Value, (u16, String)>;

fn bad(msg: impl Into<String>) -> (u16, String) {
    (400, msg.into())
}

fn ioe(e: io::Error) -> (u16, String) {
    if e.kind() == io::ErrorKind::InvalidInput { (400, e.to_string()) } else { (500, e.to_string()) }
}

fn api(req: &Request, s: &Shared) -> ApiResult {
    let q = |k: &str| req.query.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str());
    let body = || -> Result<Value, (u16, String)> {
        let text = std::str::from_utf8(&req.body).map_err(|_| bad("body is not UTF-8"))?;
        Value::parse(if text.trim().is_empty() { "{}" } else { text }).map_err(|e| bad(format!("bad JSON: {e:?}")))
    };
    let field_str = |b: &Value, k: &str| -> Result<String, (u16, String)> {
        match b.get(k) { Some(Value::Str(x)) => Ok(x.clone()), _ => Err(bad(format!("'{k}' (text) is required"))) }
    };
    let field_id = |b: &Value, k: &str| -> Result<u64, (u16, String)> {
        b.get(k).and_then(|x| x.as_f64()).filter(|x| *x >= 0.0).map(|x| x as u64).ok_or_else(|| bad(format!("'{k}' (number) is required")))
    };
    let qid = |k: &str| -> Result<u64, (u16, String)> { q(k).and_then(|x| x.parse().ok()).ok_or_else(|| bad(format!("'{k}' is required"))) };
    let qcoll = || -> Result<String, (u16, String)> { q("coll").map(|x| x.to_string()).ok_or_else(|| bad("'coll' is required")) };

    let mut st = lock(s);
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/stats") => {
            let x = st.db.stats();
            let kv_keys = st.kv.len();
            Ok(obj(vec![
                ("collections", Value::Num(x.collections as f64)),
                ("documents", Value::Num(x.documents as f64)),
                ("versions", Value::Num(x.versions as f64)),
                ("seq", Value::Num(x.seq as f64)),
                ("log_bytes", Value::Num(x.log_bytes as f64)),
                ("snap_bytes", Value::Num(x.snap_bytes as f64)),
                ("kv_keys", Value::Num(kv_keys as f64)),
                ("kv_unsaved", Value::Num(st.kv_dirty as f64)),
                ("cached_docs", Value::Num(st.cache.len() as f64)),
                ("cache_hits", Value::Num(st.cache.hits as f64)),
                ("cache_misses", Value::Num(st.cache.misses as f64)),
                ("uptime_s", Value::Num(st.started.elapsed().as_secs() as f64)),
                ("embedder", Value::Str(st.db.embedder_name())),
            ]))
        }
        ("GET", "/api/collections") => Ok(Value::Arr(
            st.db
                .collections()
                .into_iter()
                .map(|(n, live, idx)| obj(vec![("name", Value::Str(n)), ("count", Value::Num(live as f64)), ("indexes", Value::Arr(idx.into_iter().map(Value::Str).collect()))]))
                .collect(),
        )),
        ("GET", "/api/doc") => {
            let (c, id) = (qcoll()?, qid("id")?);
            match st.doc(&c, id).map_err(ioe)? {
                Some(d) => Ok(obj(vec![("id", Value::Num(id as f64)), ("doc", d)])),
                None => Err((404, format!("no document {id} in {c}"))),
            }
        }
        ("GET", "/api/list") => {
            let c = qcoll()?;
            let after = q("after").and_then(|x| x.parse().ok());
            let limit = q("limit").and_then(|x| x.parse().ok()).unwrap_or(50usize).min(1000);
            let ids = st.db.ids(&c, after, limit);
            let mut rows = Vec::with_capacity(ids.len());
            for id in ids {
                if let Some(d) = st.doc(&c, id).map_err(ioe)? {
                    rows.push(obj(vec![("id", Value::Num(id as f64)), ("doc", d)]));
                }
            }
            Ok(Value::Arr(rows))
        }
        ("GET", "/api/history") => {
            let (c, id) = (qcoll()?, qid("id")?);
            let h = st.db.history(&c, id).map_err(ioe)?;
            Ok(Value::Arr(h.into_iter().map(|(seq, d)| obj(vec![("seq", Value::Num(seq as f64)), ("doc", d.unwrap_or(Value::Null))])).collect()))
        }
        ("GET", "/api/asof") => {
            let (c, id, seq) = (qcoll()?, qid("id")?, qid("seq")?);
            Ok(obj(vec![("doc", st.db.as_of(&c, id, seq).map_err(ioe)?.unwrap_or(Value::Null))]))
        }
        ("POST", "/api/insert") => {
            let b = body()?;
            let c = field_str(&b, "coll")?;
            match b.get("doc") {
                Some(Value::Arr(docs)) => {
                    let ids = st.db.insert_many(&c, docs.clone()).map_err(ioe)?;
                    Ok(obj(vec![("ids", Value::Arr(ids.into_iter().map(|i| Value::Num(i as f64)).collect()))]))
                }
                Some(d) => Ok(obj(vec![("id", Value::Num(st.db.insert(&c, d.clone()).map_err(ioe)? as f64))])),
                None => Err(bad("'doc' is required")),
            }
        }
        ("POST", "/api/update") => {
            let b = body()?;
            let (c, id) = (field_str(&b, "coll")?, field_id(&b, "id")?);
            let d = b.get("doc").cloned().ok_or_else(|| bad("'doc' is required"))?;
            st.cache.invalidate(&c, id);
            st.db.update(&c, id, d).map_err(ioe)?;
            Ok(obj(vec![("ok", Value::Bool(true))]))
        }
        ("POST", "/api/delete") => {
            let b = body()?;
            let (c, id) = (field_str(&b, "coll")?, field_id(&b, "id")?);
            st.cache.invalidate(&c, id);
            Ok(obj(vec![("deleted", Value::Bool(st.db.delete(&c, id).map_err(ioe)?))]))
        }
        ("POST", "/api/index") => {
            let b = body()?;
            let (c, p) = (field_str(&b, "coll")?, field_str(&b, "path")?);
            if matches!(b.get("text"), Some(Value::Bool(true))) {
                st.db.create_text_index(&c, &p).map_err(ioe)?;
            } else if matches!(b.get("vector"), Some(Value::Bool(true))) {
                st.db.create_vector_index(&c, &p).map_err(ioe)?;
            } else {
                st.db.create_index(&c, &p).map_err(ioe)?;
            }
            Ok(obj(vec![("ok", Value::Bool(true))]))
        }
        ("POST", "/api/find") | ("POST", "/api/nearest") => {
            let b = body()?;
            let c = field_str(&b, "coll")?;
            let mut fs = Vec::new();
            if let Some(Value::Arr(list)) = b.get("filters") {
                for f in list {
                    let path = field_str(f, "path")?;
                    let op = f.get("op").and_then(|o| if let Value::Str(o) = o { Op::parse(o) } else { None }).ok_or_else(|| bad("filter 'op' must be one of = != > >= < <= contains"))?;
                    fs.push(Filter::new(&path, op, f.get("value").cloned().unwrap_or(Value::Null)));
                }
            }
            let limit = b.get("limit").and_then(|x| x.as_f64()).map(|x| x.max(0.0) as usize).unwrap_or(100).min(10_000);
            let t = Instant::now();
            let rows = if req.path == "/api/find" {
                st.db.find(&c, &fs, limit).map_err(ioe)?.into_iter().map(|(id, d)| obj(vec![("id", Value::Num(id as f64)), ("doc", d)])).collect()
            } else {
                let path = field_str(&b, "path")?;
                let v = b.get("vector").and_then(|v| v.as_vector()).ok_or_else(|| bad("'vector' (array of numbers) is required"))?;
                let k = b.get("k").and_then(|x| x.as_f64()).map(|x| x.max(1.0) as usize).unwrap_or(5).min(1000);
                st.db
                    .nearest(&c, &path, &v, k, &fs)
                    .map_err(ioe)?
                    .into_iter()
                    .map(|(id, score, d)| obj(vec![("id", Value::Num(id as f64)), ("score", Value::Num(score as f64)), ("doc", d)]))
                    .collect()
            };
            Ok(obj(vec![("rows", Value::Arr(rows)), ("ms", Value::Num((t.elapsed().as_secs_f64() * 1e5).round() / 100.0))]))
        }
        ("POST", "/api/batch") => {
            // {"writes":[{"op":"insert","coll":..,"doc":..},{"op":"update","coll":..,"id":..,"doc":..},{"op":"delete","coll":..,"id":..}]}
            let b = body()?;
            let Some(Value::Arr(ws)) = b.get("writes") else { return Err(bad("'writes' (array) is required")) };
            let mut writes = Vec::with_capacity(ws.len());
            for w in ws {
                let coll = field_str(w, "coll")?;
                let doc = || w.get("doc").cloned().ok_or_else(|| bad("'doc' is required"));
                writes.push(match field_str(w, "op")?.as_str() {
                    "insert" => DbWrite::Insert { coll, doc: doc()? },
                    "update" => DbWrite::Update { id: field_id(w, "id")?, coll, doc: doc()? },
                    "delete" => DbWrite::Delete { id: field_id(w, "id")?, coll },
                    o => return Err(bad(format!("unknown op {o}: use insert, update or delete"))),
                });
            }
            let ids = st.db.write_batch(writes).map_err(ioe)?;
            st.cache.clear();
            Ok(obj(vec![("ids", Value::Arr(ids.into_iter().map(|i| i.map(|i| Value::Num(i as f64)).unwrap_or(Value::Null)).collect()))]))
        }
        ("POST", "/api/embed") => {
            // {"text": "..."} or {"texts": [...]} -> vectors from the built-in model
            let b = body()?;
            let texts: Vec<String> = match (b.get("text"), b.get("texts")) {
                (Some(Value::Str(t)), _) => vec![t.clone()],
                (_, Some(Value::Arr(a))) => a.iter().map(|x| if let Value::Str(s) = x { s.clone() } else { x.to_json() }).collect(),
                _ => return Err(bad("'text' or 'texts' is required")),
            };
            let vecs: Vec<Vec<f32>> = match crate::db::builtin_model() {
                Some(m) => m.embed_many(&texts).map_err(ioe)?,
                None => texts.iter().map(|t| crate::text::embed(t)).collect(),
            };
            Ok(obj(vec![
                ("model", Value::Str(st.db.embedder_name())),
                ("vectors", Value::Arr(vecs.into_iter().map(|v| Value::Arr(v.into_iter().map(|x| Value::Num(x as f64)).collect())).collect())),
            ]))
        }
        ("POST", "/api/search") => {
            // {"coll","path","query","k","mode":"hybrid|keyword|semantic","vector_path","vector","filters"}
            let b = body()?;
            let (c, p, q) = (field_str(&b, "coll")?, field_str(&b, "path")?, field_str(&b, "query")?);
            let k = b.get("k").and_then(|x| x.as_f64()).map(|x| x.max(1.0) as usize).unwrap_or(10).min(1000);
            let mode = match b.get("mode") {
                None | Some(Value::Null) => SearchMode::Hybrid,
                Some(Value::Str(m)) if m == "hybrid" => SearchMode::Hybrid,
                Some(Value::Str(m)) if m == "keyword" => SearchMode::Keyword,
                Some(Value::Str(m)) if m == "semantic" => SearchMode::Semantic,
                _ => return Err(bad("'mode' is hybrid, keyword or semantic")),
            };
            let mut fs = Vec::new();
            if let Some(Value::Arr(list)) = b.get("filters") {
                for f in list {
                    let path = field_str(f, "path")?;
                    let op = f.get("op").and_then(|o| if let Value::Str(o) = o { Op::parse(o) } else { None }).ok_or_else(|| bad("filter 'op' must be one of = != > >= < <= contains"))?;
                    fs.push(Filter::new(&path, op, f.get("value").cloned().unwrap_or(Value::Null)));
                }
            }
            let vec = b.get("vector").and_then(|v| v.as_vector());
            let vp = match b.get("vector_path") { Some(Value::Str(s)) => s.clone(), _ => "embedding".into() };
            let t = Instant::now();
            let rows = st.db.search(&c, &p, &q, k, mode, vec.as_deref().map(|v| (vp.as_str(), v)), &fs).map_err(ioe)?;
            let rows = rows.into_iter().map(|(id, score, d)| obj(vec![("id", Value::Num(id as f64)), ("score", Value::Num(score as f64)), ("doc", d)])).collect();
            Ok(obj(vec![("rows", Value::Arr(rows)), ("ms", Value::Num((t.elapsed().as_secs_f64() * 1e5).round() / 100.0))]))
        }
        ("POST", "/api/compact") => {
            st.cache.clear();
            st.db.compact().map_err(ioe)?;
            Ok(obj(vec![("ok", Value::Bool(true))]))
        }
        ("POST", "/api/kv") => {
            // {"cmd": ["SET", "a", "1"]} — the same commands as the Redis port.
            let b = body()?;
            let Some(Value::Arr(parts)) = b.get("cmd") else { return Err(bad("'cmd' (array of words) is required")) };
            let args: Vec<String> = parts.iter().map(|p| match p { Value::Str(s) => s.clone(), other => other.to_json() }).collect();
            let r = command(&mut st, &args);
            if let Reply::Err(e) = &r {
                return Err(bad(e.clone()));
            }
            Ok(obj(vec![("result", r.to_value())]))
        }
        ("GET", "/api/kv/keys") => {
            let pattern = q("pattern").unwrap_or("*").to_string();
            let keys = st.kv.keys(&pattern);
            let mut rows = Vec::new();
            for k in keys.into_iter().take(1000) {
                let item = st.kv.item(&k);
                let ttl = st.kv.ttl_ms(&k);
                let (kind, val) = match item {
                    Some(Item::Str(s)) => ("string", Value::Str(s)),
                    Some(Item::List(l)) => ("list", Value::Arr(l.into_iter().map(Value::Str).collect())),
                    Some(Item::Hash(h)) => {
                        let mut f: Vec<(String, Value)> = h.into_iter().map(|(a, b)| (a, Value::Str(b))).collect();
                        f.sort_by(|a, b| a.0.cmp(&b.0));
                        ("hash", Value::Obj(f))
                    }
                    None => continue,
                };
                rows.push(obj(vec![("key", Value::Str(k)), ("type", Value::Str(kind.into())), ("value", val), ("ttl_ms", Value::Num(ttl as f64))]));
            }
            Ok(Value::Arr(rows))
        }
        _ => Err((404, format!("no route {} {}", req.method, req.path))),
    }
}

// ---------------------------------------------------------------- embedded C API (Python etc.)
//
// The same JSON API as HTTP, called in-process: no server, no network.
//   h = strata_open("dir", durable)   -> handle (durable=1: fsync every write) (NULL on error; see strata_last_error)
//   s = strata_call(h, "POST", "/api/insert", "{...}")  -> "200\n{json}" (free with strata_free)
//   strata_close(h)                   -> saves the key-value store and vector graphs

use std::ffi::{c_char, CStr, CString};

pub struct Handle(Shared);

thread_local! {
    static LAST_ERROR: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

unsafe fn cstr<'a>(p: *const c_char) -> &'a str {
    if p.is_null() {
        ""
    } else {
        CStr::from_ptr(p).to_str().unwrap_or("")
    }
}

/// # Safety
/// `dir` must be a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn strata_open(dir: *const c_char, durable: i32) -> *mut Handle {
    let mode = if durable != 0 { crate::db::Durability::Always } else { crate::db::Durability::Flush };
    let opened = Db::open_with(cstr(dir), mode).and_then(|db| Store::new(db, 100_000));
    match opened {
        Ok(st) => Box::into_raw(Box::new(Handle(Arc::new(Mutex::new(st))))),
        Err(e) => {
            LAST_ERROR.with(|l| *l.borrow_mut() = e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// Returns a string owned by the library; free it with `strata_free`.
#[no_mangle]
pub unsafe extern "C" fn strata_last_error() -> *mut c_char {
    let s = LAST_ERROR.with(|l| l.borrow().clone());
    CString::new(s.replace('\0', " ")).unwrap_or_default().into_raw()
}

/// # Safety
/// `h` must come from `strata_open`; the strings must be valid NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn strata_call(h: *mut Handle, method: *const c_char, target: *const c_char, body: *const c_char) -> *mut c_char {
    let out = if h.is_null() {
        "500\n{\"error\":\"closed handle\"}".to_string()
    } else {
        let target = cstr(target);
        let (path, q) = target.split_once('?').unwrap_or((target, ""));
        let query = q
            .split('&')
            .filter(|p| !p.is_empty())
            .map(|p| {
                let (k, v) = p.split_once('=').unwrap_or((p, ""));
                (pct_decode(k), pct_decode(v))
            })
            .collect();
        let req = Request { method: cstr(method).to_string(), path: path.to_string(), query, body: cstr(body).as_bytes().to_vec() };
        match api(&req, &(*h).0) {
            Ok(v) => format!("200\n{}", v.to_json()),
            Err((code, msg)) => format!("{code}\n{}", obj(vec![("error", Value::Str(msg))]).to_json()),
        }
    };
    CString::new(out.replace('\0', " ")).unwrap_or_default().into_raw()
}

/// # Safety
/// `s` must come from this library, and be freed only once.
#[no_mangle]
pub unsafe extern "C" fn strata_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

/// # Safety
/// `h` must come from `strata_open`, and be closed only once.
#[no_mangle]
pub unsafe extern "C" fn strata_close(h: *mut Handle) {
    if h.is_null() {
        return;
    }
    let h = Box::from_raw(h);
    let mut st = lock(&h.0);
    let _ = st.save_kv();
    drop(st);
    drop(h); // dropping the Db saves vector graphs
}
