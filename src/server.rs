//! `strata serve`: one process holding the database, the RAM key-value store and the
//! document cache, reachable two ways:
//!   * HTTP on 127.0.0.1:7070 — a JSON API and the web UI (served at `/`)
//!   * RESP on 127.0.0.1:6380 — the Redis protocol, so `redis-cli -p 6380` and any Redis
//!     client library can talk to it. `DOC.*` commands reach the on-disk documents.
//! Both share one `Store`, so a key set over RESP is visible in the UI and vice versa.
//!
//! Safety: by default the server listens only on this machine, answers only requests addressed
//! to localhost (no DNS rebinding), refuses cross-site requests from web pages (POST needs
//! `Content-Type: application/json`; a foreign `Origin` is refused) and closes Redis connections
//! that start talking HTTP (the cross-protocol trick against Redis). With a password set
//! (`STRATA_PASSWORD` or `--password-file`), every client must sign in: `AUTH <password>` on the
//! Redis port, `Authorization: Bearer <password>` over HTTP. `strata serve` refuses to listen on
//! another address without one. There is no TLS: across machines, use an SSH tunnel or a TLS proxy.

use crate::db::{Db, Filter, Op, SearchMode, SearchQuery, Write as DbWrite};
use crate::json::Value;
use crate::kv::{DocCache, Item, Kv};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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

    /// Read-through: RAM cache first, disk on a miss. Strata's own collections (`_kv`, which
    /// autosave rewrites) are always read from disk.
    pub fn doc(&mut self, coll: &str, id: u64) -> io::Result<Option<Value>> {
        if coll.starts_with('_') {
            return self.db.get(coll, id);
        }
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

/// Settings for `serve_on`.
pub struct ServeOptions {
    /// Answer only requests addressed to localhost (set when listening on a loopback address).
    pub local_only: bool,
    /// Web origins allowed to call the HTTP API from a browser (besides the UI itself).
    pub allow_origins: Vec<String>,
    /// Compact when the log is larger than this many bytes and twice the snapshot (0 = never).
    pub compact_at: u64,
    /// Save and exit cleanly on Ctrl-C / SIGTERM.
    pub handle_signals: bool,
    /// When set, clients must sign in with it (RESP `AUTH`, HTTP `Authorization: Bearer`).
    pub password: Option<String>,
    /// Connections served at once (both ports); more are turned away.
    pub max_clients: usize,
}

impl Default for ServeOptions {
    fn default() -> ServeOptions {
        ServeOptions { local_only: true, allow_origins: Vec::new(), compact_at: 1 << 30, handle_signals: false, password: None, max_clients: 1000 }
    }
}

/// "localhost" or a loopback IP address ("127.0.0.1", "::1", "[::1]"). Not a name that merely
/// starts with "127.": "127.attacker.example" is somebody else's host.
pub fn is_loopback(host: &str) -> bool {
    let h = host.strip_prefix('[').and_then(|x| x.strip_suffix(']')).unwrap_or(host);
    h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Compare a password without stopping at the first wrong byte.
fn same_secret(given: &[u8], want: &[u8]) -> bool {
    let mut diff = (given.len() != want.len()) as u8;
    for i in 0..want.len() {
        diff |= want[i] ^ given.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

/// Counts open connections; the slot is given back when the connection ends.
struct Slot(Arc<AtomicUsize>);

impl Slot {
    fn take(n: &Arc<AtomicUsize>, max: usize) -> Option<Slot> {
        if n.fetch_add(1, Ordering::SeqCst) >= max {
            n.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        Some(Slot(n.clone()))
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub fn serve(store: Store, host: &str, http_port: u16, resp_port: u16) -> io::Result<()> {
    let http = TcpListener::bind((host, http_port))?;
    let resp = TcpListener::bind((host, resp_port))?;
    println!("Strata serving");
    println!("  web UI + JSON API  http://{host}:{http_port}/");
    println!("  Redis protocol     {host}:{resp_port}   (try: redis-cli -p {resp_port})");
    println!("  embedder           {}", crate::db::embedder_status());
    serve_on(store, http, resp, ServeOptions { local_only: is_loopback(host), handle_signals: true, password: std::env::var("STRATA_PASSWORD").ok().filter(|p| !p.is_empty()), ..Default::default() })
}

/// Serve on listeners that are already bound (tests bind port 0).
pub fn serve_on(store: Store, http: TcpListener, resp: TcpListener, opts: ServeOptions) -> io::Result<()> {
    let shared: Shared = Arc::new(Mutex::new(store));
    let opts = Arc::new(opts);
    if opts.handle_signals {
        stop::install();
    }

    // Background upkeep: save the RAM key-value store every 10 s when it changed, vector graphs
    // every 5 minutes when they changed, compact a log that has grown large, and on Ctrl-C /
    // SIGTERM save everything and exit.
    let s = shared.clone();
    let o = opts.clone();
    thread::spawn(move || {
        let mut last_graphs = Instant::now();
        let mut ticks = 0u64;
        loop {
            thread::sleep(Duration::from_millis(200));
            if stop::requested() {
                let mut st = lock(&s);
                if let Err(e) = st.save_kv() {
                    eprintln!("strata: saving the key-value store failed: {e}");
                }
                if let Err(e) = st.db.save_vector_indexes() {
                    eprintln!("strata: saving the vector graphs failed: {e}");
                }
                eprintln!("strata: saved; stopped");
                std::process::exit(0);
            }
            ticks += 1;
            if ticks % 50 == 0 {
                upkeep(&mut lock(&s), &mut last_graphs, o.compact_at);
            }
        }
    });

    let open = Arc::new(AtomicUsize::new(0));
    let (s, o, n) = (shared.clone(), opts.clone(), open.clone());
    thread::spawn(move || {
        for mut conn in resp.incoming().flatten() {
            let Some(slot) = Slot::take(&n, o.max_clients) else {
                let _ = conn.write_all(b"-ERR max number of clients reached\r\n");
                continue;
            };
            let (s, o) = (s.clone(), o.clone());
            thread::spawn(move || {
                let _slot = slot;
                let _ = resp_conn(conn, &s, &o);
            });
        }
    });

    for mut conn in http.incoming().flatten() {
        let Some(slot) = Slot::take(&open, opts.max_clients) else {
            let _ = conn.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            continue;
        };
        let s = shared.clone();
        let o = opts.clone();
        thread::spawn(move || {
            let _slot = slot;
            let _ = http_conn(conn, &s, &o);
        });
    }
    Ok(())
}

/// Every 10 s: save the key-value store if it changed, changed vector graphs every 5 minutes,
/// and compact a log larger than `compact_at` and twice the snapshot.
fn upkeep(st: &mut Store, last_graphs: &mut Instant, compact_at: u64) {
    if st.kv_dirty > 0 {
        if let Err(e) = st.save_kv() {
            eprintln!("strata: key-value autosave failed: {e}");
        }
    }
    if last_graphs.elapsed() >= Duration::from_secs(300) && st.db.graphs_dirty() {
        if let Err(e) = st.db.save_vector_indexes() {
            eprintln!("strata: saving the vector graphs failed: {e}");
        }
        *last_graphs = Instant::now();
    }
    let x = st.db.stats();
    if compact_at > 0 && x.log_bytes > compact_at && x.log_bytes > 2 * x.snap_bytes && x.read_only_reason.is_none() {
        let t = Instant::now();
        st.cache.clear();
        match st.db.compact() {
            Ok(()) => eprintln!("strata: compacted a {} MB log in {:.1} s", x.log_bytes >> 20, t.elapsed().as_secs_f64()),
            Err(e) => eprintln!("strata: compaction failed: {e}"),
        }
    }
}

/// Clean stop on Ctrl-C / SIGTERM: the handler only sets a flag; the upkeep thread saves and exits.
mod stop {
    use super::{AtomicBool, Ordering};
    static STOP: AtomicBool = AtomicBool::new(false);

    pub fn request() {
        STOP.store(true, Ordering::SeqCst);
    }

    pub fn requested() -> bool {
        STOP.load(Ordering::SeqCst)
    }

    #[cfg(unix)]
    pub fn install() {
        extern "C" fn on_signal(_: i32) {
            STOP.store(true, Ordering::SeqCst);
        }
        extern "C" {
            fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        }
        unsafe {
            signal(2, on_signal); // SIGINT
            signal(15, on_signal); // SIGTERM
        }
    }

    #[cfg(windows)]
    pub fn install() {
        unsafe extern "system" fn on_ctrl(_: u32) -> i32 {
            STOP.store(true, Ordering::SeqCst);
            1
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
        }
        unsafe {
            SetConsoleCtrlHandler(Some(on_ctrl), 1);
        }
    }

    #[cfg(not(any(unix, windows)))]
    pub fn install() {}
}

// ---------------------------------------------------------------- commands (RESP + HTTP)

pub enum Reply {
    Ok(String),
    Err(String),
    /// An error with its own code instead of ERR ("NOAUTH Authentication required.").
    Code(String),
    Int(i64),
    Bulk(Option<String>),
    Arr(Vec<Reply>),
}

impl Reply {
    fn write_resp(&self, out: &mut Vec<u8>) {
        match self {
            Reply::Ok(s) => out.extend_from_slice(format!("+{s}\r\n").as_bytes()),
            Reply::Err(s) => out.extend_from_slice(format!("-ERR {}\r\n", s.replace(['\r', '\n'], " ")).as_bytes()),
            Reply::Code(s) => out.extend_from_slice(format!("-{}\r\n", s.replace(['\r', '\n'], " ")).as_bytes()),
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
            Reply::Err(s) | Reply::Code(s) => obj(vec![("error", Value::Str(s.clone()))]),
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

fn positive(s: &str) -> Result<u64, String> {
    match int_arg(s)? {
        n if n > 0 => Ok(n as u64),
        _ => Err("invalid expire time in 'set' command".into()),
    }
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
        "AUTH" => return Err("AUTH <password> called without any password configured (start the server with STRATA_PASSWORD)".into()),
        "SET" => {
            need(2)?;
            let mut ttl = None;
            let mut i = 2;
            while i < a.len() {
                match a[i].to_ascii_uppercase().as_str() {
                    "EX" if i + 1 < a.len() => { ttl = Some(positive(&a[i + 1])?.saturating_mul(1000)); i += 2; }
                    "PX" if i + 1 < a.len() => { ttl = Some(positive(&a[i + 1])?); i += 2; }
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
        "DECRBY" => { need(2)?; Reply::Int(kv.incr_by(&a[0], int_arg(&a[1])?.checked_neg().ok_or("value is not an integer or out of range")?).map_err(kv_err)?) }
        "EXPIRE" => { need(2)?; Reply::Int(kv.expire(&a[0], (int_arg(&a[1])?.max(0) as u64).saturating_mul(1000)) as i64) }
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
        "SAVE" | "BGSAVE" => {
            st.save_kv().map_err(|e| e.to_string())?;
            st.db.save_vector_indexes().map_err(|e| e.to_string())?;
            Reply::Ok("OK".into())
        }
        "INFO" => bulk(info(st)),
        // Bridge into the on-disk document store.
        "DOC.GET" => {
            need(2)?;
            let id = int_arg(&a[1])? as u64;
            Reply::Bulk(st.doc(&a[0], id).map_err(|e| e.to_string())?.map(|v| v.to_json()))
        }
        "DOC.INSERT" => {
            need(2)?;
            own_collection(&a[0])?;
            let doc = Value::parse(&a[1..].join(" ")).map_err(|e| format!("bad JSON: {e:?}"))?;
            Reply::Int(st.db.insert(&a[0], doc).map_err(|e| e.to_string())? as i64)
        }
        "DOC.DEL" => {
            need(2)?;
            own_collection(&a[0])?;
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

/// Collections whose names start with `_` hold Strata's own data (the saved key-value store):
/// clients may read them, not change them.
fn own_collection(coll: &str) -> Result<(), String> {
    if coll.starts_with('_') {
        return Err(format!("{coll} belongs to Strata itself and cannot be changed by clients"));
    }
    Ok(())
}

fn info(st: &mut Store) -> String {
    let s = st.db.stats();
    format!(
        "# Server\r\nstrata_version:{}\r\nuptime_in_seconds:{}\r\n# Keyspace\r\nkeys:{}\r\nkv_unsaved_writes:{}\r\n# Documents\r\ncollections:{}\r\ndocuments:{}\r\nversions:{}\r\nseq:{}\r\nlog_bytes:{}\r\nsnap_bytes:{}\r\n# Cache\r\ncached_docs:{}\r\ncache_hits:{}\r\ncache_misses:{}\r\n",
        env!("CARGO_PKG_VERSION"), st.started.elapsed().as_secs(), st.kv.len(), st.kv_dirty, s.collections, s.documents, s.versions, s.seq,
        s.log_bytes, s.snap_bytes, st.cache.len(), st.cache.hits, st.cache.misses
    )
}

// ---------------------------------------------------------------- RESP connection

/// Largest bulk string accepted (the document limit plus room).
const MAX_BULK: usize = 64 << 20;
/// Longest inline command or header line.
const MAX_LINE: usize = 1 << 20;
/// Commands run under one lock before replies are written.
const MAX_BATCH: usize = 1024;

/// One command parsed from the input buffer.
enum Parsed {
    Cmd(Vec<String>),
    /// Framing was fine but an argument is not UTF-8 text: answer with an error, keep going.
    BadArg(&'static str),
}

/// Parse one command from the front of `buf` if it is all there: Ok(None) when more bytes are
/// needed, Err for a protocol error (the connection is then closed, as Redis does).
fn parse_buffered(buf: &[u8]) -> Result<Option<(Parsed, usize)>, String> {
    let line_end = |from: usize| -> Result<Option<usize>, String> {
        match buf[from..].iter().position(|&b| b == b'\n') {
            Some(i) => Ok(Some(from + i)),
            None if buf.len() - from > MAX_LINE => Err("line too long".into()),
            None => Ok(None),
        }
    };
    let trim = |b: &[u8]| -> String { String::from_utf8_lossy(b.strip_suffix(b"\r").unwrap_or(b)).into_owned() };
    if buf.is_empty() {
        return Ok(None);
    }
    if buf[0] != b'*' {
        let Some(e) = line_end(0)? else { return Ok(None) };
        let raw = &buf[..e];
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        return Ok(Some(match std::str::from_utf8(raw) {
            Ok(line) => (Parsed::Cmd(line.split_whitespace().map(|s| s.to_string()).collect()), e + 1),
            Err(_) => (Parsed::BadArg("commands must be UTF-8 text"), e + 1),
        }));
    }
    let Some(e) = line_end(0)? else { return Ok(None) };
    let n: usize = trim(&buf[1..e]).parse().map_err(|_| "invalid multibulk length".to_string())?;
    if n > 1_000_000 {
        return Err("invalid multibulk length".into());
    }
    let mut i = e + 1;
    let mut args = Vec::with_capacity(n.min(64));
    let mut bad_text = false;
    for _ in 0..n {
        let Some(e) = line_end(i)? else { return Ok(None) };
        let head = trim(&buf[i..e]);
        let len: usize = head.strip_prefix('$').and_then(|x| x.parse().ok()).ok_or_else(|| format!("expected '$', got '{}'", head.chars().take(20).collect::<String>()))?;
        if len > MAX_BULK {
            return Err("invalid bulk length".into());
        }
        let start = e + 1;
        if buf.len() < start + len + 2 {
            return Ok(None);
        }
        if &buf[start + len..start + len + 2] != b"\r\n" {
            return Err("bulk string not followed by CRLF".into());
        }
        match std::str::from_utf8(&buf[start..start + len]) {
            Ok(a) => args.push(a.to_string()),
            Err(_) => bad_text = true,
        }
        i = start + len + 2;
    }
    Ok(Some((if bad_text { Parsed::BadArg("arguments must be UTF-8 text") } else { Parsed::Cmd(args) }, i)))
}

/// Run parsed commands under the lock, appending replies to `out`. Between slow commands the
/// lock is let go so other clients get a turn. Returns true when the connection should close.
/// `authed` is false until the client signs in (when the server has a password).
fn run_batch(batch: &[Parsed], s: &Shared, out: &mut Vec<u8>, password: Option<&str>, authed: &mut bool) -> bool {
    let mut st = lock(s);
    let mut held = Instant::now();
    for p in batch {
        if held.elapsed() > Duration::from_millis(5) {
            drop(st);
            st = lock(s);
            held = Instant::now();
        }
        match p {
            Parsed::Cmd(args) if args.is_empty() => {}
            Parsed::Cmd(args) => {
                let name = args[0].to_ascii_uppercase();
                if name == "QUIT" {
                    out.extend_from_slice(b"+OK\r\n");
                    return true;
                }
                if name == "POST" || name == "HOST:" || name == "GET" && args.get(2).is_some_and(|v| v.starts_with("HTTP/")) {
                    eprintln!("strata: closed a Redis-port connection that sent an HTTP request (possible cross-protocol attack)");
                    return true;
                }
                if let Some(pw) = password {
                    if name == "AUTH" {
                        // AUTH <password> or AUTH default <password> (Redis 6 form)
                        let given = match args.len() {
                            2 => Some(&args[1]),
                            3 if args[1] == "default" => Some(&args[2]),
                            _ => None,
                        };
                        *authed = given.is_some_and(|g| same_secret(g.as_bytes(), pw.as_bytes()));
                        if *authed {
                            out.extend_from_slice(b"+OK\r\n");
                        } else {
                            Reply::Code("WRONGPASS invalid username-password pair or user is disabled.".into()).write_resp(out);
                        }
                        continue;
                    }
                    if !*authed {
                        Reply::Code("NOAUTH Authentication required.".into()).write_resp(out);
                        continue;
                    }
                }
                command(&mut st, args).write_resp(out);
            }
            Parsed::BadArg(m) => Reply::Err((*m).into()).write_resp(out),
        }
    }
    false
}

fn resp_conn(conn: TcpStream, s: &Shared, o: &ServeOptions) -> io::Result<()> {
    conn.set_nodelay(true)?;
    let password = o.password.as_deref();
    let mut authed = password.is_none();
    let mut w = conn.try_clone()?;
    let mut r = conn;
    let mut inbuf: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut chunk = vec![0u8; 64 * 1024];
    let mut out: Vec<u8> = Vec::with_capacity(64 * 1024);
    loop {
        // Every command that is completely in the buffer, parsed without the lock.
        let mut used = 0;
        let mut batch = Vec::new();
        let mut fatal = None;
        while batch.len() < MAX_BATCH {
            match parse_buffered(&inbuf[used..]) {
                Ok(Some((p, n))) => {
                    used += n;
                    batch.push(p);
                }
                Ok(None) => break,
                Err(e) => {
                    fatal = Some(e);
                    break;
                }
            }
        }
        inbuf.drain(..used);
        if !batch.is_empty() {
            let quit = run_batch(&batch, s, &mut out, password, &mut authed);
            w.write_all(&out)?;
            if out.capacity() > 1 << 20 {
                out = Vec::with_capacity(64 * 1024);
            } else {
                out.clear();
            }
            if quit {
                return Ok(());
            }
        }
        if let Some(e) = fatal {
            let _ = w.write_all(format!("-ERR Protocol error: {e}\r\n").as_bytes());
            return Ok(());
        }
        if batch.len() == MAX_BATCH {
            continue; // more complete commands may be waiting
        }
        if inbuf.is_empty() && inbuf.capacity() > 4 << 20 {
            inbuf = Vec::with_capacity(64 * 1024);
        }
        // Wait for more input; no lock is held here.
        let n = r.read(&mut chunk)?;
        if n == 0 {
            return Ok(());
        }
        inbuf.extend_from_slice(&chunk[..n]);
    }
}

fn read_line(r: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut buf = Vec::new();
    let n = r.by_ref().take(MAX_LINE as u64 + 1).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > MAX_LINE {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "line too long"));
    }
    let line = String::from_utf8(buf).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "line is not UTF-8"))?;
    Ok(Some(line.trim_end_matches(['\r', '\n']).to_string()))
}

// ---------------------------------------------------------------- HTTP connection

struct Request {
    method: String,
    path: String,
    query: Vec<(String, String)>,
    body: Vec<u8>,
    host: Option<String>,
    origin: Option<String>,
    content_type: String,
    chunked: bool,
    /// The `Authorization` header.
    auth: Option<String>,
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
    let (mut len, mut host, mut origin, mut content_type, mut chunked, mut auth) = (0usize, None, None, String::new(), false, None);
    for n in 0.. {
        let Some(h) = read_line(r)? else { return Ok(None) };
        if h.is_empty() {
            break;
        }
        if n > 200 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "too many headers"));
        }
        if let Some((k, v)) = h.split_once(':') {
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
            match k.as_str() {
                "content-length" => len = v.parse().map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad Content-Length"))?,
                "host" => host = Some(v.to_string()),
                "origin" => origin = Some(v.to_string()),
                "content-type" => content_type = v.to_ascii_lowercase(),
                "transfer-encoding" => chunked = true,
                "authorization" => auth = Some(v.to_string()),
                _ => {}
            }
        }
    }
    if len > 64 * 1024 * 1024 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "body too large"));
    }
    let mut body = vec![0u8; if chunked { 0 } else { len }];
    r.read_exact(&mut body)?;
    let (path, q) = target.split_once('?').unwrap_or((&target, ""));
    Ok(Some(Request { method, path: path.to_string(), query: parse_query(q), body, host, origin, content_type, chunked, auth }))
}

fn parse_query(q: &str) -> Vec<(String, String)> {
    q.split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (pct_decode(k), pct_decode(v))
        })
        .collect()
}

/// The host part of a Host header ("127.0.0.1:7070" -> "127.0.0.1", "[::1]:7070" -> "::1").
fn host_name(h: &str) -> &str {
    if let Some(rest) = h.strip_prefix('[') {
        return rest.split(']').next().unwrap_or("");
    }
    h.rsplit_once(':').map(|(a, _)| a).unwrap_or(h)
}

/// Refuse what a web page could send to a local server (CSRF, DNS rebinding), and chunked bodies.
fn http_guard(req: &Request, o: &ServeOptions) -> Result<(), (u16, String)> {
    if req.chunked {
        return Err((411, "send the body with Content-Length (chunked bodies are not supported)".into()));
    }
    if o.local_only {
        if let Some(h) = &req.host {
            if !is_loopback(host_name(h)) {
                return Err((403, format!("this server answers only requests addressed to localhost, not {h}")));
            }
        }
    }
    if let Some(origin) = &req.origin {
        let own = req.host.as_ref().is_some_and(|h| origin == &format!("http://{h}"));
        if !own && !o.allow_origins.iter().any(|a| a == origin) {
            return Err((403, format!("requests from web pages at {origin} are refused (start strata serve with --allow-origin {origin} to allow them)")));
        }
    }
    if let Some(pw) = &o.password {
        // The web UI page itself holds no data; everything else needs the password.
        let page = req.method == "GET" && (req.path == "/" || req.path == "/index.html");
        let given = req.auth.as_deref().and_then(|a| a.strip_prefix("Bearer ")).unwrap_or("");
        if !page && !same_secret(given.trim().as_bytes(), pw.as_bytes()) {
            return Err((401, "sign in: send Authorization: Bearer <password>".into()));
        }
    }
    if req.method == "POST" && !req.content_type.starts_with("application/json") {
        return Err((415, "send JSON with Content-Type: application/json".into()));
    }
    Ok(())
}

fn http_conn(conn: TcpStream, s: &Shared, o: &ServeOptions) -> io::Result<()> {
    conn.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut w = conn.try_clone()?;
    let mut r = BufReader::new(conn);
    while let Some(req) = read_request(&mut r)? {
        let (status, ctype, body) = if let Err((code, msg)) = http_guard(&req, o) {
            (code, "application/json", obj(vec![("error", Value::Str(msg))]).to_json())
        } else if req.method == "GET" && (req.path == "/" || req.path == "/index.html") {
            (200, "text/html; charset=utf-8", UI.to_string())
        } else {
            match api(&req, s) {
                Ok(v) => (200, "application/json", v.to_json()),
                Err((code, msg)) => (code, "application/json", obj(vec![("error", Value::Str(msg))]).to_json()),
            }
        };
        let reason = match status {
            200 => "OK",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            411 => "Length Required",
            415 => "Unsupported Media Type",
            _ => "Internal Server Error",
        };
        let close = req.chunked;
        let head = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\n{}{}\r\n",
            body.len(),
            if status == 401 { "WWW-Authenticate: Bearer realm=\"strata\"\r\n" } else { "" },
            if close { "Connection: close\r\n" } else { "" }
        );
        w.write_all(head.as_bytes())?;
        w.write_all(body.as_bytes())?;
        if close {
            return Ok(());
        }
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

    if req.method == "POST" && req.path == "/api/embed" {
        // {"text": "..."} or {"texts": [...]} -> vectors from the built-in model. Needs no data,
        // so it runs without the lock and never holds up other clients.
        let b = body()?;
        let texts: Vec<String> = match (b.get("text"), b.get("texts")) {
            (Some(Value::Str(t)), _) => vec![t.clone()],
            (_, Some(Value::Arr(a))) => a.iter().map(|x| if let Value::Str(s) = x { s.clone() } else { x.to_json() }).collect(),
            _ => return Err(bad("'text' or 'texts' is required")),
        };
        if texts.len() > 2048 {
            return Err(bad("send at most 2,048 texts per request"));
        }
        let (name, vecs): (String, Vec<Vec<f32>>) = match crate::db::builtin_model() {
            Some(m) => (m.name.clone(), m.embed_many(&texts)),
            None => ("hash".into(), texts.iter().map(|t| crate::text::embed(t)).collect()),
        };
        return Ok(obj(vec![
            ("model", Value::Str(name)),
            ("vectors", Value::Arr(vecs.into_iter().map(|v| Value::Arr(v.into_iter().map(|x| Value::Num(x as f64)).collect())).collect())),
        ]));
    }

    // Embedding a search query takes milliseconds: do it before taking the lock.
    let query_vector = if req.method == "POST" && req.path == "/api/search" {
        body().ok().and_then(|b| {
            let keyword = matches!(b.get("mode"), Some(Value::Str(m)) if m == "keyword");
            match b.get("query") {
                Some(Value::Str(q)) if !keyword && b.get("vector").is_none() && !q.trim().is_empty() => Some(Db::embed_query(q)),
                _ => None,
            }
        })
    } else {
        None
    };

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
                ("embedder_status", Value::Str(crate::db::embedder_status())),
                ("version", Value::Str(env!("CARGO_PKG_VERSION").into())),
                ("read_only_reason", x.read_only_reason.clone().map(Value::Str).unwrap_or(Value::Null)),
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
            own_collection(&c).map_err(|e| (403, e))?;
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
            own_collection(&c).map_err(|e| (403, e))?;
            let d = b.get("doc").cloned().ok_or_else(|| bad("'doc' is required"))?;
            st.cache.invalidate(&c, id);
            st.db.update(&c, id, d).map_err(ioe)?;
            Ok(obj(vec![("ok", Value::Bool(true))]))
        }
        ("POST", "/api/delete") => {
            let b = body()?;
            let (c, id) = (field_str(&b, "coll")?, field_id(&b, "id")?);
            own_collection(&c).map_err(|e| (403, e))?;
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
                let after = b.get("after").and_then(|x| x.as_f64()).filter(|x| *x >= 0.0).map(|x| x as u64);
                st.db.find_after(&c, &fs, after, limit).map_err(ioe)?.into_iter().map(|(id, d)| obj(vec![("id", Value::Num(id as f64)), ("doc", d)])).collect()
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
                own_collection(&coll).map_err(|e| (403, e))?;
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
            let min_score = b.get("min_score").and_then(|x| x.as_f64()).map(|x| x as f32);
            let t = Instant::now();
            let sq = SearchQuery { coll: &c, path: &p, query: &q, k, mode, vector: vec.as_deref().map(|v| (vp.as_str(), v)), filters: &fs, min_score, query_vector };
            let rows = st.db.search_query(&sq).map_err(ioe)?;
            let rows = rows.into_iter().map(|(id, score, d)| obj(vec![("id", Value::Num(id as f64)), ("score", Value::Num(score as f64)), ("doc", d)])).collect();
            Ok(obj(vec![("rows", Value::Arr(rows)), ("ms", Value::Num((t.elapsed().as_secs_f64() * 1e5).round() / 100.0))]))
        }
        ("POST", "/api/shutdown") if req.host.is_some() => {
            // `Stop Strata.cmd`: the upkeep thread saves everything, then the server exits.
            stop::request();
            Ok(obj(vec![("ok", Value::Bool(true))]))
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

/// A database opened inside another program (Python through the C API, Node.js through
/// `node.rs`): the HTTP API without sockets, with the server's background care (key-value
/// autosave every 10 s, graph saves, compaction).
pub struct Embedded {
    store: Shared,
    closing: Arc<AtomicBool>,
    /// Set after a panic inside Strata: the state may be inconsistent, so nothing more is done.
    failed: AtomicBool,
}

pub fn embedded_open(dir: &str, durable: bool) -> io::Result<Embedded> {
    let mode = if durable { crate::db::Durability::Always } else { crate::db::Durability::Flush };
    let store: Shared = Arc::new(Mutex::new(Store::new(Db::open_with(dir, mode)?, 100_000)?));
    let closing = Arc::new(AtomicBool::new(false));
    let (weak, stop) = (Arc::downgrade(&store), closing.clone());
    thread::spawn(move || {
        let (mut last_graphs, mut ticks) = (Instant::now(), 0u64);
        loop {
            thread::sleep(Duration::from_millis(200));
            if stop.load(Ordering::SeqCst) {
                return;
            }
            ticks += 1;
            if ticks % 50 == 0 {
                let Some(s) = weak.upgrade() else { return };
                upkeep(&mut lock(&s), &mut last_graphs, 1 << 30);
            }
        }
    });
    Ok(Embedded { store, closing, failed: AtomicBool::new(false) })
}

/// One API call: returns "status\njson".
pub fn embedded_call(e: &Embedded, method: &str, target: &str, body: &str) -> String {
    const BUG: &str = "500\n{\"error\":\"Strata hit an internal error (a bug); reopen the database\"}";
    if e.failed.load(Ordering::SeqCst) {
        return BUG.into();
    }
    let (path, q) = target.split_once('?').unwrap_or((target, ""));
    let req = Request {
        method: method.to_string(),
        path: path.to_string(),
        query: parse_query(q),
        body: body.as_bytes().to_vec(),
        host: None,
        origin: None,
        content_type: "application/json".into(),
        chunked: false,
        auth: None, // in-process: the caller already has the files
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| api(&req, &e.store))) {
        Ok(Ok(v)) => format!("200\n{}", v.to_json()),
        Ok(Err((code, msg))) => format!("{code}\n{}", obj(vec![("error", Value::Str(msg))]).to_json()),
        Err(_) => {
            e.failed.store(true, Ordering::SeqCst);
            BUG.into()
        }
    }
}

/// Save and close. Returns once the folder is free (the background thread has let go).
pub fn embedded_close(e: Embedded) {
    e.closing.store(true, Ordering::SeqCst);
    let store = e.store;
    if !e.failed.load(Ordering::SeqCst) {
        let _ = lock(&store).save_kv();
    }
    let t = Instant::now();
    while Arc::strong_count(&store) > 1 && t.elapsed() < Duration::from_secs(60) {
        thread::sleep(Duration::from_millis(1));
    }
    drop(store); // the last reference: the Db closes here, saving its vector graphs
}

pub struct Handle(Embedded);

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
    match embedded_open(cstr(dir), durable != 0) {
        Ok(e) => Box::into_raw(Box::new(Handle(e))),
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
    let out = if h.is_null() { "500\n{\"error\":\"closed handle\"}".to_string() } else { embedded_call(&(*h).0, cstr(method), cstr(target), cstr(body)) };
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
    if !h.is_null() {
        embedded_close(Box::from_raw(h).0);
    }
}
