//! The database: collections of JSON documents kept ON DISK, every version kept until compaction,
//! secondary indexes on JSON paths, filters, text and vector search, and crash-safe persistence.
//!
//! Memory holds only keys, the disk location of each version and the indexes (a Bitcask-style
//! keydir); document bodies are read from the files on demand, and files are read and written as
//! streams, so the data can be larger than RAM.
//!
//! Files in the data directory:
//!   strata.log   write-ahead log (every change, appended before it is applied)
//!   strata.snap  compacted state, written atomically; log records with seq <= its seq are skipped
//!   *.hnsw       saved vector-index graphs: derived data, rebuilt from the documents whenever a
//!                file is missing, damaged, from another index or model, or out of step with the log

use crate::crc::crc32;
use crate::hnsw::Hnsw;
use crate::json::Value;
use crate::model::{Model, ModelSource};
use crate::text::{self, Bm25};
use crate::wal::{self, Record, Wal, OP_DELETE, OP_INDEX, OP_PUT};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Up to this many vectors, `nearest` scans them all (exact, ~1 ms per 10k at 384-d).
const BRUTE_MAX: usize = 20_000;
const OP_META: u8 = 4; // snapshot only: seq = snapshot seq, id = the collection's next id
const OP_VINDEX: u8 = 5; // body = JSON path of a vector field
const OP_TINDEX: u8 = 6; // body = JSON path of a text field
const OP_TXN_BEGIN: u8 = 7; // id = number of records that follow
const OP_TXN_END: u8 = 8;
/// Hot documents kept parsed in RAM per collection (two generations, ~LRU).
pub const DEFAULT_HOT_DOCS: usize = 50_000;
/// Largest document (its JSON text): a log record must stay within `wal::MAX_RECORD`.
pub const MAX_DOC_BYTES: usize = 60 << 20;
/// Texts embedded together (on all cores) when an index is built or the log is replayed.
const EMBED_BATCH: usize = 2048;
/// Below this similarity a semantic hit from Creative4AI MiniLang is noise, for a model file that
/// does not carry its own measured floor (`min_similarity`, written by `training/calibrate_floor.py`;
/// v3 measures 0.194: 95% of unrelated documents score below it, 99.7% of related ones above).
const MODEL_FLOOR: f32 = 0.20;
/// The same for the hashing embedder.
const HASH_FLOOR: f32 = 0.15;
const SNAP: u8 = 0;
const LOG: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Durability {
    /// fsync after every write: survives power loss (default).
    Always,
    /// Hand to the OS after every write: survives a process crash, not a power cut.
    Flush,
    /// Hand to the OS after every write; the caller decides when to fsync with `sync()`.
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
    /// String contains (case-insensitive), or array contains the value.
    Contains,
}

impl Op {
    pub fn parse(s: &str) -> Option<Op> {
        Some(match s {
            "=" | "==" => Op::Eq,
            "!=" => Op::Ne,
            ">" => Op::Gt,
            ">=" => Op::Ge,
            "<" => Op::Lt,
            "<=" => Op::Le,
            "contains" | "~" => Op::Contains,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Filter {
    pub path: String,
    pub op: Op,
    pub value: Value,
}

impl Filter {
    pub fn new(path: &str, op: Op, value: Value) -> Filter {
        Filter { path: path.to_string(), op, value }
    }

    pub fn matches(&self, doc: &Value) -> bool {
        let Some(v) = doc.get_path(&self.path) else { return self.op == Op::Ne };
        let c = v.total_cmp(&self.value);
        match self.op {
            Op::Eq => c == Ordering::Equal,
            Op::Ne => c != Ordering::Equal,
            Op::Gt => same_kind(v, &self.value) && c == Ordering::Greater,
            Op::Ge => same_kind(v, &self.value) && c != Ordering::Less,
            Op::Lt => same_kind(v, &self.value) && c == Ordering::Less,
            Op::Le => same_kind(v, &self.value) && c != Ordering::Greater,
            Op::Contains => match (v, &self.value) {
                (Value::Str(s), Value::Str(n)) => s.to_lowercase().contains(&n.to_lowercase()),
                (Value::Arr(a), x) => a.iter().any(|e| e.total_cmp(x) == Ordering::Equal),
                _ => false,
            },
        }
    }
}

fn same_kind(a: &Value, b: &Value) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

/// An index key: scalar JSON values in their total order.
#[derive(Clone, Debug)]
struct Key(Value);
impl PartialEq for Key {
    fn eq(&self, o: &Key) -> bool {
        self.0.total_cmp(&o.0) == Ordering::Equal
    }
}
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Key) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Key {
    fn cmp(&self, o: &Key) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

fn index_key(doc: &Value, path: &str) -> Option<Key> {
    match doc.get_path(path)? {
        v @ (Value::Null | Value::Bool(_) | Value::Num(_) | Value::Str(_)) => Some(Key(v.clone())),
        _ => None,
    }
}

/// Where a document version's JSON body lives.
#[derive(Clone, Copy, Debug)]
struct Loc {
    file: u8,
    pos: u64,
    len: u32,
}

type Index = BTreeMap<Key, BTreeSet<u64>>;

#[derive(Default)]
struct Collection {
    next_id: u64,
    /// id -> every version, oldest first: (seq, location or None when deleted)
    docs: BTreeMap<u64, Vec<(u64, Option<Loc>)>>,
    live: usize,
    indexes: BTreeMap<String, Index>,
    vindexes: BTreeMap<String, Hnsw>,
    tindexes: BTreeMap<String, TextIndex>,
    hot: RefCell<Hot>,
}

impl Collection {
    fn current(&self, id: u64) -> Option<Loc> {
        self.docs.get(&id)?.last()?.1
    }

    fn live_locs(&self) -> Vec<(u64, Loc)> {
        self.docs.iter().filter_map(|(&id, h)| Some((id, h.last()?.1?))).collect()
    }
}

struct Builtin {
    model: Option<Arc<Model>>,
    status: String,
}

fn builtin() -> &'static Builtin {
    static B: OnceLock<Builtin> = OnceLock::new();
    B.get_or_init(|| match crate::model::find_model_file() {
        ModelSource::File(p) => match Model::load(&p) {
            Ok(m) => Builtin { status: format!("{} ({})", m.name, p.display()), model: Some(Arc::new(m)) },
            Err(e) => {
                eprintln!("strata: the model file {} cannot be used ({e}); text search falls back to the hashing embedder", p.display());
                Builtin { model: None, status: format!("hash: the model file {} cannot be used ({e})", p.display()) }
            }
        },
        ModelSource::Missing(why) => {
            eprintln!("strata: {why}; text search falls back to the hashing embedder");
            Builtin { model: None, status: format!("hash: {why}") }
        }
        ModelSource::Off => Builtin { model: None, status: "hash: STRATA_MODEL turns the model off".into() },
        ModelSource::NotFound => Builtin { model: None, status: "hash: no creative4ai-minilang.smod found (see README: Creative4AI MiniLang)".into() },
    })
}

/// The built-in model (Creative4AI MiniLang), loaded once per process if its file is present.
pub fn builtin_model() -> Option<Arc<Model>> {
    builtin().model.clone()
}

/// Which embedder is in use and where it came from (or why the model is not used).
pub fn embedder_status() -> String {
    builtin().status.clone()
}

fn field_text(doc: &Value, path: &str) -> String {
    let mut t = String::new();
    if let Some(v) = doc.get_path(path) {
        text::text_of(v, &mut t);
    }
    t
}

fn node(doc: u64, window: usize) -> u64 {
    (doc << 8) | window as u64
}

fn doc_of(node: u64) -> u64 {
    node >> 8
}

/// Full-text index on one field: BM25 plus embeddings (our model, or the hashing fallback) in an
/// HNSW graph. With the model, a long text gets one vector per window (graph node id =
/// doc id << 8 | window) and a document scores as its best window.
pub struct TextIndex {
    bm25: Bm25,
    emb: Hnsw,
    model: Option<Arc<Model>>,
    /// doc id -> how many window vectors it has in `emb`
    windows: HashMap<u64, u8>,
    /// Vectors computed ahead of `apply` by `commit` (keyed by record seq).
    pending: HashMap<u64, Vec<Vec<f32>>>,
    /// While the database opens: texts waiting to be embedded together.
    deferred: BTreeMap<u64, String>,
}

impl TextIndex {
    fn new(model: Option<Arc<Model>>) -> TextIndex {
        TextIndex { bm25: Bm25::default(), emb: Hnsw::new(16, 200), model, windows: HashMap::new(), pending: HashMap::new(), deferred: BTreeMap::new() }
    }

    /// Which embedder built this index ("hash" or the model's name).
    pub fn kind(&self) -> String {
        self.model.as_ref().map(|m| m.name.clone()).unwrap_or_else(|| "hash".into())
    }

    /// What a saved graph must have been built with: the model's weights, or the hashing embedder.
    fn tag(&self) -> String {
        match &self.model {
            Some(m) => format!("model-{:016x}", m.fingerprint),
            None => "hash-1".into(),
        }
    }

    /// Below this similarity a semantic hit is noise.
    fn floor(&self) -> f32 {
        match &self.model {
            Some(m) => m.min_similarity.unwrap_or(MODEL_FLOOR),
            None => HASH_FLOOR,
        }
    }

    fn query_vector(&self, q: &str) -> Vec<f32> {
        match &self.model {
            Some(m) => m.embed(q),
            None => text::embed(q),
        }
    }

    /// The vectors for each text: one per window with the model, one with the hashing embedder,
    /// none for empty text. Embeds everything together on all cores.
    fn vectors(&self, texts: &[String]) -> Vec<Vec<Vec<f32>>> {
        match &self.model {
            None => texts.iter().map(|t| if t.trim().is_empty() { Vec::new() } else { vec![text::embed(t)] }).collect(),
            Some(m) => {
                let wins: Vec<Vec<Vec<u32>>> = texts.iter().map(|t| if t.trim().is_empty() { Vec::new() } else { m.windows(t) }).collect();
                let counts: Vec<usize> = wins.iter().map(|w| w.len()).collect();
                let flat: Vec<Vec<u32>> = wins.into_iter().flatten().collect();
                let mut vecs = m.embed_ids_many(&flat).into_iter();
                counts.into_iter().map(|n| vecs.by_ref().take(n).collect()).collect()
            }
        }
    }

    fn set_vectors(&mut self, id: u64, vecs: Vec<Vec<f32>>) {
        self.remove_vectors(id);
        let n = vecs.len().min(255);
        for (w, v) in vecs.iter().take(n).enumerate() {
            self.emb.insert(node(id, w), v);
        }
        if n > 0 {
            self.windows.insert(id, n as u8);
        }
    }

    fn remove_vectors(&mut self, id: u64) {
        if let Some(n) = self.windows.remove(&id) {
            for w in 0..n as usize {
                self.emb.remove(node(id, w));
            }
        }
    }

    /// After loading a saved graph: which documents have how many windows.
    fn rebuild_windows(&mut self) {
        self.windows.clear();
        for n in self.emb.ids() {
            let e = self.windows.entry(doc_of(n)).or_insert(0);
            *e = (*e).max((n & 0xff) as u8 + 1);
        }
    }

    /// A new or changed document. `vectors`: also update the embeddings; `defer`: embed later,
    /// together with others (while the database opens).
    fn put(&mut self, id: u64, seq: u64, doc: &Value, path: &str, vectors: bool, defer: bool) {
        let pre = self.pending.remove(&seq);
        let t = field_text(doc, path);
        if t.trim().is_empty() {
            self.delete(id, vectors);
            return;
        }
        self.bm25.add(id, &t);
        if !vectors {
            return;
        }
        self.deferred.remove(&id);
        match pre {
            Some(v) => self.set_vectors(id, v),
            None if defer => {
                self.remove_vectors(id);
                self.deferred.insert(id, t);
            }
            None => {
                let v = self.vectors(std::slice::from_ref(&t)).pop().unwrap_or_default();
                self.set_vectors(id, v);
            }
        }
    }

    fn delete(&mut self, id: u64, vectors: bool) {
        self.bm25.remove(id);
        if vectors {
            self.remove_vectors(id);
            self.deferred.remove(&id);
        }
    }

    fn flush_deferred(&mut self) {
        if self.deferred.is_empty() {
            return;
        }
        let (ids, texts): (Vec<u64>, Vec<String>) = std::mem::take(&mut self.deferred).into_iter().unzip();
        for (id, v) in ids.into_iter().zip(self.vectors(&texts)) {
            self.set_vectors(id, v);
        }
    }

    /// The best `want` documents for a query vector: (doc id, its best window's similarity).
    fn rank_docs(&self, q: &[f32], want: usize) -> Vec<(u64, f32)> {
        let total = self.emb.len();
        if total == 0 || want == 0 {
            return Vec::new();
        }
        let mut ask = (want * 2).max(16).min(total);
        loop {
            let nodes = rank(&self.emb, q, ask);
            let mut seen = HashSet::new();
            let mut out = Vec::with_capacity(want);
            for &(n, s) in &nodes {
                if seen.insert(doc_of(n)) {
                    out.push((doc_of(n), s));
                    if out.len() == want {
                        return out;
                    }
                }
            }
            if ask >= total || nodes.len() < ask {
                return out;
            }
            ask = (ask * 4).min(total);
        }
    }
}

#[derive(Default)]
struct Hot {
    cap: usize,
    young: HashMap<u64, Value>,
    old: HashMap<u64, Value>,
}

impl Hot {
    fn get(&mut self, id: u64) -> Option<Value> {
        if let Some(v) = self.young.get(&id) {
            return Some(v.clone());
        }
        let v = self.old.remove(&id)?;
        self.put(id, v.clone());
        Some(v)
    }
    fn put(&mut self, id: u64, v: Value) {
        if self.cap == 0 {
            return;
        }
        if self.young.len() >= self.cap.div_ceil(2) {
            self.old = std::mem::take(&mut self.young);
        }
        self.young.insert(id, v);
    }
    fn forget(&mut self, id: u64) {
        self.young.remove(&id);
        self.old.remove(&id);
    }
}

/// One write inside a transaction (`Db::write_batch`).
#[derive(Clone, Debug)]
pub enum Write {
    Insert { coll: String, doc: Value },
    Update { coll: String, id: u64, doc: Value },
    Delete { coll: String, id: u64 },
}

/// How `Db::search` ranks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SearchMode {
    /// BM25 keywords only.
    Keyword,
    /// Vectors only (built-in embedding, or your vector field if given).
    Semantic,
    /// Both, fused by reciprocal rank (default).
    Hybrid,
}

fn rank(h: &Hnsw, q: &[f32], want: usize) -> Vec<(u64, f32)> {
    if h.len() <= BRUTE_MAX {
        h.brute(q, want, &|_| true)
    } else {
        h.search(q, want, (want * 40).max(400), &|_| true)
    }
}

/// Everything `Db::search_query` takes.
pub struct SearchQuery<'a> {
    pub coll: &'a str,
    /// The text-indexed field.
    pub path: &'a str,
    pub query: &'a str,
    pub k: usize,
    pub mode: SearchMode,
    /// (your vector field, your query vector): fused instead of the built-in embeddings.
    pub vector: Option<(&'a str, &'a [f32])>,
    pub filters: &'a [Filter],
    /// Drop semantic hits less similar than this (default: the embedder's measured floor).
    pub min_score: Option<f32>,
    /// The built-in embedding of `query`, if already computed (`Db::embed_query`).
    pub query_vector: Option<Vec<f32>>,
}

pub struct Stats {
    pub collections: usize,
    pub documents: usize,
    pub versions: usize,
    pub seq: u64,
    pub log_bytes: u64,
    pub snap_bytes: u64,
    pub recovered_torn_tail: bool,
    /// Why writes are refused until the database is reopened (after a failed write).
    pub read_only_reason: Option<String>,
}

pub struct Db {
    dir: PathBuf,
    wal: Option<Wal>, // None only while recovering or compacting
    snap_r: Option<File>,
    log_r: Option<File>,
    seq: u64,
    colls: BTreeMap<String, Collection>,
    durability: Durability,
    recovered_torn_tail: bool,
    hot_docs: usize,
    /// Seq of the current snapshot (0 if none).
    snap_seq: u64,
    /// True while `open` replays the snapshot and the log.
    replaying: bool,
    /// Set when a change was logged but could not be applied: writes are refused until reopen.
    poisoned: Option<String>,
    /// Graphs taken from saved files during replay: (collection, path, text index?), checked
    /// against the log once replay ends.
    loaded_graphs: Vec<(String, String, bool)>,
    /// Holds the folder's lock while this Db is open.
    _lock: File,
}

/// Only one Db may use a folder at a time (two would interleave their writes in the log): an
/// exclusive lock on `strata.lock`, let go when the Db is dropped or the process ends.
fn lock_dir(dir: &Path) -> io::Result<File> {
    let path = dir.join("strata.lock");
    let busy = || {
        io::Error::new(
            io::ErrorKind::WouldBlock,
            format!("{} is already open (in another program, or twice in this one): use one Strata per folder, or `strata serve` to share it", dir.display()),
        )
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        match std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).share_mode(0).open(&path) {
            Ok(f) => Ok(f),
            Err(e) if e.raw_os_error() == Some(32) => Err(busy()), // ERROR_SHARING_VIOLATION
            Err(e) => Err(e),
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn flock(fd: i32, op: i32) -> i32;
        }
        let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path)?;
        if unsafe { flock(f.as_raw_fd(), 2 | 4) } != 0 {
            return Err(busy()); // LOCK_EX | LOCK_NB: someone else holds it
        }
        Ok(f)
    }
    #[cfg(not(any(windows, unix)))]
    {
        std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path)
    }
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

fn corrupt(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn check_name(coll: &str) -> io::Result<()> {
    if coll.is_empty() || coll.len() > 128 || !coll.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(bad("collection names use a-z, 0-9, _ and - (1-128 characters)"));
    }
    Ok(())
}

fn parse_body(bytes: &[u8]) -> io::Result<Value> {
    let text = std::str::from_utf8(bytes).map_err(|_| corrupt("document is not UTF-8"))?;
    Value::parse(text).map_err(|e| corrupt(e.to_string()))
}

/// A document's stored form, checked: a JSON object within the size limit.
fn doc_body(doc: &Value) -> io::Result<Vec<u8>> {
    if !matches!(doc, Value::Obj(_)) {
        return Err(bad("a document must be a JSON object"));
    }
    let b = doc.to_json().into_bytes();
    if b.len() > MAX_DOC_BYTES {
        return Err(bad(format!("a document can be at most {} MB of JSON (this one is {:.1} MB)", MAX_DOC_BYTES >> 20, b.len() as f64 / 1048576.0)));
    }
    Ok(b)
}

fn open_existing(path: &Path) -> io::Result<Option<File>> {
    match File::open(path) {
        Ok(f) => Ok(Some(f)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

impl Db {
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Db> {
        Db::open_with(dir, Durability::Always)
    }

    pub fn open_with(dir: impl AsRef<Path>, durability: Durability) -> io::Result<Db> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let lock = lock_dir(&dir)?;
        let (snap_path, log_path) = (dir.join("strata.snap"), dir.join("strata.log"));
        let mut db = Db {
            dir: dir.clone(),
            wal: None,
            snap_r: open_existing(&snap_path)?,
            log_r: open_existing(&log_path)?,
            seq: 0,
            colls: BTreeMap::new(),
            durability,
            recovered_torn_tail: false,
            hot_docs: DEFAULT_HOT_DOCS,
            snap_seq: 0,
            replaying: true,
            poisoned: None,
            loaded_graphs: Vec::new(),
            _lock: lock,
        };

        // 1. Snapshot (written atomically, so it must be whole).
        let mut snap = wal::Reader::open(&snap_path)?;
        while let Some(r) = snap.next_record()? {
            if r.op == OP_META {
                db.snap_seq = db.snap_seq.max(r.seq);
                db.coll_entry(&r.coll).next_id = r.id;
            } else {
                db.apply(r, SNAP)?;
            }
        }
        if snap.torn {
            return Err(corrupt("snapshot is corrupt"));
        }
        db.seq = db.seq.max(db.snap_seq);

        // 2. Log: replay what came after the snapshot, cut off a torn tail. A transaction counts
        // only when its END record made it to disk; a dangling one (crash mid-write) is cut off
        // together with everything after it.
        let mut log = wal::Reader::open(&log_path)?;
        let mut txn: Option<(u64, Vec<Record>)> = None; // (start offset, records)
        let mut valid_len = 0u64;
        loop {
            let start = log.pos();
            let Some(r) = log.next_record()? else { break };
            match r.op {
                OP_TXN_BEGIN => {
                    if txn.is_some() {
                        return Err(corrupt("nested transaction in log"));
                    }
                    txn = Some((start, Vec::new()));
                }
                OP_TXN_END => {
                    let Some((_, recs)) = txn.take() else { return Err(corrupt("transaction end without begin")) };
                    for r in recs {
                        db.replay(r)?;
                    }
                    valid_len = log.pos();
                }
                _ => match txn.as_mut() {
                    Some((_, recs)) => recs.push(r),
                    None => {
                        db.replay(r)?;
                        valid_len = log.pos();
                    }
                },
            }
        }
        db.recovered_torn_tail = log.torn || txn.is_some();
        if let Some((start, _)) = txn {
            valid_len = start;
        }
        drop(log);
        db.wal = Some(Wal::open(&log_path, valid_len)?);
        db.log_r = Some(File::open(&log_path)?);
        db.finish_replay()?;
        Ok(db)
    }

    fn replay(&mut self, r: Record) -> io::Result<()> {
        if r.seq > self.snap_seq {
            self.apply(r, LOG)?;
        }
        Ok(())
    }

    /// End of `open`: embed what replay deferred, and drop saved graphs that claim changes the
    /// log does not have (they are rebuilt from the documents).
    fn finish_replay(&mut self) -> io::Result<()> {
        for c in self.colls.values_mut() {
            for t in c.tindexes.values_mut() {
                t.flush_deferred();
            }
        }
        let seq = self.seq;
        for (coll, path, is_text) in std::mem::take(&mut self.loaded_graphs) {
            let c = &self.colls[&coll];
            let upto = if is_text { c.tindexes[&path].emb.upto_seq } else { c.vindexes[&path].upto_seq };
            if upto <= seq {
                continue;
            }
            if is_text {
                let mut t = TextIndex::new(builtin_model());
                self.fill_text_index(&coll, &path, &mut t, true)?;
                self.colls.get_mut(&coll).unwrap().tindexes.insert(path, t);
            } else {
                let h = self.build_vindex(&coll, &path)?;
                self.colls.get_mut(&coll).unwrap().vindexes.insert(path, h);
            }
        }
        self.replaying = false;
        Ok(())
    }

    fn coll_entry(&mut self, name: &str) -> &mut Collection {
        let cap = self.hot_docs;
        self.colls.entry(name.to_string()).or_insert_with(|| Collection { hot: RefCell::new(Hot { cap, ..Default::default() }), ..Default::default() })
    }

    fn read(&self, loc: Loc) -> io::Result<Value> {
        parse_body(&self.read_raw(loc)?)
    }

    fn read_raw(&self, loc: Loc) -> io::Result<Vec<u8>> {
        let f = match loc.file {
            SNAP => self.snap_r.as_ref(),
            _ => self.log_r.as_ref(),
        }
        .ok_or_else(|| corrupt("data file missing"))?;
        wal::read_at(f, loc.pos, loc.len as usize)
    }

    fn unindex(&mut self, coll: &str, id: u64) -> io::Result<()> {
        let c = &self.colls[coll];
        if c.indexes.is_empty() {
            return Ok(());
        }
        let Some(loc) = c.current(id) else { return Ok(()) };
        let old = self.read(loc)?;
        let c = self.colls.get_mut(coll).unwrap();
        for (path, idx) in c.indexes.iter_mut() {
            if let Some(k) = index_key(&old, path) {
                if let Some(set) = idx.get_mut(&k) {
                    set.remove(&id);
                    if set.is_empty() {
                        idx.remove(&k);
                    }
                }
            }
        }
        Ok(())
    }

    /// A graph saved by an earlier session, if it belongs to this index and is not older than
    /// the record that created the index (or the snapshot it is loaded with).
    fn saved_graph(&self, coll: &str, path: &str, tag: Option<&str>, file: u8, rec_seq: u64) -> Option<Hnsw> {
        let (fname, label) = self.graph_file(coll, path, tag);
        let h = Hnsw::from_bytes(&std::fs::read(fname).ok()?)?;
        let lower = if file == SNAP { self.snap_seq } else { rec_seq };
        (h.label == label && h.upto_seq >= lower).then_some(h)
    }

    /// File and label of a saved graph. The label (checked on load) names the index exactly; the
    /// file name adds a readable part and a hash of the label, so names that differ only in case
    /// never share a file.
    fn graph_file(&self, coll: &str, path: &str, tag: Option<&str>) -> (PathBuf, String) {
        let label = match tag {
            Some(t) => format!("text\0{coll}\0{path}\0{t}"),
            None => format!("vector\0{coll}\0{path}"),
        };
        let safe = |s: &str| -> String { s.chars().take(40).map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect() };
        let kind = if tag.is_some() { "tindex" } else { "vindex" };
        (self.dir.join(format!("{kind}-{}-{}-{:08x}.hnsw", safe(coll), safe(path), crc32(label.as_bytes()))), label)
    }

    fn build_vindex(&self, coll: &str, path: &str) -> io::Result<Hnsw> {
        let mut h = Hnsw::new(16, 200);
        for (id, loc) in self.colls[coll].live_locs() {
            if let Some(v) = self.read(loc)?.get_path(path).and_then(|v| v.as_vector()) {
                h.insert(id, &v);
            }
        }
        Ok(h)
    }

    /// Index every live document of `coll` into `t`, a batch at a time (embedding a batch together
    /// on all cores when `vectors`).
    fn fill_text_index(&self, coll: &str, path: &str, t: &mut TextIndex, vectors: bool) -> io::Result<()> {
        let live = self.colls[coll].live_locs();
        for chunk in live.chunks(EMBED_BATCH) {
            let (mut ids, mut texts) = (Vec::with_capacity(chunk.len()), Vec::with_capacity(chunk.len()));
            for &(id, loc) in chunk {
                let txt = field_text(&self.read(loc)?, path);
                if txt.trim().is_empty() {
                    continue;
                }
                t.bm25.add(id, &txt);
                ids.push(id);
                texts.push(txt);
            }
            if vectors {
                for (id, v) in ids.into_iter().zip(t.vectors(&texts)) {
                    t.set_vectors(id, v);
                }
            }
        }
        Ok(())
    }

    /// Apply a logged record. `r.body_pos` must point at the body inside `file`.
    fn apply(&mut self, r: Record, file: u8) -> io::Result<()> {
        self.seq = self.seq.max(r.seq);
        let name = r.coll.clone();
        self.coll_entry(&name);
        let defer = self.replaying;
        match r.op {
            OP_PUT => {
                let doc = parse_body(&r.body)?;
                let was_live = self.colls[&name].current(r.id).is_some();
                self.unindex(&name, r.id)?;
                let c = self.colls.get_mut(&name).unwrap();
                for (path, idx) in c.indexes.iter_mut() {
                    if let Some(k) = index_key(&doc, path) {
                        idx.entry(k).or_default().insert(r.id);
                    }
                }
                c.hot.get_mut().forget(r.id);
                for (path, t) in c.tindexes.iter_mut() {
                    let v = r.seq > t.emb.upto_seq;
                    t.put(r.id, r.seq, &doc, path, v, defer);
                    if t.deferred.len() >= EMBED_BATCH {
                        t.flush_deferred();
                    }
                }
                for (path, h) in c.vindexes.iter_mut() {
                    if r.seq <= h.upto_seq {
                        continue;
                    }
                    match doc.get_path(path).and_then(|v| v.as_vector()) {
                        Some(v) => h.insert(r.id, &v),
                        None => h.remove(r.id),
                    }
                }
                let loc = Loc { file, pos: r.body_pos, len: r.body.len() as u32 };
                c.docs.entry(r.id).or_default().push((r.seq, Some(loc)));
                if !was_live {
                    c.live += 1;
                }
                c.next_id = c.next_id.max(r.id + 1);
            }
            OP_DELETE => {
                if self.colls[&name].current(r.id).is_some() {
                    self.unindex(&name, r.id)?;
                    let c = self.colls.get_mut(&name).unwrap();
                    c.hot.get_mut().forget(r.id);
                    for t in c.tindexes.values_mut() {
                        let v = r.seq > t.emb.upto_seq;
                        t.delete(r.id, v);
                    }
                    for h in c.vindexes.values_mut() {
                        if r.seq > h.upto_seq {
                            h.remove(r.id);
                        }
                    }
                    c.live -= 1;
                    c.docs.entry(r.id).or_default().push((r.seq, None));
                }
            }
            OP_INDEX => {
                let path = String::from_utf8(r.body).map_err(|_| corrupt("bad index path"))?;
                if self.colls[&name].indexes.contains_key(&path) {
                    return Ok(()); // already there (a repeated request in an older log)
                }
                let mut idx = Index::new();
                for (id, loc) in self.colls[&name].live_locs() {
                    if let Some(k) = index_key(&self.read(loc)?, &path) {
                        idx.entry(k).or_default().insert(id);
                    }
                }
                self.colls.get_mut(&name).unwrap().indexes.insert(path, idx);
            }
            OP_VINDEX => {
                let path = String::from_utf8(r.body).map_err(|_| corrupt("bad index path"))?;
                if self.colls[&name].vindexes.contains_key(&path) {
                    return Ok(());
                }
                if self.replaying {
                    if let Some(h) = self.saved_graph(&name, &path, None, file, r.seq) {
                        self.loaded_graphs.push((name.clone(), path.clone(), false));
                        self.colls.get_mut(&name).unwrap().vindexes.insert(path, h);
                        return Ok(());
                    }
                }
                let h = self.build_vindex(&name, &path)?;
                self.colls.get_mut(&name).unwrap().vindexes.insert(path, h);
            }
            OP_TINDEX => {
                let path = String::from_utf8(r.body).map_err(|_| corrupt("bad index path"))?;
                if self.colls[&name].tindexes.contains_key(&path) {
                    return Ok(());
                }
                let mut t = TextIndex::new(builtin_model());
                let saved = if self.replaying { self.saved_graph(&name, &path, Some(&t.tag()), file, r.seq) } else { None };
                let have_graph = saved.is_some();
                if let Some(h) = saved {
                    t.emb = h;
                    t.rebuild_windows();
                    self.loaded_graphs.push((name.clone(), path.clone(), true));
                }
                self.fill_text_index(&name, &path, &mut t, !have_graph)?;
                self.colls.get_mut(&name).unwrap().tindexes.insert(path, t);
            }
            OP_TXN_BEGIN | OP_TXN_END => {}
            _ => return Err(corrupt("unknown record op")),
        }
        Ok(())
    }

    /// Why writes are refused, if they are.
    fn check_writable(&self) -> io::Result<()> {
        if let Some(p) = &self.poisoned {
            return Err(io::Error::other(p.clone()));
        }
        match self.wal.as_ref() {
            None => Err(io::Error::other("the log is not open")),
            Some(w) => match w.broken() {
                Some(b) => Err(io::Error::other(b.to_string())),
                None => Ok(()),
            },
        }
    }

    /// Write-ahead: log (and sync per durability) first, then apply. Sequence numbers are given
    /// out here, and only kept when the write reached the log.
    fn commit(&mut self, mut records: Vec<Record>) -> io::Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        self.check_writable()?;
        for r in &records {
            if r.payload_len() > wal::MAX_RECORD as usize {
                return Err(bad("record too large"));
            }
        }
        let base = self.seq;
        for (i, r) in records.iter_mut().enumerate() {
            r.seq = base + 1 + i as u64;
        }
        self.precompute_embeddings(&records);
        if let Err(e) = self.write_records(&mut records) {
            self.clear_pending();
            return Err(e);
        }
        for r in records {
            if let Err(e) = self.apply(r, LOG) {
                self.clear_pending();
                self.poisoned = Some(format!("a logged change could not be applied in memory ({e}); reopen the database"));
                return Err(e);
            }
        }
        self.clear_pending();
        Ok(())
    }

    fn write_records(&mut self, records: &mut [Record]) -> io::Result<()> {
        let durable = self.durability == Durability::Always;
        let wal = self.wal.as_mut().expect("log open");
        let start = wal.len();
        let (first, last) = (records[0].seq, records[records.len() - 1].seq);
        let mut buf = Vec::new();
        let txn = records.len() > 1;
        if txn {
            Record { body_pos: 0, op: OP_TXN_BEGIN, seq: first, coll: String::new(), id: records.len() as u64, body: Vec::new() }.encode(&mut buf);
        }
        for r in records.iter_mut() {
            r.body_pos = start + buf.len() as u64 + r.body_offset();
            r.encode(&mut buf);
        }
        if txn {
            Record { body_pos: 0, op: OP_TXN_END, seq: last, coll: String::new(), id: 0, body: Vec::new() }.encode(&mut buf);
        }
        wal.append(&buf)?;
        if durable {
            wal.sync()?;
        }
        Ok(())
    }

    fn clear_pending(&mut self) {
        for c in self.colls.values_mut() {
            for t in c.tindexes.values_mut() {
                t.pending.clear();
            }
        }
    }

    /// Embed the text of incoming documents for every text index, together on all cores, before
    /// `apply` (a single document is embedded inline).
    fn precompute_embeddings(&mut self, records: &[Record]) {
        for (name, c) in self.colls.iter_mut() {
            if c.tindexes.is_empty() {
                continue;
            }
            let puts: Vec<(u64, Value)> = records.iter().filter(|r| r.op == OP_PUT && &r.coll == name).filter_map(|r| Some((r.seq, parse_body(&r.body).ok()?))).collect();
            if puts.len() < 2 {
                continue;
            }
            for (path, t) in c.tindexes.iter_mut() {
                let (seqs, texts): (Vec<u64>, Vec<String>) = puts.iter().map(|(s, d)| (*s, field_text(d, path))).filter(|(_, t)| !t.trim().is_empty()).unzip();
                for (s, v) in seqs.into_iter().zip(t.vectors(&texts)) {
                    t.pending.insert(s, v);
                }
            }
        }
    }

    /// Embed text with the model a text index uses (our model when present): the vector of the
    /// text's first window. For callers that want vectors directly.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        match builtin_model() {
            Some(m) => m.embed(text),
            None => text::embed(text),
        }
    }

    /// Name of the embedder in use: the built-in model's name, or "hash".
    pub fn embedder_name(&self) -> String {
        builtin_model().map(|m| m.name.clone()).unwrap_or_else(|| "hash".into())
    }

    fn record(&self, op: u8, coll: &str, id: u64, body: Vec<u8>) -> Record {
        Record { body_pos: 0, op, seq: 0, coll: coll.to_string(), id, body }
    }

    /// Insert one document; returns its id.
    pub fn insert(&mut self, coll: &str, doc: Value) -> io::Result<u64> {
        Ok(self.insert_many(coll, vec![doc])?[0])
    }

    /// Insert many documents atomically with one disk sync; returns their ids.
    pub fn insert_many(&mut self, coll: &str, docs: Vec<Value>) -> io::Result<Vec<u64>> {
        check_name(coll)?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let bodies = docs.iter().map(doc_body).collect::<io::Result<Vec<_>>>()?;
        let next = self.colls.get(coll).map(|c| c.next_id).unwrap_or(0);
        let ids: Vec<u64> = (next..next + bodies.len() as u64).collect();
        let recs = ids.iter().zip(bodies).map(|(&id, b)| self.record(OP_PUT, coll, id, b)).collect();
        self.commit(recs)?;
        Ok(ids)
    }

    /// Replace a document (a new version; the old one stays readable with `as_of`).
    pub fn update(&mut self, coll: &str, id: u64, doc: Value) -> io::Result<()> {
        check_name(coll)?;
        if !self.exists(coll, id) {
            return Err(bad(format!("no document {id} in {coll}")));
        }
        let r = self.record(OP_PUT, coll, id, doc_body(&doc)?);
        self.commit(vec![r])
    }

    pub fn delete(&mut self, coll: &str, id: u64) -> io::Result<bool> {
        if !self.exists(coll, id) {
            return Ok(false);
        }
        let r = self.record(OP_DELETE, coll, id, Vec::new());
        self.commit(vec![r])?;
        Ok(true)
    }

    /// True when the document exists (and is not deleted).
    pub fn exists(&self, coll: &str, id: u64) -> bool {
        self.colls.get(coll).and_then(|c| c.current(id)).is_some()
    }

    fn create(&mut self, op: u8, coll: &str, path: &str) -> io::Result<()> {
        check_name(coll)?;
        if path.is_empty() {
            return Err(bad("index path is empty"));
        }
        if let Some(c) = self.colls.get(coll) {
            let exists = match op {
                OP_INDEX => c.indexes.contains_key(path),
                OP_VINDEX => c.vindexes.contains_key(path),
                _ => c.tindexes.contains_key(path),
            };
            if exists {
                return Ok(()); // asking again changes nothing
            }
        }
        let r = self.record(op, coll, 0, path.as_bytes().to_vec());
        self.commit(vec![r])
    }

    /// Secondary index on a JSON path (no-op when it exists).
    pub fn create_index(&mut self, coll: &str, path: &str) -> io::Result<()> {
        self.create(OP_INDEX, coll, path)
    }

    /// Build an HNSW vector index on `path`; `nearest` on that path then uses it. No-op when it exists.
    pub fn create_vector_index(&mut self, coll: &str, path: &str) -> io::Result<()> {
        self.create(OP_VINDEX, coll, path)
    }

    /// Full-text index on a field (strings anywhere inside it): BM25 keywords plus built-in
    /// embeddings, so `search` works with no model and no vectors supplied. No-op when it exists.
    pub fn create_text_index(&mut self, coll: &str, path: &str) -> io::Result<()> {
        self.create(OP_TINDEX, coll, path)
    }

    /// True when any vector graph changed since it was last saved.
    pub fn graphs_dirty(&self) -> bool {
        self.colls.values().any(|c| c.vindexes.values().any(|h| h.dirty) || c.tindexes.values().any(|t| t.emb.dirty))
    }

    /// Save every changed vector-index graph so the next open loads it instead of rebuilding.
    /// Called when the database is dropped, by `strata serve` from time to time, and (for every
    /// graph) by `compact`.
    pub fn save_vector_indexes(&mut self) -> io::Result<()> {
        self.save_graphs(false)
    }

    fn save_graphs(&mut self, all: bool) -> io::Result<()> {
        if self.poisoned.is_some() || self.check_writable().is_err() {
            return Ok(()); // never save graphs of a state that may not match the log
        }
        if self.colls.values().all(|c| c.vindexes.is_empty() && c.tindexes.is_empty()) {
            return Ok(());
        }
        self.sync()?; // a graph must never be ahead of the log on disk
        let seq = self.seq;
        let mut keep: HashSet<PathBuf> = HashSet::new();
        let names: Vec<String> = self.colls.keys().cloned().collect();
        for name in names {
            let vpaths: Vec<String> = self.colls[&name].vindexes.keys().cloned().collect();
            for p in vpaths {
                let (file, label) = self.graph_file(&name, &p, None);
                keep.insert(file.clone());
                let h = self.colls.get_mut(&name).unwrap().vindexes.get_mut(&p).unwrap();
                if h.deleted() > 1000 && h.deleted() > h.len() {
                    *h = h.rebuilt();
                }
                if all || h.dirty || !file.exists() {
                    h.upto_seq = seq;
                    h.label = label;
                    wal::write_atomic(&file, &h.to_bytes())?;
                    h.dirty = false;
                }
            }
            let tpaths: Vec<(String, String)> = self.colls[&name].tindexes.iter().map(|(p, t)| (p.clone(), t.tag())).collect();
            for (p, tag) in tpaths {
                let (file, label) = self.graph_file(&name, &p, Some(&tag));
                keep.insert(file.clone());
                let t = self.colls.get_mut(&name).unwrap().tindexes.get_mut(&p).unwrap();
                if t.emb.deleted() > 1000 && t.emb.deleted() > t.emb.len() {
                    t.emb = t.emb.rebuilt();
                }
                if all || t.emb.dirty || !file.exists() {
                    t.emb.upto_seq = seq;
                    t.emb.label = label;
                    wal::write_atomic(&file, &t.emb.to_bytes())?;
                    t.emb.dirty = false;
                }
            }
        }
        // Graph files no index uses any more (older formats, other models, renamed fields).
        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for e in rd.flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                let ours = (n.starts_with("vindex-") || n.starts_with("tindex-")) && (n.ends_with(".hnsw") || n.ends_with(".hnsw.tmp"));
                if ours && !keep.contains(&e.path()) {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        Ok(())
    }

    pub fn sync(&mut self) -> io::Result<()> {
        self.wal.as_mut().ok_or_else(|| io::Error::other("the log is not open"))?.sync()
    }

    pub fn get(&self, coll: &str, id: u64) -> io::Result<Option<Value>> {
        let Some(c) = self.colls.get(coll) else { return Ok(None) };
        match c.current(id) {
            Some(loc) => Ok(Some(self.read_current(c, id, loc)?)),
            None => Ok(None),
        }
    }

    /// The current version, from the hot cache when possible.
    fn read_current(&self, c: &Collection, id: u64, loc: Loc) -> io::Result<Value> {
        if let Some(v) = c.hot.borrow_mut().get(id) {
            return Ok(v);
        }
        let v = self.read(loc)?;
        c.hot.borrow_mut().put(id, v.clone());
        Ok(v)
    }

    /// How many parsed documents each collection keeps in RAM (0 turns the cache off).
    pub fn set_hot_docs(&mut self, n: usize) {
        self.hot_docs = n;
        for c in self.colls.values_mut() {
            *c.hot.get_mut() = Hot { cap: n, ..Default::default() };
        }
    }

    /// Apply several writes atomically: after a crash either all of them are there or none.
    /// Returns the new id for each insert (None for updates and deletes).
    pub fn write_batch(&mut self, writes: Vec<Write>) -> io::Result<Vec<Option<u64>>> {
        let mut next: HashMap<String, u64> = HashMap::new();
        let mut live: HashMap<(String, u64), bool> = HashMap::new(); // changes made earlier in the batch
        let mut recs = Vec::with_capacity(writes.len());
        let mut out = Vec::with_capacity(writes.len());
        for w in writes {
            match w {
                Write::Insert { coll, doc } => {
                    check_name(&coll)?;
                    let body = doc_body(&doc)?;
                    let n = next.entry(coll.clone()).or_insert_with(|| self.colls.get(&coll).map(|c| c.next_id).unwrap_or(0));
                    let id = *n;
                    *n += 1;
                    live.insert((coll.clone(), id), true);
                    recs.push((OP_PUT, coll, id, body));
                    out.push(Some(id));
                }
                Write::Update { coll, id, doc } => {
                    check_name(&coll)?;
                    let body = doc_body(&doc)?;
                    let exists = live.get(&(coll.clone(), id)).copied().unwrap_or_else(|| self.exists(&coll, id));
                    if !exists {
                        return Err(bad(format!("no document {id} in {coll}")));
                    }
                    recs.push((OP_PUT, coll, id, body));
                    out.push(None);
                }
                Write::Delete { coll, id } => {
                    let exists = live.get(&(coll.clone(), id)).copied().unwrap_or_else(|| self.exists(&coll, id));
                    if !exists {
                        return Err(bad(format!("no document {id} in {coll}")));
                    }
                    live.insert((coll.clone(), id), false);
                    recs.push((OP_DELETE, coll, id, Vec::new()));
                    out.push(None);
                }
            }
        }
        let records = recs.into_iter().map(|(op, coll, id, body)| self.record(op, &coll, id, body)).collect();
        self.commit(records)?;
        Ok(out)
    }

    /// Search a text-indexed field. `vector` = (vector field, query vector) adds results from
    /// your own embeddings (that field needs a vector index) to the fusion.
    /// Returns (id, score, doc), best first; only documents passing `filters`.
    pub fn search(&self, coll: &str, path: &str, query: &str, k: usize, mode: SearchMode, vector: Option<(&str, &[f32])>, filters: &[Filter]) -> io::Result<Vec<(u64, f32, Value)>> {
        self.search_with(coll, path, query, k, mode, vector, filters, None)
    }

    /// `search` with your own similarity floor for semantic hits (default: the embedder's).
    #[allow(clippy::too_many_arguments)]
    pub fn search_with(&self, coll: &str, path: &str, query: &str, k: usize, mode: SearchMode, vector: Option<(&str, &[f32])>, filters: &[Filter], min_score: Option<f32>) -> io::Result<Vec<(u64, f32, Value)>> {
        self.search_query(&SearchQuery { coll, path, query, k, mode, vector, filters, min_score, query_vector: None })
    }

    /// The query vector the built-in embedder gives `text`: compute it before taking a lock, then
    /// pass it as `SearchQuery::query_vector`.
    pub fn embed_query(text: &str) -> Vec<f32> {
        match builtin_model() {
            Some(m) => m.embed(text),
            None => text::embed(text),
        }
    }

    /// Search with every option. With filters, the candidate pool widens until `k` documents
    /// pass or every candidate has been looked at, so a rare match is never missed.
    pub fn search_query(&self, q: &SearchQuery) -> io::Result<Vec<(u64, f32, Value)>> {
        let Some(c) = self.colls.get(q.coll) else { return Ok(Vec::new()) };
        let Some(t) = c.tindexes.get(q.path) else { return Err(bad(format!("no text index on {}.{}: create one first", q.coll, q.path))) };
        if q.k == 0 {
            return Ok(Vec::new());
        }
        let own = q.vector.and_then(|(vp, v)| Some((c.vindexes.get(vp).filter(|h| h.dim() == v.len())?, v)));
        let built_in = match (q.mode, own) {
            (SearchMode::Keyword, _) | (_, Some(_)) => None,
            _ if q.query.trim().is_empty() => None,
            _ => Some(match &q.query_vector {
                Some(v) if v.len() == t.emb.dim() || t.emb.is_empty() => v.clone(),
                _ => t.query_vector(q.query),
            }),
        };
        let mut pool = if q.filters.is_empty() { (q.k * 4).max(50) } else { (q.k * 40).max(500) };
        loop {
            // Each ranked list, and whether it was cut off at `pool` (more candidates exist).
            let mut lists: Vec<Vec<(u64, f32)>> = Vec::new();
            let mut cut = false;
            if q.mode != SearchMode::Semantic {
                let l = t.bm25.search(q.query, pool);
                cut |= l.len() == pool;
                lists.push(l);
            }
            if q.mode != SearchMode::Keyword {
                let (l, floor) = match (own, &built_in) {
                    (Some((h, v)), _) => (rank(h, v, pool), q.min_score.unwrap_or(f32::MIN)),
                    (None, Some(v)) => (t.rank_docs(v, pool), q.min_score.unwrap_or(t.floor())),
                    (None, None) => (Vec::new(), 0.0),
                };
                // Sorted best first: once a score is below the floor, so is everything after it.
                cut |= l.len() == pool && l.last().is_some_and(|x| x.1 >= floor);
                lists.push(l.into_iter().filter(|x| x.1 >= floor).collect());
            }
            let ranked = if lists.len() == 1 { lists.pop().unwrap() } else { text::rrf(&lists.iter().map(|l| l.iter().map(|x| x.0).collect()).collect::<Vec<_>>(), usize::MAX) };
            let mut out = Vec::with_capacity(q.k);
            for (id, score) in ranked {
                let Some(loc) = c.current(id) else { continue };
                let d = self.read_current(c, id, loc)?;
                if q.filters.iter().all(|f| f.matches(&d)) {
                    out.push((id, score, d));
                    if out.len() == q.k {
                        break;
                    }
                }
            }
            if out.len() == q.k || !cut || pool >= c.live {
                return Ok(out);
            }
            pool = pool.saturating_mul(8);
        }
    }

    /// The document as it was at `seq` (time travel). Works back to the last compaction.
    pub fn as_of(&self, coll: &str, id: u64, seq: u64) -> io::Result<Option<Value>> {
        let Some(h) = self.colls.get(coll).and_then(|c| c.docs.get(&id)) else { return Ok(None) };
        match h.iter().rev().find(|(s, _)| *s <= seq).and_then(|(_, l)| *l) {
            Some(loc) => Ok(Some(self.read(loc)?)),
            None => Ok(None),
        }
    }

    /// Every kept version of a document: (seq, document or None when deleted).
    pub fn history(&self, coll: &str, id: u64) -> io::Result<Vec<(u64, Option<Value>)>> {
        let Some(h) = self.colls.get(coll).and_then(|c| c.docs.get(&id)) else { return Ok(Vec::new()) };
        h.iter().map(|(s, l)| Ok((*s, l.map(|l| self.read(l)).transpose()?))).collect()
    }

    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn collections(&self) -> Vec<(String, usize, Vec<String>)> {
        self.colls
            .iter()
            .map(|(n, c)| (n.clone(), c.live, c.indexes.keys().cloned().chain(c.vindexes.keys().map(|k| format!("{k} (vector)"))).chain(c.tindexes.keys().map(|k| format!("{k} (text)"))).collect()))
            .collect()
    }

    /// Ids of live documents in a collection, ascending, starting after `after`.
    pub fn ids(&self, coll: &str, after: Option<u64>, limit: usize) -> Vec<u64> {
        let Some(c) = self.colls.get(coll) else { return Vec::new() };
        let start = match after {
            Some(a) => match a.checked_add(1) {
                Some(s) => s,
                None => return Vec::new(),
            },
            None => 0,
        };
        c.docs.range(start..).filter(|(_, h)| matches!(h.last(), Some((_, Some(_))))).map(|(&id, _)| id).take(limit).collect()
    }

    /// Documents matching all filters, by id. Uses an index for the first indexed filter it can.
    pub fn find(&self, coll: &str, filters: &[Filter], limit: usize) -> io::Result<Vec<(u64, Value)>> {
        self.find_after(coll, filters, None, limit)
    }

    /// `find` for ids greater than `after`: pass the last id of one page to get the next.
    pub fn find_after(&self, coll: &str, filters: &[Filter], after: Option<u64>, limit: usize) -> io::Result<Vec<(u64, Value)>> {
        let Some(c) = self.colls.get(coll) else { return Ok(Vec::new()) };
        let start = match after {
            Some(a) => match a.checked_add(1) {
                Some(s) => s,
                None => return Ok(Vec::new()),
            },
            None => 0,
        };
        let from_index = filters.iter().find_map(|f| {
            let idx = c.indexes.get(&f.path)?;
            if !matches!(f.value, Value::Null | Value::Bool(_) | Value::Num(_) | Value::Str(_)) {
                return None;
            }
            let k = Key(f.value.clone());
            use std::ops::Bound::*;
            let range: (std::ops::Bound<Key>, std::ops::Bound<Key>) = match f.op {
                Op::Eq => (Included(k.clone()), Included(k)),
                Op::Gt => (Excluded(k), Unbounded),
                Op::Ge => (Included(k), Unbounded),
                Op::Lt => (Unbounded, Excluded(k)),
                Op::Le => (Unbounded, Included(k)),
                _ => return None,
            };
            let mut ids: Vec<u64> = idx.range(range).flat_map(|(_, ids)| ids.iter().copied()).collect();
            ids.sort_unstable();
            Some(ids)
        });
        let mut out = Vec::new();
        if limit == 0 {
            return Ok(out);
        }
        let candidates: Box<dyn Iterator<Item = u64>> = match from_index {
            Some(ids) => Box::new(ids.into_iter().filter(move |&id| id >= start)),
            None => Box::new(c.docs.range(start..).map(|(&id, _)| id)),
        };
        for id in candidates {
            if let Some(loc) = c.current(id) {
                let doc = self.read_current(c, id, loc)?;
                if filters.iter().all(|f| f.matches(&doc)) {
                    out.push((id, doc));
                    if out.len() >= limit {
                        break;
                    }
                }
            }
        }
        Ok(out)
    }

    /// The k documents whose vector at `path` is most similar (cosine) to `query`,
    /// optionally only among documents matching `filters`.
    pub fn nearest(&self, coll: &str, path: &str, query: &[f32], k: usize, filters: &[Filter]) -> io::Result<Vec<(u64, f32, Value)>> {
        let h = self.colls.get(coll).and_then(|c| c.vindexes.get(path)).filter(|h| h.dim() == query.len() && !h.is_empty());
        let Some(h) = h else { return self.nearest_exact(coll, path, query, k, filters) };
        // Small sets: exact scan of the in-RAM vectors. Large sets: HNSW with a wide beam.
        let ranked = |want: usize| -> Vec<(u64, f32)> {
            if h.len() <= BRUTE_MAX {
                h.brute(query, want, &|_| true)
            } else {
                h.search(query, want, (want * 40).max(400), &|_| true)
            }
        };
        let mut out = Vec::with_capacity(k);
        if k == 0 {
            return Ok(out);
        }
        if filters.is_empty() {
            for (id, score) in ranked(k) {
                if let Some(d) = self.get(coll, id)? {
                    out.push((id, score, d));
                }
            }
            return Ok(out);
        }
        // With filters: walk the ranking, keep matches; fall back to exact if too few pass.
        for (id, score) in ranked(if h.len() <= BRUTE_MAX { h.len() } else { (k * 20).max(400) }) {
            let Some(d) = self.get(coll, id)? else { continue };
            if filters.iter().all(|f| f.matches(&d)) {
                out.push((id, score, d));
                if out.len() == k {
                    return Ok(out);
                }
            }
        }
        if h.len() <= BRUTE_MAX {
            return Ok(out); // the scan above was already exhaustive
        }
        self.nearest_exact(coll, path, query, k, filters)
    }

    /// Exact (brute-force) cosine search; always correct, slower on large collections.
    pub fn nearest_exact(&self, coll: &str, path: &str, query: &[f32], k: usize, filters: &[Filter]) -> io::Result<Vec<(u64, f32, Value)>> {
        let qn = norm(query);
        if qn == 0.0 || k == 0 || !qn.is_finite() {
            return Ok(Vec::new());
        }
        let mut scored: Vec<(u64, f32, Value)> = Vec::new();
        for (id, doc) in self.find(coll, filters, usize::MAX)? {
            let Some(v) = doc.get_path(path).and_then(|v| v.as_vector()) else { continue };
            if v.len() != query.len() {
                continue;
            }
            let vn = norm(&v);
            if vn == 0.0 || !vn.is_finite() {
                continue;
            }
            let dot: f32 = v.iter().zip(query).map(|(a, b)| a * b).sum();
            scored.push((id, dot / (vn * qn), doc));
            if scored.len() > 4 * k + 64 {
                scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                scored.truncate(k);
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(k);
        Ok(scored)
    }

    /// Write the current state to a new snapshot and empty the log. Old versions are dropped.
    /// The snapshot is streamed to disk, so this needs no more RAM than the indexes.
    pub fn compact(&mut self) -> io::Result<()> {
        self.check_writable()?;
        self.sync()?;
        let snap_path = self.dir.join("strata.snap");
        let seq = self.seq;
        let mut new_locs: Vec<(String, u64, u64, Loc)> = Vec::new(); // coll, id, seq, loc
        let tmp = wal::write_temp(&snap_path, |w| {
            let mut pos = 0u64;
            let mut buf = Vec::new();
            let mut emit = |w: &mut std::io::BufWriter<File>, r: &Record, buf: &mut Vec<u8>| -> io::Result<u64> {
                buf.clear();
                r.encode(buf);
                w.write_all(buf)?;
                let at = pos;
                pos += buf.len() as u64;
                Ok(at)
            };
            for (name, c) in &self.colls {
                emit(w, &Record { body_pos: 0, op: OP_META, seq, coll: name.clone(), id: c.next_id, body: Vec::new() }, &mut buf)?;
                for (op, paths) in [(OP_TINDEX, c.tindexes.keys().collect::<Vec<_>>()), (OP_VINDEX, c.vindexes.keys().collect()), (OP_INDEX, c.indexes.keys().collect())] {
                    for path in paths {
                        emit(w, &Record { body_pos: 0, op, seq: 0, coll: name.clone(), id: 0, body: path.as_bytes().to_vec() }, &mut buf)?;
                    }
                }
                for (&id, h) in &c.docs {
                    if let Some((s, Some(loc))) = h.last() {
                        let r = Record { body_pos: 0, op: OP_PUT, seq: *s, coll: name.clone(), id, body: self.read_raw(*loc)? };
                        let at = emit(w, &r, &mut buf)?;
                        new_locs.push((name.clone(), id, *s, Loc { file: SNAP, pos: at + r.body_offset(), len: r.body.len() as u32 }));
                    }
                }
            }
            Ok(())
        })?;
        // Swap the new snapshot in (on Windows a file must be closed before it is replaced).
        self.snap_r = None;
        if let Err(e) = wal::replace(&tmp, &snap_path) {
            let _ = std::fs::remove_file(&tmp);
            self.snap_r = open_existing(&snap_path)?;
            return Err(e);
        }
        // The new snapshot is in place: point every document at it before anything else.
        for c in self.colls.values_mut() {
            c.docs.clear();
        }
        for (name, id, s, loc) in new_locs {
            self.colls.get_mut(&name).unwrap().docs.insert(id, vec![(s, Some(loc))]);
        }
        self.snap_seq = seq;
        // A crash from here on is safe: on reopen, log records with seq <= the snapshot's are skipped.
        let reopened = (|| -> io::Result<()> {
            self.snap_r = Some(File::open(&snap_path)?);
            self.wal = None;
            self.log_r = None;
            let log_path = self.dir.join("strata.log");
            self.wal = Some(Wal::open(&log_path, 0)?);
            self.log_r = Some(File::open(&log_path)?);
            Ok(())
        })();
        if let Err(e) = reopened {
            self.poisoned = Some(format!("compaction could not reopen the data files ({e}); reopen the database"));
            return Err(e);
        }
        // Graphs that are mostly deleted nodes start fresh; then all are saved at the new seq.
        for c in self.colls.values_mut() {
            for h in c.vindexes.values_mut() {
                if h.deleted() > h.len() / 4 {
                    *h = h.rebuilt();
                }
            }
            for t in c.tindexes.values_mut() {
                if t.emb.deleted() > t.emb.len() / 4 {
                    t.emb = t.emb.rebuilt();
                }
            }
        }
        self.save_graphs(true)
    }

    pub fn stats(&self) -> Stats {
        let size = |n: &str| std::fs::metadata(self.dir.join(n)).map(|m| m.len()).unwrap_or(0);
        Stats {
            collections: self.colls.len(),
            documents: self.colls.values().map(|c| c.live).sum(),
            versions: self.colls.values().map(|c| c.docs.values().map(|h| h.len()).sum::<usize>()).sum(),
            seq: self.seq,
            log_bytes: size("strata.log"),
            snap_bytes: size("strata.snap"),
            recovered_torn_tail: self.recovered_torn_tail,
            read_only_reason: self.check_writable().err().map(|e| e.to_string()),
        }
    }

    /// Vectors held by a text index's graph (window vectors with the model). For tests and tools.
    #[doc(hidden)]
    pub fn text_index_vectors(&self, coll: &str, path: &str) -> Option<usize> {
        Some(self.colls.get(coll)?.tindexes.get(path)?.emb.len())
    }
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

impl Drop for Db {
    fn drop(&mut self) {
        if self.wal.is_some() {
            let _ = self.save_graphs(false);
        }
    }
}
