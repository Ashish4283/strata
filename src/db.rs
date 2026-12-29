//! The database: collections of JSON documents kept ON DISK, every version kept until compaction,
//! secondary indexes on JSON paths, filters, vector search and crash-safe persistence.
//!
//! Memory holds only keys, the disk location of each version and the indexes (a Bitcask-style
//! keydir); document bodies are read from the files on demand, so data can be larger than RAM.
//!
//! Files in the data directory:
//!   strata.log   write-ahead log (every change, appended before it is applied)
//!   strata.snap  compacted state, written atomically; log records with seq <= its seq are skipped

use crate::hnsw::Hnsw;
use crate::model::Model;
use std::sync::{Arc, OnceLock};
use crate::text::{self, Bm25};
use std::cell::RefCell;
use std::collections::HashMap;
use crate::json::Value;
use crate::wal::{self, Record, Wal, OP_DELETE, OP_INDEX, OP_PUT};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

/// Up to this many vectors, `nearest` scans them all (exact, ~1 ms per 10k at 384-d).
const BRUTE_MAX: usize = 20_000;
const OP_VINDEX: u8 = 5;
const OP_TINDEX: u8 = 6; // body = JSON path of a text field
const OP_TXN_BEGIN: u8 = 7; // id = number of records that follow
const OP_TXN_END: u8 = 8;
/// Hot documents kept parsed in RAM per collection (two generations, ~LRU).
pub const DEFAULT_HOT_DOCS: usize = 50_000; // body = JSON path of a vector field
const OP_META: u8 = 4; // snapshot only: seq = snapshot seq, id = the collection's next id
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

/// The built-in model (Creative4AI MiniLang), loaded once per process if its file is present.
pub fn builtin_model() -> Option<Arc<Model>> {
    static M: OnceLock<Option<Arc<Model>>> = OnceLock::new();
    M.get_or_init(|| crate::model::find_model_file().and_then(|p| Model::load(&p).ok()).map(Arc::new)).clone()
}

fn field_text(doc: &Value, path: &str) -> String {
    let mut t = String::new();
    if let Some(v) = doc.get_path(path) {
        text::text_of(v, &mut t);
    }
    t
}

/// Full-text index on one field: BM25 plus embeddings (our model, or the hashing fallback)
/// in an HNSW graph.
pub struct TextIndex {
    bm25: Bm25,
    emb: Hnsw,
    model: Option<Arc<Model>>,
    /// Embeddings computed ahead of `apply` (in parallel) by `commit` / index builds.
    pending: HashMap<u64, Vec<f32>>,
}

impl TextIndex {
    fn new(model: Option<Arc<Model>>) -> TextIndex {
        TextIndex { bm25: Bm25::default(), emb: Hnsw::new(16, 200), model, pending: HashMap::new() }
    }
    /// Which embedder built this index ("hash" or the model's name).
    pub fn kind(&self) -> String {
        self.model.as_ref().map(|m| m.name.clone()).unwrap_or_else(|| "hash".into())
    }
    fn embed(&self, t: &str) -> Vec<f32> {
        match &self.model {
            Some(m) => m.embed(t).unwrap_or_default(),
            None => text::embed(t),
        }
    }
    fn embed_many(&self, texts: &[String]) -> Vec<Vec<f32>> {
        match &self.model {
            Some(m) => m.embed_many(texts).unwrap_or_else(|_| texts.iter().map(|t| self.embed(t)).collect()),
            None => texts.iter().map(|t| text::embed(t)).collect(),
        }
    }
    /// Below this similarity a semantic hit is noise.
    fn floor(&self) -> f32 {
        if self.model.is_some() { MODEL_FLOOR } else { 0.15 }
    }
    fn add(&mut self, id: u64, doc: &Value, path: &str, with_vector: bool) {
        let t = field_text(doc, path);
        if t.trim().is_empty() {
            self.remove(id, with_vector);
            return;
        }
        self.bm25.add(id, &t);
        if with_vector {
            let v = self.pending.remove(&id).unwrap_or_else(|| self.embed(&t));
            self.emb.insert(id, &v);
        }
    }
    fn remove(&mut self, id: u64, with_vector: bool) {
        self.bm25.remove(id);
        if with_vector {
            self.emb.remove(id);
        }
    }
}

/// Similarity floor for the built-in model's semantic hits.
const MODEL_FLOOR: f32 = 0.1;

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

impl Collection {
    fn current(&self, id: u64) -> Option<Loc> {
        self.docs.get(&id)?.last()?.1
    }
}

pub struct Stats {
    pub collections: usize,
    pub documents: usize,
    pub versions: usize,
    pub seq: u64,
    pub log_bytes: u64,
    pub snap_bytes: u64,
    pub recovered_torn_tail: bool,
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
    /// Highest seq in the snapshot and log as opened (used to reject stale saved graphs).
    max_seq_on_disk: u64,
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

impl Db {
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Db> {
        Db::open_with(dir, Durability::Always)
    }

    pub fn open_with(dir: impl AsRef<Path>, durability: Durability) -> io::Result<Db> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let mut db = Db {
            dir: dir.clone(),
            wal: None,
            snap_r: File::open(dir.join("strata.snap")).ok(),
            log_r: None,
            seq: 0,
            colls: BTreeMap::new(),
            durability,
            recovered_torn_tail: false,
            hot_docs: DEFAULT_HOT_DOCS,
            max_seq_on_disk: 0,
        };

        // 1. Snapshot (written atomically, so it must be whole).
        let snap = wal::read_all(&dir.join("strata.snap"))?;
        if snap.torn {
            return Err(corrupt("snapshot is corrupt"));
        }
        let log_path = dir.join("strata.log");
        let replay = wal::read_all(&log_path)?;
        db.max_seq_on_disk = snap.records.iter().chain(replay.records.iter()).map(|r| r.seq).max().unwrap_or(0);
        let mut snap_seq = 0;
        for r in snap.records {
            if r.op == OP_META {
                snap_seq = snap_seq.max(r.seq);
                let cap = db.hot_docs;
                db.colls.entry(r.coll.clone()).or_insert_with(|| Collection { hot: RefCell::new(Hot { cap, ..Default::default() }), ..Default::default() }).next_id = r.id;
            } else {
                db.apply(r, SNAP)?;
            }
        }
        db.seq = db.seq.max(snap_seq);

        // 2. Log: replay what came after the snapshot, cut off a torn tail.
        // A transaction counts only when its END record made it to disk; a dangling one
        // (crash mid-write) is cut off together with everything after it.
        let mut valid_len = replay.valid_len;
        let mut torn = replay.torn;
        let mut ready: Vec<Record> = Vec::with_capacity(replay.records.len());
        let mut pending: Option<(u64, Vec<Record>)> = None; // (start offset, records)
        for r in replay.records {
            match r.op {
                OP_TXN_BEGIN => {
                    if pending.is_some() {
                        return Err(corrupt("nested transaction in log"));
                    }
                    pending = Some((r.body_pos - r.body_offset(), Vec::new()));
                }
                OP_TXN_END => match pending.take() {
                    Some((_, recs)) => ready.extend(recs),
                    None => return Err(corrupt("transaction end without begin")),
                },
                _ => match pending.as_mut() {
                    Some((_, recs)) => recs.push(r),
                    None => ready.push(r),
                },
            }
        }
        if let Some((start, _)) = pending {
            valid_len = start;
            torn = true;
        }
        db.recovered_torn_tail = torn;
        db.wal = Some(Wal::open(&log_path, valid_len)?);
        db.log_r = Some(File::open(&log_path)?);
        for r in ready {
            if r.seq > snap_seq {
                db.apply(r, LOG)?;
            }
        }
        Ok(db)
    }

    fn read(&self, loc: Loc) -> io::Result<Value> {
        let f = match loc.file {
            SNAP => self.snap_r.as_ref(),
            _ => self.log_r.as_ref(),
        }
        .ok_or_else(|| corrupt("data file missing"))?;
        parse_body(&wal::read_at(f, loc.pos, loc.len as usize)?)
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

    /// Apply a logged record. `r.body_pos` must point at the body inside `file`.
    fn apply(&mut self, r: Record, file: u8) -> io::Result<()> {
        self.seq = self.seq.max(r.seq);
        let name = r.coll.clone();
        let cap = self.hot_docs;
        self.colls.entry(name.clone()).or_insert_with(|| Collection { hot: RefCell::new(Hot { cap, ..Default::default() }), ..Default::default() });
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
                    t.add(r.id, &doc, path, v);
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
                        t.remove(r.id, v);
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
                let mut idx = Index::new();
                let live: Vec<(u64, Loc)> = self.colls[&name].docs.iter().filter_map(|(&id, h)| Some((id, h.last()?.1?))).collect();
                for (id, loc) in live {
                    if let Some(k) = index_key(&self.read(loc)?, &path) {
                        idx.entry(k).or_default().insert(id);
                    }
                }
                self.colls.get_mut(&name).unwrap().indexes.insert(path, idx);
            }
            OP_VINDEX => {
                let path = String::from_utf8(r.body).map_err(|_| corrupt("bad index path"))?;
                // A saved graph is used if it is whole and not ahead of the data on disk.
                let saved = std::fs::read(self.vindex_file(&name, &path)).ok().and_then(|b| Hnsw::from_bytes(&b));
                if let Some(h) = saved.filter(|h| h.upto_seq <= self.max_seq_on_disk) {
                    self.colls.get_mut(&name).unwrap().vindexes.insert(path, h);
                    return Ok(());
                }
                let mut h = Hnsw::new(16, 200);
                let live: Vec<(u64, Loc)> = self.colls[&name].docs.iter().filter_map(|(&id, h)| Some((id, h.last()?.1?))).collect();
                for (id, loc) in live {
                    if let Some(v) = self.read(loc)?.get_path(&path).and_then(|v| v.as_vector()) {
                        h.insert(id, &v);
                    }
                }
                self.colls.get_mut(&name).unwrap().vindexes.insert(path, h);
            }
            OP_TINDEX => {
                let path = String::from_utf8(r.body).map_err(|_| corrupt("bad index path"))?;
                let mut t = TextIndex::new(builtin_model());
                let saved = std::fs::read(self.tindex_file(&name, &path, &t.kind())).ok().and_then(|b| Hnsw::from_bytes(&b));
                let have_graph = match saved.filter(|h| h.upto_seq <= self.max_seq_on_disk) {
                    Some(h) => {
                        t.emb = h;
                        true
                    }
                    None => false,
                };
                let live: Vec<(u64, Loc)> = self.colls[&name].docs.iter().filter_map(|(&id, h)| Some((id, h.last()?.1?))).collect();
                let mut docs = Vec::with_capacity(live.len());
                for (id, loc) in live {
                    docs.push((id, self.read(loc)?));
                }
                if !have_graph {
                    // Embed everything at once, on all cores.
                    let texts: Vec<String> = docs.iter().map(|(_, d)| field_text(d, &path)).collect();
                    for ((id, _), v) in docs.iter().zip(t.embed_many(&texts)) {
                        t.pending.insert(*id, v);
                    }
                }
                for (id, d) in &docs {
                    t.add(*id, d, &path, !have_graph);
                }
                t.pending.clear();
                self.colls.get_mut(&name).unwrap().tindexes.insert(path, t);
            }
            OP_TXN_BEGIN | OP_TXN_END => {}
            _ => return Err(corrupt("unknown record op")),
        }
        Ok(())
    }

    /// Write-ahead: log (and sync per durability) first, then apply.
    fn commit(&mut self, mut records: Vec<Record>) -> io::Result<()> {
        self.precompute_embeddings(&records);
        let seq = self.seq;
        let wal = self.wal.as_mut().expect("log open");
        let start = wal.len();
        let mut buf = Vec::new();
        let txn = records.len() > 1;
        if txn {
            Record { body_pos: 0, op: OP_TXN_BEGIN, seq, coll: String::new(), id: records.len() as u64, body: Vec::new() }.encode(&mut buf);
        }
        for r in records.iter_mut() {
            r.body_pos = start + buf.len() as u64 + r.body_offset();
            r.encode(&mut buf);
        }
        if txn {
            Record { body_pos: 0, op: OP_TXN_END, seq, coll: String::new(), id: 0, body: Vec::new() }.encode(&mut buf);
        }
        wal.append(&buf)?;
        wal.flush()?; // readers use a separate handle, so bytes must reach the OS
        if self.durability == Durability::Always {
            wal.sync()?;
        }
        for r in records {
            self.apply(r, LOG)?;
        }
        Ok(())
    }

    /// Embed the text of incoming documents for every text index, in parallel, before `apply`.
    fn precompute_embeddings(&mut self, records: &[Record]) {
        for (name, c) in self.colls.iter_mut() {
            if c.tindexes.is_empty() {
                continue;
            }
            let puts: Vec<(u64, Value)> = records
                .iter()
                .filter(|r| r.op == OP_PUT && &r.coll == name)
                .filter_map(|r| Some((r.id, parse_body(&r.body).ok()?)))
                .collect();
            if puts.len() < 2 {
                continue; // a single doc is embedded inline
            }
            for (path, t) in c.tindexes.iter_mut() {
                let texts: Vec<String> = puts.iter().map(|(_, d)| field_text(d, path)).collect();
                for ((id, _), v) in puts.iter().zip(t.embed_many(&texts)) {
                    t.pending.insert(*id, v);
                }
            }
        }
    }

    /// Embed text with the model a text index uses (our model when present). For callers
    /// that want vectors directly.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        match builtin_model() {
            Some(m) => m.embed(text).unwrap_or_default(),
            None => text::embed(text),
        }
    }

    /// Name of the embedder in use: the built-in model's name, or "hash".
    pub fn embedder_name(&self) -> String {
        builtin_model().map(|m| m.name.clone()).unwrap_or_else(|| "hash".into())
    }

    fn tindex_file(&self, coll: &str, path: &str, kind: &str) -> PathBuf {
        let safe: String = path.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        let k: String = kind.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        self.dir.join(format!("tindex-{coll}-{safe}-{k}-{:08x}.hnsw", crate::crc::crc32(path.as_bytes())))
    }

    fn record(&mut self, op: u8, coll: &str, id: u64, body: Vec<u8>) -> Record {
        self.seq += 1;
        Record { body_pos: 0, op, seq: self.seq, coll: coll.to_string(), id, body }
    }

    /// Insert one document; returns its id.
    pub fn insert(&mut self, coll: &str, doc: Value) -> io::Result<u64> {
        Ok(self.insert_many(coll, vec![doc])?[0])
    }

    /// Insert many documents with one disk sync; returns their ids.
    pub fn insert_many(&mut self, coll: &str, docs: Vec<Value>) -> io::Result<Vec<u64>> {
        check_name(coll)?;
        let mut next = self.colls.get(coll).map(|c| c.next_id).unwrap_or(0);
        let mut recs = Vec::with_capacity(docs.len());
        let mut ids = Vec::with_capacity(docs.len());
        for d in docs {
            if !matches!(d, Value::Obj(_)) {
                return Err(bad("a document must be a JSON object"));
            }
            let r = self.record(OP_PUT, coll, next, d.to_json().into_bytes());
            ids.push(next);
            next += 1;
            recs.push(r);
        }
        self.commit(recs)?;
        Ok(ids)
    }

    /// Replace a document (a new version; the old one stays readable with `as_of`).
    pub fn update(&mut self, coll: &str, id: u64, doc: Value) -> io::Result<()> {
        check_name(coll)?;
        if self.colls.get(coll).and_then(|c| c.current(id)).is_none() {
            return Err(bad(format!("no document {id} in {coll}")));
        }
        if !matches!(doc, Value::Obj(_)) {
            return Err(bad("a document must be a JSON object"));
        }
        let r = self.record(OP_PUT, coll, id, doc.to_json().into_bytes());
        self.commit(vec![r])
    }

    pub fn delete(&mut self, coll: &str, id: u64) -> io::Result<bool> {
        if self.colls.get(coll).and_then(|c| c.current(id)).is_none() {
            return Ok(false);
        }
        let r = self.record(OP_DELETE, coll, id, Vec::new());
        self.commit(vec![r])?;
        Ok(true)
    }

    pub fn create_index(&mut self, coll: &str, path: &str) -> io::Result<()> {
        check_name(coll)?;
        if path.is_empty() {
            return Err(bad("index path is empty"));
        }
        let r = self.record(OP_INDEX, coll, 0, path.as_bytes().to_vec());
        self.commit(vec![r])
    }

    fn vindex_file(&self, coll: &str, path: &str) -> PathBuf {
        let safe: String = path.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        self.dir.join(format!("vindex-{coll}-{safe}-{:08x}.hnsw", crate::crc::crc32(path.as_bytes())))
    }

    /// Write every vector index graph to disk so the next open loads it instead of rebuilding.
    /// Called by `compact` and when the database is dropped.
    pub fn save_vector_indexes(&mut self) -> io::Result<()> {
        if self.colls.values().all(|c| c.vindexes.is_empty() && c.tindexes.is_empty()) {
            return Ok(());
        }
        self.sync()?; // the graph must never be ahead of the log on disk
        let seq = self.seq;
        let mut files = Vec::new();
        for (name, c) in self.colls.iter_mut() {
            for (path, h) in c.vindexes.iter_mut() {
                h.upto_seq = seq;
                files.push((name.clone(), path.clone(), h.to_bytes()));
            }
        }
        for (name, path, bytes) in files {
            wal::write_atomic(&self.vindex_file(&name, &path), &bytes)?;
        }
        let mut tfiles = Vec::new();
        for (name, c) in self.colls.iter_mut() {
            for (path, t) in c.tindexes.iter_mut() {
                t.emb.upto_seq = seq;
                tfiles.push((name.clone(), path.clone(), t.kind(), t.emb.to_bytes()));
            }
        }
        for (name, path, kind, bytes) in tfiles {
            wal::write_atomic(&self.tindex_file(&name, &path, &kind), &bytes)?;
        }
        Ok(())
    }

    /// Build an HNSW vector index on `path`; `nearest` on that path then uses it.
    pub fn create_vector_index(&mut self, coll: &str, path: &str) -> io::Result<()> {
        check_name(coll)?;
        if path.is_empty() {
            return Err(bad("index path is empty"));
        }
        let r = self.record(OP_VINDEX, coll, 0, path.as_bytes().to_vec());
        self.commit(vec![r])
    }

    pub fn sync(&mut self) -> io::Result<()> {
        self.wal.as_mut().expect("log open").sync()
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
                    if !matches!(doc, Value::Obj(_)) {
                        return Err(bad("a document must be a JSON object"));
                    }
                    let n = next.entry(coll.clone()).or_insert_with(|| self.colls.get(&coll).map(|c| c.next_id).unwrap_or(0));
                    let id = *n;
                    *n += 1;
                    live.insert((coll.clone(), id), true);
                    recs.push((OP_PUT, coll, id, doc.to_json().into_bytes()));
                    out.push(Some(id));
                }
                Write::Update { coll, id, doc } => {
                    check_name(&coll)?;
                    if !matches!(doc, Value::Obj(_)) {
                        return Err(bad("a document must be a JSON object"));
                    }
                    let exists = live.get(&(coll.clone(), id)).copied().unwrap_or_else(|| self.colls.get(&coll).and_then(|c| c.current(id)).is_some());
                    if !exists {
                        return Err(bad(format!("no document {id} in {coll}")));
                    }
                    recs.push((OP_PUT, coll, id, doc.to_json().into_bytes()));
                    out.push(None);
                }
                Write::Delete { coll, id } => {
                    let exists = live.get(&(coll.clone(), id)).copied().unwrap_or_else(|| self.colls.get(&coll).and_then(|c| c.current(id)).is_some());
                    if !exists {
                        return Err(bad(format!("no document {id} in {coll}")));
                    }
                    live.insert((coll.clone(), id), false);
                    recs.push((OP_DELETE, coll, id, Vec::new()));
                    out.push(None);
                }
            }
        }
        if recs.is_empty() {
            return Ok(out);
        }
        let records = recs.into_iter().map(|(op, coll, id, body)| self.record(op, &coll, id, body)).collect();
        self.commit(records)?;
        Ok(out)
    }

    /// Full-text index on a field (strings anywhere inside it): BM25 keywords plus built-in
    /// embeddings, so `search` works with no model and no vectors supplied.
    pub fn create_text_index(&mut self, coll: &str, path: &str) -> io::Result<()> {
        check_name(coll)?;
        if path.is_empty() {
            return Err(bad("index path is empty"));
        }
        let r = self.record(OP_TINDEX, coll, 0, path.as_bytes().to_vec());
        self.commit(vec![r])
    }

    /// Search a text-indexed field. `vector` = (vector field, query vector) adds results from
    /// your own embeddings (that field needs a vector index) to the fusion.
    /// Returns (id, score, doc), best first; only documents passing `filters`.
    pub fn search(&self, coll: &str, path: &str, query: &str, k: usize, mode: SearchMode, vector: Option<(&str, &[f32])>, filters: &[Filter]) -> io::Result<Vec<(u64, f32, Value)>> {
        let Some(c) = self.colls.get(coll) else { return Ok(Vec::new()) };
        let Some(t) = c.tindexes.get(path) else { return Err(bad(format!("no text index on {coll}.{path}: create one first"))) };
        let pool = if filters.is_empty() { (k * 4).max(50) } else { (k * 40).max(500) };
        let mut lists: Vec<Vec<u64>> = Vec::new();
        let mut single: Option<Vec<(u64, f32)>> = None;
        if mode != SearchMode::Semantic {
            let l = t.bm25.search(query, pool);
            if mode == SearchMode::Keyword {
                single = Some(l.clone());
            }
            lists.push(l.into_iter().map(|x| x.0).collect());
        }
        if mode != SearchMode::Keyword {
            let own = vector.and_then(|(vp, q)| Some((c.vindexes.get(vp).filter(|h| h.dim() == q.len())?, q)));
            let l = match own {
                Some((h, q)) => rank(h, q, pool),
                // Built-in embeddings are lexical: below this similarity a hit shares nothing useful.
                None => {
                    let floor = t.floor();
                    rank(&t.emb, &t.embed(query), pool).into_iter().filter(|x| x.1 >= floor).collect()
                }
            };
            if mode == SearchMode::Semantic {
                single = Some(l.clone());
            }
            lists.push(l.into_iter().map(|x| x.0).collect());
        }
        let ranked = match single {
            Some(l) => l,
            None => text::rrf(&lists, pool),
        };
        let mut out = Vec::with_capacity(k);
        for (id, score) in ranked {
            let Some(loc) = c.current(id) else { continue };
            let d = self.read_current(c, id, loc)?;
            if filters.iter().all(|f| f.matches(&d)) {
                out.push((id, score, d));
                if out.len() == k {
                    break;
                }
            }
        }
        Ok(out)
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
        let start = after.map(|a| a + 1).unwrap_or(0);
        c.docs.range(start..).filter(|(_, h)| matches!(h.last(), Some((_, Some(_))))).map(|(&id, _)| id).take(limit).collect()
    }

    /// Documents matching all filters, by id. Uses an index for the first indexed filter it can.
    pub fn find(&self, coll: &str, filters: &[Filter], limit: usize) -> io::Result<Vec<(u64, Value)>> {
        let Some(c) = self.colls.get(coll) else { return Ok(Vec::new()) };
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
        let candidates: Vec<u64> = match from_index {
            Some(ids) => ids,
            None => c.docs.keys().copied().collect(),
        };
        let mut out = Vec::new();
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
    /// optionally only among documents matching `filters`. Exact search.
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
        if qn == 0.0 || k == 0 {
            return Ok(Vec::new());
        }
        let mut scored: Vec<(u64, f32, Value)> = Vec::new();
        for (id, doc) in self.find(coll, filters, usize::MAX)? {
            let Some(v) = doc.get_path(path).and_then(|v| v.as_vector()) else { continue };
            if v.len() != query.len() {
                continue;
            }
            let vn = norm(&v);
            if vn == 0.0 {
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
    pub fn compact(&mut self) -> io::Result<()> {
        self.sync()?;
        let mut buf = Vec::new();
        let mut new_locs: Vec<(String, u64, u64, Loc)> = Vec::new(); // coll, id, seq, loc
        for (name, c) in &self.colls {
            Record { body_pos: 0, op: OP_META, seq: self.seq, coll: name.clone(), id: c.next_id, body: Vec::new() }.encode(&mut buf);
            for path in c.tindexes.keys() {
                Record { body_pos: 0, op: OP_TINDEX, seq: 0, coll: name.clone(), id: 0, body: path.as_bytes().to_vec() }.encode(&mut buf);
            }
            for path in c.vindexes.keys() {
                Record { body_pos: 0, op: OP_VINDEX, seq: 0, coll: name.clone(), id: 0, body: path.as_bytes().to_vec() }.encode(&mut buf);
            }
            for path in c.indexes.keys() {
                Record { body_pos: 0, op: OP_INDEX, seq: 0, coll: name.clone(), id: 0, body: path.as_bytes().to_vec() }.encode(&mut buf);
            }
            for (&id, h) in &c.docs {
                if let Some((s, Some(loc))) = h.last() {
                    let doc = self.read(*loc)?;
                    let r = Record { body_pos: 0, op: OP_PUT, seq: *s, coll: name.clone(), id, body: doc.to_json().into_bytes() };
                    let pos = buf.len() as u64 + r.body_offset();
                    new_locs.push((name.clone(), id, *s, Loc { file: SNAP, pos, len: r.body.len() as u32 }));
                    r.encode(&mut buf);
                }
            }
        }
        self.snap_r = None; // close before replacing (Windows)
        wal::write_atomic(&self.dir.join("strata.snap"), &buf)?;
        // A crash from here on is safe: on reopen, log records with seq <= the snapshot's are skipped.
        self.wal = None;
        self.log_r = None;
        let log_path = self.dir.join("strata.log");
        self.wal = Some(Wal::open(&log_path, 0)?);
        self.log_r = Some(File::open(&log_path)?);
        self.snap_r = Some(File::open(self.dir.join("strata.snap"))?);
        for c in self.colls.values_mut() {
            c.docs.clear();
        }
        for (name, id, seq, loc) in new_locs {
            self.colls.get_mut(&name).unwrap().docs.insert(id, vec![(seq, Some(loc))]);
        }
        self.save_vector_indexes()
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
        }
    }
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

impl Drop for Db {
    fn drop(&mut self) {
        if self.wal.is_some() {
            let _ = self.save_vector_indexes();
        }
    }
}
