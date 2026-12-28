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
use crate::json::Value;
use crate::wal::{self, Record, Wal, OP_DELETE, OP_INDEX, OP_PUT};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

/// Up to this many vectors, `nearest` scans them all (exact, ~1 ms per 10k at 384-d).
const BRUTE_MAX: usize = 20_000;
const OP_VINDEX: u8 = 5; // body = JSON path of a vector field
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
                db.colls.entry(r.coll.clone()).or_default().next_id = r.id;
            } else {
                db.apply(r, SNAP)?;
            }
        }
        db.seq = db.seq.max(snap_seq);

        // 2. Log: replay what came after the snapshot, cut off a torn tail.
        db.recovered_torn_tail = replay.torn;
        db.wal = Some(Wal::open(&log_path, replay.valid_len)?);
        db.log_r = Some(File::open(&log_path)?);
        for r in replay.records {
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
        self.colls.entry(name.clone()).or_default();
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
            _ => return Err(corrupt("unknown record op")),
        }
        Ok(())
    }

    /// Write-ahead: log (and sync per durability) first, then apply.
    fn commit(&mut self, mut records: Vec<Record>) -> io::Result<()> {
        let wal = self.wal.as_mut().expect("log open");
        let start = wal.len();
        let mut buf = Vec::new();
        for r in records.iter_mut() {
            r.body_pos = start + buf.len() as u64 + r.body_offset();
            r.encode(&mut buf);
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
        if self.colls.values().all(|c| c.vindexes.is_empty()) {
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
        match self.colls.get(coll).and_then(|c| c.current(id)) {
            Some(loc) => Ok(Some(self.read(loc)?)),
            None => Ok(None),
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
            .map(|(n, c)| (n.clone(), c.live, c.indexes.keys().cloned().chain(c.vindexes.keys().map(|k| format!("{k} (vector)"))).collect()))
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
                let doc = self.read(loc)?;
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
