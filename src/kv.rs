//! Strata KV: a Redis-style in-memory store (strings, counters, lists, hashes, expiry),
//! plus a small document cache that sits in front of the on-disk database.
//!
//! KV data lives in RAM. `save_to` / `load_from` move it into and out of the durable
//! database (collection `_kv`), which is the bridge between memory and disk. A save writes only
//! the keys that changed, in one atomic batch: a crash during a save keeps the previous state.

use crate::db::{Db, Write};
use crate::json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Str(String),
    List(VecDeque<String>),
    Hash(HashMap<String, String>),
}

impl Item {
    pub fn kind(&self) -> &'static str {
        match self {
            Item::Str(_) => "string",
            Item::List(_) => "list",
            Item::Hash(_) => "hash",
        }
    }
}

struct Entry {
    item: Item,
    /// Expiry as milliseconds since the Unix epoch (survives save/load).
    expires_ms: Option<u64>,
}

pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO).as_millis() as u64
}

#[derive(Debug, PartialEq)]
pub enum KvError {
    WrongType,
    NotInteger,
}

impl std::fmt::Display for KvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KvError::WrongType => write!(f, "WRONGTYPE operation against a key holding the wrong kind of value"),
            KvError::NotInteger => write!(f, "value is not an integer or out of range"),
        }
    }
}

/// The collection that holds saved keys.
pub const KV_COLL: &str = "_kv";

#[derive(Default)]
pub struct Kv {
    map: HashMap<String, Entry>,
    /// Keys changed since the last save.
    dirty: HashSet<String>,
    /// After FLUSHALL: every key counts as changed.
    all_dirty: bool,
    /// key -> id of its saved document in `_kv`
    doc_ids: HashMap<String, u64>,
    /// Saved documents to remove at the next save (duplicates and expired keys).
    orphans: Vec<u64>,
}

/// Simple glob: `*` any run, `?` one character.
pub fn glob(pat: &str, s: &str) -> bool {
    let (p, t): (Vec<char>, Vec<char>) = (pat.chars().collect(), s.chars().collect());
    let (mut pi, mut ti, mut star, mut mark) = (0usize, 0usize, None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(sp) = star {
            pi = sp + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

impl Kv {
    fn touch(&mut self, key: &str) {
        if !self.all_dirty && !self.dirty.contains(key) {
            self.dirty.insert(key.to_string());
        }
    }

    fn live(&mut self, key: &str) -> Option<&mut Entry> {
        let expired = matches!(self.map.get(key), Some(e) if e.expires_ms.is_some_and(|x| x <= now_ms()));
        if expired {
            self.map.remove(key);
        }
        self.map.get_mut(key)
    }

    pub fn set(&mut self, key: &str, val: &str, ttl_ms: Option<u64>) {
        self.map.insert(key.to_string(), Entry { item: Item::Str(val.to_string()), expires_ms: ttl_ms.map(|t| now_ms().saturating_add(t)) });
        self.touch(key);
    }

    pub fn get(&mut self, key: &str) -> Result<Option<String>, KvError> {
        match self.live(key) {
            None => Ok(None),
            Some(Entry { item: Item::Str(s), .. }) => Ok(Some(s.clone())),
            Some(_) => Err(KvError::WrongType),
        }
    }

    pub fn item(&mut self, key: &str) -> Option<Item> {
        self.live(key).map(|e| e.item.clone())
    }

    pub fn del(&mut self, key: &str) -> bool {
        let gone = self.live(key).is_some() && self.map.remove(key).is_some();
        if gone {
            self.touch(key);
        }
        gone
    }

    pub fn exists(&mut self, key: &str) -> bool {
        self.live(key).is_some()
    }

    pub fn incr_by(&mut self, key: &str, by: i64) -> Result<i64, KvError> {
        let cur = match self.live(key) {
            None => 0,
            Some(Entry { item: Item::Str(s), .. }) => s.parse::<i64>().map_err(|_| KvError::NotInteger)?,
            Some(_) => return Err(KvError::WrongType),
        };
        let n = cur.checked_add(by).ok_or(KvError::NotInteger)?;
        match self.live(key) {
            Some(e) => e.item = Item::Str(n.to_string()),
            None => self.set(key, &n.to_string(), None),
        }
        self.touch(key);
        Ok(n)
    }

    /// Set a time to live; false when the key does not exist.
    pub fn expire(&mut self, key: &str, ttl_ms: u64) -> bool {
        let found = match self.live(key) {
            Some(e) => {
                e.expires_ms = Some(now_ms().saturating_add(ttl_ms));
                true
            }
            None => false,
        };
        if found {
            self.touch(key);
        }
        found
    }

    pub fn persist(&mut self, key: &str) -> bool {
        let changed = match self.live(key) {
            Some(e) if e.expires_ms.is_some() => {
                e.expires_ms = None;
                true
            }
            _ => false,
        };
        if changed {
            self.touch(key);
        }
        changed
    }

    /// Remaining ms: -2 no key, -1 no expiry.
    pub fn ttl_ms(&mut self, key: &str) -> i64 {
        match self.live(key) {
            None => -2,
            Some(Entry { expires_ms: None, .. }) => -1,
            Some(Entry { expires_ms: Some(x), .. }) => x.saturating_sub(now_ms()) as i64,
        }
    }

    pub fn keys(&mut self, pattern: &str) -> Vec<String> {
        let now = now_ms();
        self.map.retain(|_, e| !e.expires_ms.is_some_and(|x| x <= now));
        let mut k: Vec<String> = self.map.keys().filter(|k| glob(pattern, k)).cloned().collect();
        k.sort();
        k
    }

    /// Live keys (no sorting, no copies).
    pub fn len(&mut self) -> usize {
        let now = now_ms();
        self.map.values().filter(|e| !e.expires_ms.is_some_and(|x| x <= now)).count()
    }

    pub fn is_empty(&mut self) -> bool {
        self.len() == 0
    }

    pub fn flush(&mut self) {
        self.map.clear();
        self.dirty.clear();
        self.all_dirty = true;
    }

    pub fn push(&mut self, key: &str, vals: &[String], left: bool) -> Result<usize, KvError> {
        if self.live(key).is_none() {
            self.map.insert(key.to_string(), Entry { item: Item::List(VecDeque::new()), expires_ms: None });
        }
        let n = match &mut self.live(key).unwrap().item {
            Item::List(l) => {
                for v in vals {
                    if left { l.push_front(v.clone()) } else { l.push_back(v.clone()) }
                }
                l.len()
            }
            _ => return Err(KvError::WrongType),
        };
        self.touch(key);
        Ok(n)
    }

    pub fn pop(&mut self, key: &str, left: bool) -> Result<Option<String>, KvError> {
        let (out, empty) = match self.live(key) {
            None => return Ok(None),
            Some(Entry { item: Item::List(l), .. }) => {
                let v = if left { l.pop_front() } else { l.pop_back() };
                (v, l.is_empty())
            }
            Some(_) => return Err(KvError::WrongType),
        };
        if empty {
            self.map.remove(key);
        }
        self.touch(key);
        Ok(out)
    }

    pub fn range(&mut self, key: &str, start: i64, stop: i64) -> Result<Vec<String>, KvError> {
        match self.live(key) {
            None => Ok(Vec::new()),
            Some(Entry { item: Item::List(l), .. }) => {
                let n = l.len() as i64;
                let fix = |i: i64| if i < 0 { (n + i).max(0) } else { i.min(n) };
                let (a, b) = (fix(start), (fix(stop) + if stop < 0 || stop < n { 1 } else { 0 }).min(n));
                Ok(if a >= b { Vec::new() } else { l.iter().skip(a as usize).take((b - a) as usize).cloned().collect() })
            }
            Some(_) => Err(KvError::WrongType),
        }
    }

    pub fn hset(&mut self, key: &str, pairs: &[(String, String)]) -> Result<usize, KvError> {
        if self.live(key).is_none() {
            self.map.insert(key.to_string(), Entry { item: Item::Hash(HashMap::new()), expires_ms: None });
        }
        let n = match &mut self.live(key).unwrap().item {
            Item::Hash(h) => pairs.iter().filter(|(f, v)| h.insert(f.clone(), v.clone()).is_none()).count(),
            _ => return Err(KvError::WrongType),
        };
        self.touch(key);
        Ok(n)
    }

    pub fn hget(&mut self, key: &str, field: &str) -> Result<Option<String>, KvError> {
        match self.live(key) {
            None => Ok(None),
            Some(Entry { item: Item::Hash(h), .. }) => Ok(h.get(field).cloned()),
            Some(_) => Err(KvError::WrongType),
        }
    }

    pub fn hdel(&mut self, key: &str, fields: &[String]) -> Result<usize, KvError> {
        let (n, empty) = match self.live(key) {
            None => return Ok(0),
            Some(Entry { item: Item::Hash(h), .. }) => (fields.iter().filter(|f| h.remove(*f).is_some()).count(), h.is_empty()),
            Some(_) => return Err(KvError::WrongType),
        };
        if empty {
            self.map.remove(key);
        }
        if n > 0 {
            self.touch(key);
        }
        Ok(n)
    }

    fn saved_form(&self, k: &str) -> Value {
        let e = &self.map[k];
        let v = match &e.item {
            Item::Str(s) => Value::Str(s.clone()),
            Item::List(l) => Value::Arr(l.iter().map(|x| Value::Str(x.clone())).collect()),
            Item::Hash(h) => {
                let mut f: Vec<(String, Value)> = h.iter().map(|(a, b)| (a.clone(), Value::Str(b.clone()))).collect();
                f.sort_by(|a, b| a.0.cmp(&b.0));
                Value::Obj(f)
            }
        };
        Value::Obj(vec![
            ("key".into(), Value::Str(k.to_string())),
            ("type".into(), Value::Str(e.item.kind().into())),
            ("value".into(), v),
            ("expires_ms".into(), e.expires_ms.map(|x| Value::Num(x as f64)).unwrap_or(Value::Null)),
        ])
    }

    /// Write the keys changed since the last save into the durable database (collection `_kv`),
    /// all in one atomic batch. Returns how many keys are live.
    pub fn save_to(&mut self, db: &mut Db) -> io::Result<usize> {
        let now = now_ms();
        self.map.retain(|_, e| !e.expires_ms.is_some_and(|x| x <= now));
        let coll = || KV_COLL.to_string();
        let mut writes = Vec::new();
        // Saved copies of keys that are gone (deleted, expired, flushed).
        let gone: Vec<String> = self.doc_ids.keys().filter(|k| !self.map.contains_key(*k)).cloned().collect();
        for k in &gone {
            let id = self.doc_ids[k];
            if db.exists(KV_COLL, id) {
                writes.push(Write::Delete { coll: coll(), id });
            }
        }
        for &id in &self.orphans {
            if db.exists(KV_COLL, id) {
                writes.push(Write::Delete { coll: coll(), id });
            }
        }
        let changed: Vec<String> = if self.all_dirty { self.map.keys().cloned().collect() } else { self.dirty.iter().filter(|k| self.map.contains_key(*k)).cloned().collect() };
        let mut new_ids: Vec<(String, usize)> = Vec::new(); // key -> position of its insert
        for k in changed {
            let doc = self.saved_form(&k);
            match self.doc_ids.get(&k) {
                Some(&id) if db.exists(KV_COLL, id) => writes.push(Write::Update { coll: coll(), id, doc }),
                _ => {
                    new_ids.push((k, writes.len()));
                    writes.push(Write::Insert { coll: coll(), doc });
                }
            }
        }
        let ids = db.write_batch(writes)?;
        for k in gone {
            self.doc_ids.remove(&k);
        }
        for (k, i) in new_ids {
            if let Some(Some(id)) = ids.get(i) {
                self.doc_ids.insert(k, *id);
            }
        }
        self.orphans.clear();
        self.dirty.clear();
        self.all_dirty = false;
        Ok(self.map.len())
    }

    /// Load keys saved by `save_to` (expired ones are skipped, and removed at the next save).
    pub fn load_from(&mut self, db: &Db) -> io::Result<usize> {
        let now = now_ms();
        let mut n = 0;
        for (id, d) in db.find(KV_COLL, &[], usize::MAX)? {
            let (Some(Value::Str(k)), Some(Value::Str(t)), Some(v)) = (d.get("key"), d.get("type"), d.get("value")) else { continue };
            if let Some(old) = self.doc_ids.insert(k.clone(), id) {
                self.orphans.push(old); // an older copy of the same key
            }
            let expires_ms = d.get("expires_ms").and_then(|x| x.as_f64()).map(|x| x as u64);
            if expires_ms.is_some_and(|x| x <= now) {
                self.map.remove(k);
                continue;
            }
            let item = match (t.as_str(), v) {
                ("string", Value::Str(s)) => Item::Str(s.clone()),
                ("list", Value::Arr(a)) => Item::List(a.iter().filter_map(|x| if let Value::Str(s) = x { Some(s.clone()) } else { None }).collect()),
                ("hash", Value::Obj(o)) => Item::Hash(o.iter().filter_map(|(a, b)| if let Value::Str(s) = b { Some((a.clone(), s.clone())) } else { None }).collect()),
                _ => continue,
            };
            self.map.insert(k.clone(), Entry { item, expires_ms });
            n += 1;
        }
        Ok(n)
    }
}

/// A RAM cache for hot documents in front of the disk: two generations give near-LRU
/// behaviour with O(1) work (a hit in the old generation is promoted; when the new one
/// fills, the old one is dropped).
pub struct DocCache {
    cap: usize,
    young: HashMap<(String, u64), Value>,
    old: HashMap<(String, u64), Value>,
    pub hits: u64,
    pub misses: u64,
}

impl DocCache {
    pub fn new(cap: usize) -> DocCache {
        DocCache { cap: cap.max(2), young: HashMap::new(), old: HashMap::new(), hits: 0, misses: 0 }
    }

    pub fn get(&mut self, coll: &str, id: u64) -> Option<Value> {
        let k = (coll.to_string(), id);
        if let Some(v) = self.young.get(&k) {
            self.hits += 1;
            return Some(v.clone());
        }
        if let Some(v) = self.old.remove(&k) {
            self.hits += 1;
            self.put_key(k, v.clone());
            return Some(v);
        }
        self.misses += 1;
        None
    }

    fn put_key(&mut self, k: (String, u64), v: Value) {
        if self.young.len() >= self.cap / 2 {
            self.old = std::mem::take(&mut self.young);
        }
        self.young.insert(k, v);
    }

    pub fn put(&mut self, coll: &str, id: u64, v: Value) {
        self.put_key((coll.to_string(), id), v);
    }

    pub fn invalidate(&mut self, coll: &str, id: u64) {
        let k = (coll.to_string(), id);
        self.young.remove(&k);
        self.old.remove(&k);
    }

    pub fn clear(&mut self) {
        self.young.clear();
        self.old.clear();
    }

    pub fn len(&self) -> usize {
        self.young.len() + self.old.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_counters_expiry() {
        let mut kv = Kv::default();
        kv.set("a", "1", None);
        assert_eq!(kv.incr_by("a", 5), Ok(6));
        assert_eq!(kv.get("a"), Ok(Some("6".into())));
        kv.set("t", "x", Some(0));
        assert_eq!(kv.get("t"), Ok(None), "expired at once");
        kv.set("u", "y", Some(60_000));
        assert!(kv.ttl_ms("u") > 50_000);
        assert!(kv.persist("u"));
        assert_eq!(kv.ttl_ms("u"), -1);
        assert_eq!(kv.ttl_ms("nope"), -2);
        assert_eq!(kv.keys("*"), vec!["a".to_string(), "u".to_string()]);
    }

    #[test]
    fn lists_and_hashes() {
        let mut kv = Kv::default();
        let v = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(kv.push("l", &v(&["a", "b"]), false), Ok(2));
        assert_eq!(kv.push("l", &v(&["z"]), true), Ok(3));
        assert_eq!(kv.range("l", 0, -1), Ok(v(&["z", "a", "b"])));
        assert_eq!(kv.range("l", 1, 1), Ok(v(&["a"])));
        assert_eq!(kv.pop("l", false), Ok(Some("b".into())));
        assert_eq!(kv.get("l"), Err(KvError::WrongType));
        assert_eq!(kv.hset("h", &[("f".into(), "1".into()), ("g".into(), "2".into())]), Ok(2));
        assert_eq!(kv.hget("h", "g"), Ok(Some("2".into())));
        assert_eq!(kv.hdel("h", &v(&["f", "g"])), Ok(2));
        assert!(!kv.exists("h"));
    }

    #[test]
    fn saves_only_changes_atomically_and_reloads() {
        let dir = std::env::temp_dir().join(format!("strata-kv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut db = Db::open(&dir).unwrap();
        let mut kv = Kv::default();
        for i in 0..50 {
            kv.set(&format!("k{i}"), "v", None);
        }
        kv.push("list", &["a".into()], false).unwrap();
        kv.save_to(&mut db).unwrap();
        let seq = db.seq();
        kv.set("k3", "changed", None);
        kv.del("k4");
        kv.save_to(&mut db).unwrap();
        assert!(db.seq() - seq <= 2, "one update and one delete, not a rewrite of every key");
        kv.save_to(&mut db).unwrap();
        drop(db);
        let db = Db::open(&dir).unwrap();
        let mut back = Kv::default();
        assert_eq!(back.load_from(&db).unwrap(), 50);
        assert_eq!(back.get("k3"), Ok(Some("changed".into())));
        assert_eq!(back.get("k4"), Ok(None));
        assert_eq!(back.range("list", 0, -1), Ok(vec!["a".to_string()]));
        drop(db);
        let mut db = Db::open(&dir).unwrap();
        back.flush();
        back.set("only", "1", None);
        back.save_to(&mut db).unwrap();
        let mut again = Kv::default();
        assert_eq!(again.load_from(&db).unwrap(), 1);
        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn globbing() {
        assert!(glob("user:*", "user:42"));
        assert!(glob("u?er:*:x", "user:1:x"));
        assert!(!glob("user:*", "session:1"));
    }

    #[test]
    fn doc_cache_promotes_and_evicts() {
        let mut c = DocCache::new(4);
        for i in 0..2 {
            c.put("c", i, Value::Num(i as f64));
        }
        c.put("c", 2, Value::Num(2.0)); // young was full: 0,1 move to old
        assert_eq!(c.get("c", 0), Some(Value::Num(0.0))); // promoted
        c.put("c", 3, Value::Num(3.0)); // rotation drops 1
        assert_eq!(c.get("c", 1), None);
        c.invalidate("c", 0);
        assert_eq!(c.get("c", 0), None);
    }
}
