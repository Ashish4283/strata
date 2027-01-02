//! HNSW (Hierarchical Navigable Small World) approximate nearest-neighbour index for cosine
//! similarity. Written from scratch (Malkov & Yashunin, 2016): layered proximity graphs,
//! greedy descent through the upper layers, beam search (ef) on the bottom layer, and the
//! neighbour-selection heuristic that keeps links spread out.
//!
//! Deletes and updates mark the old node deleted; it still routes searches but is never
//! returned. `rebuilt` makes a fresh graph without them (the database does this when deleted
//! nodes pile up). The graph lives in RAM and is saved to disk with a label that says which
//! index it belongs to, so the next open loads it instead of rebuilding.

use std::cmp::Ordering;
use std::cell::RefCell;
use std::collections::{BinaryHeap, HashMap};
#[cfg(test)]
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq)]
struct D(f32);
impl Eq for D {}
impl PartialOrd for D {
    fn partial_cmp(&self, o: &D) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for D {
    fn cmp(&self, o: &D) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

struct Node {
    id: u64,
    vec: Vec<f32>, // unit length
    links: Vec<Vec<u32>>, // per layer
    deleted: bool,
}

pub struct Hnsw {
    dim: usize,
    m: usize,
    m0: usize,
    ef_construction: usize,
    ml: f64,
    nodes: Vec<Node>,
    by_id: HashMap<u64, u32>,
    entry: Option<u32>,
    top: usize,
    rng: u64,
    deleted: usize,
    /// The database seq this graph already includes (changes up to it are skipped on replay).
    pub upto_seq: u64,
    /// Which index this graph belongs to (saved with it and checked on load).
    pub label: String,
    /// Changed since it was last saved or loaded.
    pub dirty: bool,
    /// Visit marks for searches: node -> stamp of the search that last saw it.
    visited: RefCell<(Vec<u32>, u32)>,
}

pub fn normalize(v: &[f32]) -> Option<Vec<f32>> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n == 0.0 || !n.is_finite() {
        return None;
    }
    Some(v.iter().map(|x| x / n).collect())
}

#[inline]
fn dist(a: &[f32], b: &[f32]) -> f32 {
    // Eight independent sums let the compiler use SIMD lanes.
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    1.0 - s
}

impl Hnsw {
    pub fn new(m: usize, ef_construction: usize) -> Hnsw {
        let m = m.max(4);
        Hnsw {
            dim: 0,
            m,
            m0: m * 2,
            ef_construction: ef_construction.max(m),
            ml: 1.0 / (m as f64).ln(),
            nodes: Vec::new(),
            by_id: HashMap::new(),
            entry: None,
            top: 0,
            rng: 0x9E37_79B9_7F4A_7C15,
            deleted: 0,
            upto_seq: 0,
            label: String::new(),
            dirty: false,
            visited: RefCell::new((Vec::new(), 0)),
        }
    }

    /// Ids of the live (not deleted) vectors.
    pub fn ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.by_id.keys().copied()
    }

    /// Nodes kept only for routing (deleted or replaced vectors).
    pub fn deleted(&self) -> usize {
        self.deleted
    }

    /// A fresh graph with the same live vectors and settings, without deleted nodes.
    pub fn rebuilt(&self) -> Hnsw {
        let mut h = Hnsw::new(self.m, self.ef_construction);
        h.label = self.label.clone();
        h.upto_seq = self.upto_seq;
        for n in self.nodes.iter().filter(|n| !n.deleted) {
            h.insert(n.id, &n.vec);
        }
        h.dirty = true;
        h
    }

    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    fn rand(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        ((self.rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn remove(&mut self, id: u64) {
        if let Some(n) = self.by_id.remove(&id) {
            self.nodes[n as usize].deleted = true;
            self.deleted += 1;
            self.dirty = true;
        }
    }

    /// Add or replace the vector for `id`. Vectors of another dimension, or all zeros, are ignored.
    pub fn insert(&mut self, id: u64, v: &[f32]) {
        self.remove(id);
        if self.dim == 0 {
            self.dim = v.len();
        }
        if v.len() != self.dim {
            return;
        }
        let Some(v) = normalize(v) else { return };
        self.dirty = true;
        let level = ((-self.rand().ln()) * self.ml).floor() as usize;
        let level = level.min(16);
        let idx = self.nodes.len() as u32;
        self.nodes.push(Node { id, vec: v, links: vec![Vec::new(); level + 1], deleted: false });
        self.by_id.insert(id, idx);

        let Some(mut ep) = self.entry else {
            self.entry = Some(idx);
            self.top = level;
            return;
        };
        let q = self.nodes[idx as usize].vec.clone();
        let mut l = self.top;
        while l > level {
            ep = self.greedy(&q, ep, l);
            l -= 1;
        }
        let mut eps = vec![ep];
        for l in (0..=level.min(self.top)).rev() {
            let cand = self.search_layer(&q, &eps, self.ef_construction, l);
            let max = if l == 0 { self.m0 } else { self.m };
            let chosen = self.select(&cand, self.m);
            self.nodes[idx as usize].links[l] = chosen.clone();
            for &nb in &chosen {
                let nbl = &mut self.nodes[nb as usize].links[l];
                nbl.push(idx);
                if nbl.len() > max {
                    let base = &self.nodes[nb as usize].vec;
                    let mut c: Vec<(f32, u32)> =
                        self.nodes[nb as usize].links[l].iter().map(|&x| (dist(base, &self.nodes[x as usize].vec), x)).collect();
                    c.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let keep = self.select(&c, max);
                    self.nodes[nb as usize].links[l] = keep;
                }
            }
            eps = cand.iter().map(|c| c.1).collect();
        }
        if level > self.top {
            self.top = level;
            self.entry = Some(idx);
        }
    }

    fn greedy(&self, q: &[f32], mut ep: u32, l: usize) -> u32 {
        let mut best = dist(q, &self.nodes[ep as usize].vec);
        loop {
            let mut moved = false;
            for &n in &self.nodes[ep as usize].links[l] {
                let d = dist(q, &self.nodes[n as usize].vec);
                if d < best {
                    best = d;
                    ep = n;
                    moved = true;
                }
            }
            if !moved {
                return ep;
            }
        }
    }

    /// Beam search on one layer; returns up to `ef` (distance, node) pairs, nearest first.
    fn search_layer(&self, q: &[f32], eps: &[u32], ef: usize, l: usize) -> Vec<(f32, u32)> {
        let mut vis = self.visited.borrow_mut();
        let (marks, stamp) = &mut *vis;
        if marks.len() < self.nodes.len() {
            marks.resize(self.nodes.len(), 0);
        }
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            marks.iter_mut().for_each(|m| *m = 0);
            *stamp = 1;
        }
        let stamp = *stamp;
        let mut seen = |n: u32| {
            let m = &mut marks[n as usize];
            if *m == stamp { false } else { *m = stamp; true }
        };
        let mut cand: BinaryHeap<(std::cmp::Reverse<D>, u32)> = BinaryHeap::new();
        let mut best: BinaryHeap<(D, u32)> = BinaryHeap::new();
        for &e in eps {
            if seen(e) {
                let d = dist(q, &self.nodes[e as usize].vec);
                cand.push((std::cmp::Reverse(D(d)), e));
                best.push((D(d), e));
            }
        }
        while best.len() > ef {
            best.pop();
        }
        while let Some((std::cmp::Reverse(D(d)), c)) = cand.pop() {
            if best.len() >= ef && d > best.peek().unwrap().0 .0 {
                break;
            }
            let links = match self.nodes[c as usize].links.get(l) {
                Some(x) => x,
                None => continue,
            };
            for &n in links {
                if !seen(n) {
                    continue;
                }
                let dn = dist(q, &self.nodes[n as usize].vec);
                if best.len() < ef || dn < best.peek().unwrap().0 .0 {
                    cand.push((std::cmp::Reverse(D(dn)), n));
                    best.push((D(dn), n));
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
        }
        let mut out: Vec<(f32, u32)> = best.into_iter().map(|(D(d), n)| (d, n)).collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    /// Neighbour heuristic: take a candidate only if it is closer to the base than to every
    /// neighbour already taken (keeps links pointing in different directions); fill up with
    /// the nearest leftovers.
    fn select(&self, cand: &[(f32, u32)], m: usize) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::with_capacity(m);
        let mut skipped = Vec::new();
        for &(d, c) in cand {
            if out.len() >= m {
                break;
            }
            let cv = &self.nodes[c as usize].vec;
            if out.iter().all(|&o| dist(cv, &self.nodes[o as usize].vec) > d) {
                out.push(c);
            } else {
                skipped.push(c);
            }
        }
        for c in skipped {
            if out.len() >= m {
                break;
            }
            out.push(c);
        }
        out
    }

    /// Up to `k` (id, cosine similarity) pairs, best first. `ef` trades speed for recall.
    /// `keep` filters ids (for metadata filters); deleted nodes are always skipped.
    pub fn search(&self, query: &[f32], k: usize, ef: usize, keep: &dyn Fn(u64) -> bool) -> Vec<(u64, f32)> {
        let Some(mut ep) = self.entry else { return Vec::new() };
        if query.len() != self.dim || k == 0 {
            return Vec::new();
        }
        let Some(q) = normalize(query) else { return Vec::new() };
        for l in (1..=self.top).rev() {
            ep = self.greedy(&q, ep, l);
        }
        let ef = ef.max(k) + self.deleted.min(ef); // room for skipped deleted nodes
        let found = self.search_layer(&q, &[ep], ef, 0);
        found
            .into_iter()
            .filter(|&(_, n)| !self.nodes[n as usize].deleted && keep(self.nodes[n as usize].id))
            .take(k)
            .map(|(d, n)| (self.nodes[n as usize].id, 1.0 - d))
            .collect()
    }
}

impl Hnsw {
    /// Exact search over the vectors held in RAM (no disk reads). Best for small sets.
    pub fn brute(&self, query: &[f32], k: usize, keep: &dyn Fn(u64) -> bool) -> Vec<(u64, f32)> {
        if query.len() != self.dim || k == 0 {
            return Vec::new();
        }
        let Some(q) = normalize(query) else { return Vec::new() };
        let mut sc: Vec<(f32, u64)> = self.nodes.iter().filter(|n| !n.deleted && keep(n.id)).map(|n| (dist(&q, &n.vec), n.id)).collect();
        let k = k.min(sc.len());
        if k == 0 {
            return Vec::new();
        }
        sc.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        sc.truncate(k);
        sc.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        sc.into_iter().map(|(d, id)| (id, 1.0 - d)).collect()
    }
}

const MAGIC: &[u8; 8] = b"STRHNSW2";

struct Rd<'a>(&'a [u8], usize);
impl Rd<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let s = self.0.get(self.1..self.1 + n)?;
        self.1 += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

impl Hnsw {
    /// Serialize the whole graph, with a CRC-32 at the end.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(self.nodes.len() * (self.dim * 4 + 200) + 64 + self.label.len());
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&(self.label.len() as u32).to_le_bytes());
        b.extend_from_slice(self.label.as_bytes());
        for x in [self.dim, self.m, self.ef_construction, self.top, self.deleted, self.nodes.len()] {
            b.extend_from_slice(&(x as u64).to_le_bytes());
        }
        b.extend_from_slice(&self.entry.map(|e| e as u64).unwrap_or(u64::MAX).to_le_bytes());
        b.extend_from_slice(&self.rng.to_le_bytes());
        b.extend_from_slice(&self.upto_seq.to_le_bytes());
        for n in &self.nodes {
            b.extend_from_slice(&n.id.to_le_bytes());
            b.push(n.deleted as u8);
            for x in &n.vec {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b.extend_from_slice(&(n.links.len() as u32).to_le_bytes());
            for l in &n.links {
                b.extend_from_slice(&(l.len() as u32).to_le_bytes());
                for x in l {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        let crc = crate::crc::crc32(&b);
        b.extend_from_slice(&crc.to_le_bytes());
        b
    }

    /// Load a graph written by `to_bytes`; None if the bytes are damaged.
    pub fn from_bytes(bytes: &[u8]) -> Option<Hnsw> {
        if bytes.len() < MAGIC.len() + 4 || &bytes[..8] != MAGIC {
            return None;
        }
        let (body, tail) = bytes.split_at(bytes.len() - 4);
        if crate::crc::crc32(body) != u32::from_le_bytes(tail.try_into().ok()?) {
            return None;
        }
        let mut r = Rd(body, 8);
        let ll = r.u32()? as usize;
        let label = String::from_utf8(r.take(ll)?.to_vec()).ok()?;
        let (dim, m, efc, top, deleted, count) =
            (r.u64()? as usize, r.u64()? as usize, r.u64()? as usize, r.u64()? as usize, r.u64()? as usize, r.u64()? as usize);
        let entry = r.u64()?;
        if m < 4 || m > 1024 || dim > 1 << 20 || count > body.len() {
            return None;
        }
        let mut h = Hnsw::new(m, efc);
        h.label = label;
        h.dim = dim;
        h.top = top;
        h.deleted = deleted;
        h.entry = if entry == u64::MAX { None } else { Some(entry as u32) };
        h.rng = r.u64()?;
        h.upto_seq = r.u64()?;
        h.nodes.reserve(count);
        for i in 0..count {
            let id = r.u64()?;
            let del = r.take(1)?[0] != 0;
            let vec: Vec<f32> = r.take(dim * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let layers = r.u32()? as usize;
            if layers > 17 {
                return None;
            }
            let mut links = Vec::with_capacity(layers);
            for _ in 0..layers {
                let n = r.u32()? as usize;
                let l: Vec<u32> = r.take(n * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                if l.iter().any(|&x| x as usize >= count) {
                    return None;
                }
                links.push(l);
            }
            if !del {
                h.by_id.insert(id, i as u32);
            }
            h.nodes.push(Node { id, vec, links, deleted: del });
        }
        if h.entry.is_some_and(|e| e as usize >= count) {
            return None;
        }
        Some(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    #[test]
    fn high_recall_against_brute_force() {
        let (n, dim) = (3000, 24);
        let mut s = 7u64;
        let data: Vec<Vec<f32>> = (0..n).map(|_| (0..dim).map(|_| rnd(&mut s)).collect()).collect();
        let mut h = Hnsw::new(16, 100);
        for (i, v) in data.iter().enumerate() {
            h.insert(i as u64, v);
        }
        let mut hit = 0;
        let queries = 50;
        for _ in 0..queries {
            let q: Vec<f32> = (0..dim).map(|_| rnd(&mut s)).collect();
            let qn = normalize(&q).unwrap();
            let mut exact: Vec<(u64, f32)> = data.iter().enumerate().map(|(i, v)| (i as u64, 1.0 - dist(&qn, &normalize(v).unwrap()))).collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let truth: HashSet<u64> = exact.iter().take(10).map(|x| x.0).collect();
            hit += h.search(&q, 10, 64, &|_| true).iter().filter(|x| truth.contains(&x.0)).count();
        }
        let recall = hit as f64 / (queries * 10) as f64;
        assert!(recall > 0.9, "recall {recall}");
    }

    #[test]
    fn save_and_load_round_trip() {
        let mut h = Hnsw::new(8, 50);
        for i in 0..200u64 {
            h.insert(i, &[(i as f32).sin(), (i as f32).cos(), 0.5]);
        }
        h.remove(3);
        h.upto_seq = 77;
        h.label = "text\0notes\0body".into();
        let b = h.to_bytes();
        let g = Hnsw::from_bytes(&b).unwrap();
        assert_eq!(g.len(), 199);
        assert_eq!(g.upto_seq, 77);
        assert_eq!(g.label, h.label);
        let r = g.rebuilt();
        assert_eq!((r.len(), r.deleted()), (199, 0));
        assert_eq!(r.search(&[0.3, 0.9, 0.5], 1, 50, &|_| true)[0].0, h.search(&[0.3, 0.9, 0.5], 1, 50, &|_| true)[0].0);
        let q = [0.3, 0.9, 0.5];
        assert_eq!(h.search(&q, 5, 50, &|_| true), g.search(&q, 5, 50, &|_| true));
        let mut bad = b.clone();
        bad[40] ^= 1;
        assert!(Hnsw::from_bytes(&bad).is_none());
    }

    #[test]
    fn deletes_and_updates() {
        let mut h = Hnsw::new(8, 50);
        h.insert(1, &[1.0, 0.0]);
        h.insert(2, &[0.0, 1.0]);
        assert_eq!(h.search(&[1.0, 0.1], 1, 10, &|_| true)[0].0, 1);
        h.remove(1);
        assert_eq!(h.search(&[1.0, 0.1], 1, 10, &|_| true)[0].0, 2);
        h.insert(2, &[1.0, 0.0]);
        assert_eq!(h.len(), 1);
        assert_eq!(h.search(&[1.0, 0.0], 5, 10, &|_| true).len(), 1);
        assert_eq!(h.search(&[1.0, 0.0], 5, 10, &|id| id != 2).len(), 0);
    }
}
