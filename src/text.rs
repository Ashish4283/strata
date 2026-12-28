//! Text for AI: a tokenizer, a BM25 full-text index, a built-in text embedder, and
//! reciprocal-rank fusion for hybrid (keyword + vector) search. All from scratch.
//!
//! The built-in embedder hashes words, word pairs and character trigrams into a fixed-size
//! vector (signed feature hashing). It needs no model and no network, catches spelling
//! variants and shared phrases, but it is lexical: it does not know that "car" and
//! "automobile" mean the same. For meaning, store vectors from a real model in a field
//! and give that field a vector index; hybrid search then fuses BM25 with those.

use std::collections::HashMap;

const STOP: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "he", "her", "his", "i", "if", "in",
    "into", "is", "it", "its", "of", "on", "or", "our", "she", "so", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "was", "we", "were", "what", "when", "which", "who", "will", "with", "you", "your",
];

/// Light English stemming: enough to join plurals and common verb endings.
fn stem(w: &str) -> String {
    let n = w.chars().count();
    for (suf, min) in [("ies", 5), ("ing", 6), ("ed", 5), ("es", 5), ("ly", 5), ("s", 4)] {
        if n >= min && w.ends_with(suf) && !w.ends_with("ss") {
            let base = &w[..w.len() - suf.len()];
            return if suf == "ies" { format!("{base}y") } else { base.to_string() };
        }
    }
    w.to_string()
}

/// Lower-cased, stemmed words without stop words.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .filter(|w| !STOP.contains(&w.as_str()))
        .map(|w| stem(&w))
        .collect()
}

/// Gather the text of a JSON value (strings anywhere inside it).
pub fn text_of(v: &crate::json::Value, out: &mut String) {
    use crate::json::Value;
    match v {
        Value::Str(s) => {
            out.push_str(s);
            out.push(' ');
        }
        Value::Arr(a) => a.iter().for_each(|x| text_of(x, out)),
        Value::Obj(o) => o.iter().for_each(|(_, x)| text_of(x, out)),
        _ => {}
    }
}

#[derive(Default)]
pub struct Bm25 {
    postings: HashMap<String, HashMap<u64, u32>>,
    doc_terms: HashMap<u64, Vec<String>>,
    total_len: u64,
}

impl Bm25 {
    pub fn len(&self) -> usize {
        self.doc_terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.doc_terms.is_empty()
    }

    pub fn remove(&mut self, id: u64) {
        if let Some(terms) = self.doc_terms.remove(&id) {
            self.total_len -= terms.len() as u64;
            for t in terms {
                if let Some(p) = self.postings.get_mut(&t) {
                    p.remove(&id);
                    if p.is_empty() {
                        self.postings.remove(&t);
                    }
                }
            }
        }
    }

    pub fn add(&mut self, id: u64, text: &str) {
        self.remove(id);
        let terms = tokenize(text);
        if terms.is_empty() {
            return;
        }
        for t in &terms {
            *self.postings.entry(t.clone()).or_default().entry(id).or_insert(0) += 1;
        }
        self.total_len += terms.len() as u64;
        self.doc_terms.insert(id, terms);
    }

    /// Up to `k` (id, score), best first.
    pub fn search(&self, query: &str, k: usize) -> Vec<(u64, f32)> {
        let n = self.doc_terms.len() as f32;
        if n == 0.0 || k == 0 {
            return Vec::new();
        }
        let avg = self.total_len as f32 / n;
        let (k1, b) = (1.2f32, 0.75f32);
        let mut q = tokenize(query);
        q.sort();
        q.dedup();
        let mut scores: HashMap<u64, f32> = HashMap::new();
        for t in &q {
            let Some(p) = self.postings.get(t) else { continue };
            let df = p.len() as f32;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            for (&id, &tf) in p {
                let dl = self.doc_terms[&id].len() as f32;
                let tf = tf as f32;
                *scores.entry(id).or_insert(0.0) += idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avg));
            }
        }
        let mut v: Vec<(u64, f32)> = scores.into_iter().collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(k);
        v
    }
}

pub const EMBED_DIM: usize = 256;

fn fnv(s: &str, seed: u64) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ seed;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Built-in text embedding (lexical, model-free). Unit length; all zeros for empty text.
pub fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; EMBED_DIM];
    let words = tokenize(text);
    let mut add = |feat: &str, w: f32| {
        let h = fnv(feat, 0);
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        v[(h % EMBED_DIM as u64) as usize] += sign * w;
    };
    for (i, w) in words.iter().enumerate() {
        add(w, 1.0);
        if let Some(n) = words.get(i + 1) {
            add(&format!("{w} {n}"), 0.7);
        }
        let padded: Vec<char> = format!("#{w}#").chars().collect();
        for t in padded.windows(3) {
            add(&t.iter().collect::<String>(), 0.3);
        }
    }
    // Damp very frequent features, then normalize.
    for x in v.iter_mut() {
        *x = x.signum() * (1.0 + x.abs()).ln();
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

/// Reciprocal-rank fusion of several ranked lists: score = Σ 1 / (60 + rank).
pub fn rrf(lists: &[Vec<u64>], k: usize) -> Vec<(u64, f32)> {
    let mut s: HashMap<u64, f32> = HashMap::new();
    for l in lists {
        for (r, id) in l.iter().enumerate() {
            *s.entry(*id).or_insert(0.0) += 1.0 / (60.0 + r as f32 + 1.0);
        }
    }
    let mut v: Vec<(u64, f32)> = s.into_iter().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(k);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_stems_and_drops_stop_words() {
        assert_eq!(tokenize("The Agents were planning tasks!"), vec!["agent", "plann", "task"]);
    }

    #[test]
    fn bm25_ranks_and_forgets() {
        let mut b = Bm25::default();
        b.add(1, "rust database engine");
        b.add(2, "cooking pasta recipes");
        b.add(3, "a database for AI agents, written in rust");
        let r = b.search("rust databases", 3);
        assert_eq!(r.len(), 2);
        assert!(r.iter().all(|x| x.0 != 2));
        b.remove(1);
        assert_eq!(b.search("rust", 5).iter().map(|x| x.0).collect::<Vec<_>>(), vec![3]);
        b.add(3, "pasta");
        assert!(b.search("rust", 5).is_empty());
    }

    #[test]
    fn embedder_prefers_shared_words() {
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        let q = embed("refund policy for annual plans");
        let near = embed("our refund policy on annual subscription plans");
        let far = embed("kubernetes pod scheduling");
        assert!(dot(&q, &near) > dot(&q, &far) + 0.2);
        assert!((dot(&q, &q) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn rrf_rewards_agreement() {
        let r = rrf(&[vec![1, 2, 3], vec![3, 1, 4]], 3);
        assert_eq!(r[0].0, 1);
        assert_eq!(r[1].0, 3);
    }
}
