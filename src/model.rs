//! Built-in sentence embedding model, run by Strata itself: no Python, no Ollama, no ML library.
//!
//! Model: Creative4AI MiniLang, our own small encoder (4 layers, 256-d, 16k-piece vocabulary),
//! trained from scratch by `training/train_creative4ai_minilang.py`: texts with similar meaning get
//! similar vectors. The weights ship separately as one `.smod` file (f16, ~15 MB).
//!
//! Everything here is written from scratch: the WordPiece tokenizer (uncased, accents folded),
//! the transformer forward pass (embeddings, self-attention, GELU feed-forward, LayerNorm), mean
//! pooling and L2 normalisation. Checked against the PyTorch reference in tests.
//!
//! File: `b"STRATAM1" | u32 header length | header JSON (name, config, vocab, tensor list) |
//! tensors as little-endian f16, in header order`. Every tensor's shape is checked on load, so a
//! damaged or mismatched file is refused with an error instead of failing later.

use crate::crc::crc32;
use crate::json::Value;
use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

/// The file name Strata looks for.
pub const MODEL_FILE: &str = "creative4ai-minilang.smod";
/// Long texts are embedded as overlapping windows of the model's length; at most this many.
pub const MAX_WINDOWS: usize = 64;

struct Lin {
    w: Vec<f32>,
    b: Vec<f32>,
    din: usize,
    dout: usize,
}

struct Norm {
    g: Vec<f32>,
    b: Vec<f32>,
}

struct Layer {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    ln1: Norm,
    up: Lin,
    down: Lin,
    ln2: Norm,
}

pub struct Model {
    pub name: String,
    pub dim: usize,
    /// Identifies the weights, vocabulary and settings (not the name or licence text): an index
    /// built with other weights is rebuilt rather than mixed with new vectors.
    pub fingerprint: u64,
    /// Similarity below which a hit means nothing, measured for these weights by
    /// `training/calibrate_floor.py` and stored in the header. None for an uncalibrated file.
    pub min_similarity: Option<f32>,
    heads: usize,
    eps: f32,
    max_tokens: usize,
    vocab: HashMap<String, u32>,
    cls: u32,
    sep: u32,
    unk: u32,
    word: Vec<f32>,
    pos: Vec<f32>,
    typ: Vec<f32>,
    ln0: Norm,
    layers: Vec<Layer>,
}

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: normalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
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
    s
}

/// erf with max error 1.5e-7 (Abramowitz & Stegun 7.1.26).
fn erf(x: f32) -> f32 {
    let x64 = x as f64;
    let t = 1.0 / (1.0 + 0.3275911 * x64.abs());
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x64 * x64).exp();
    (if x64 >= 0.0 { y } else { -y }) as f32
}

fn is_punct(c: char) -> bool {
    let u = c as u32;
    (33..=47).contains(&u) || (58..=64).contains(&u) || (91..=96).contains(&u) || (123..=126).contains(&u)
        || (0x2000..=0x206F).contains(&u) || (0x3000..=0x303F).contains(&u) || (0xFF01..=0xFF0F).contains(&u)
        || matches!(c, '¡' | '§' | '«' | '¶' | '·' | '»' | '¿')
}

fn is_cjk(c: char) -> bool {
    let u = c as u32;
    (0x4E00..=0x9FFF).contains(&u) || (0x3400..=0x4DBF).contains(&u) || (0x20000..=0x2A6DF).contains(&u)
        || (0xF900..=0xFAFF).contains(&u) || (0x2F800..=0x2FA1F).contains(&u)
}

const FOLD_FROM: &str = "àáâãäåāăąçćĉċčďđèéêëēĕėęěĝğġģĥħìíîïĩīĭįıĵķĺļľŀłñńņňòóôõöøōŏőŕŗřśŝşšţťŧùúûüũūŭůűųŵýÿŷźżž";
const FOLD_TO: &str = "aaaaaaaaacccccddeeeeeeeeegggghhiiiiiiiiijklllllnnnnooooooooorrrsssstttuuuuuuuuuuwyyyzzz";

/// Lowercase and remove accents (what BERT-uncased does with NFD + dropping combining marks),
/// for Latin letters; other scripts pass through lowercased. Mirrors the training tokenizer.
fn fold(c: char, out: &mut impl FnMut(char)) {
    if c.is_ascii() {
        out(c.to_ascii_lowercase());
        return;
    }
    for l in c.to_lowercase() {
        if (0x0300..=0x036F).contains(&(l as u32)) {
            continue; // combining accent
        }
        match FOLD_FROM.chars().position(|f| f == l) {
            Some(i) => out(FOLD_TO.chars().nth(i).unwrap_or(l)),
            None => out(l),
        }
    }
}

impl Model {
    pub fn load(path: &Path) -> io::Result<Model> {
        Model::from_bytes(&std::fs::read(path)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> io::Result<Model> {
        if bytes.len() < 12 || &bytes[..8] != b"STRATAM1" {
            return Err(bad("not a Strata model file"));
        }
        let hl = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let header = bytes.get(12..12 + hl).ok_or_else(|| bad("model file is truncated (header)"))?;
        let header = std::str::from_utf8(header).map_err(|_| bad("model header is not UTF-8"))?;
        let h = Value::parse(header).map_err(|e| bad(format!("bad model header: {e:?}")))?;
        let num = |p: &str| -> io::Result<f64> {
            h.get_path(p).and_then(|v| v.as_f64()).filter(|x| x.is_finite()).ok_or_else(|| bad(format!("model header lacks {p}")))
        };
        let int = |p: &str| -> io::Result<usize> {
            let x = num(p)?;
            if x < 0.0 || x.fract() != 0.0 || x > 1e9 {
                return Err(bad(format!("model header: {p} must be a whole number")));
            }
            Ok(x as usize)
        };
        let (hidden, n_layers, heads, inter, max_tokens) = (int("config.hidden")?, int("config.layers")?, int("config.heads")?, int("config.intermediate")?, int("config.max_tokens")?);
        let eps = num("config.eps")? as f32;
        if hidden == 0 || heads == 0 || hidden % heads != 0 {
            return Err(bad("model config: hidden must be a positive multiple of heads"));
        }
        if n_layers == 0 || n_layers > 64 || inter == 0 || max_tokens < 3 || eps.is_nan() || eps <= 0.0 {
            return Err(bad("model config is out of range"));
        }
        let Some(Value::Arr(vl)) = h.get("vocab") else { return Err(bad("model header lacks vocab")) };
        let mut vocab = HashMap::with_capacity(vl.len());
        for (i, w) in vl.iter().enumerate() {
            let Value::Str(w) = w else { return Err(bad("model vocab entries must be text")) };
            vocab.insert(w.clone(), i as u32);
        }
        let id = |w: &str| vocab.get(w).copied().ok_or_else(|| bad(format!("model vocab lacks {w}")));
        let (cls, sep, unk) = (id("[CLS]")?, id("[SEP]")?, id("[UNK]")?);

        let Some(Value::Arr(list)) = h.get("tensors") else { return Err(bad("model header lacks tensors")) };
        let mut t: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let data_start = 12 + hl;
        let mut pos = data_start;
        for e in list {
            let (Some(Value::Str(name)), Some(Value::Arr(shape))) = (e.get_path("[0]"), e.get_path("[1]")) else {
                return Err(bad("bad tensor entry in model header"));
            };
            let mut dims = Vec::with_capacity(shape.len());
            for x in shape {
                let x = x.as_f64().filter(|x| *x >= 0.0 && x.fract() == 0.0 && *x <= 1e9).ok_or_else(|| bad(format!("bad shape for tensor {name}")))?;
                dims.push(x as usize);
            }
            let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| bad(format!("tensor {name} is too large")))?;
            let end = n.checked_mul(2).and_then(|b| pos.checked_add(b)).ok_or_else(|| bad(format!("tensor {name} is too large")))?;
            let raw = bytes.get(pos..end).ok_or_else(|| bad("model file is truncated (tensors)"))?;
            let data: Vec<f32> = raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            if data.iter().any(|x| !x.is_finite()) {
                return Err(bad(format!("tensor {name} holds values that are not finite numbers")));
            }
            pos = end;
            t.insert(name.clone(), (dims, data));
        }
        let meta = format!("{hidden}/{n_layers}/{heads}/{inter}/{max_tokens}/{eps}/{}", h.get("vocab").map(|v| v.to_json()).unwrap_or_default());
        let fingerprint = ((crc32(&bytes[data_start..pos]) as u64) << 32) | crc32(meta.as_bytes()) as u64;

        type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;
        fn take(t: &mut Tensors, name: &str, want: &[usize]) -> io::Result<Vec<f32>> {
            let (shape, data) = t.remove(name).ok_or_else(|| bad(format!("model lacks tensor {name}")))?;
            if shape != want {
                return Err(bad(format!("tensor {name} has shape {shape:?}, expected {want:?}")));
            }
            Ok(data)
        }
        fn rows(t: &mut Tensors, name: &str, min_rows: usize, hidden: usize) -> io::Result<Vec<f32>> {
            let (shape, data) = t.remove(name).ok_or_else(|| bad(format!("model lacks tensor {name}")))?;
            if shape.len() != 2 || shape[1] != hidden || shape[0] < min_rows {
                return Err(bad(format!("tensor {name} has shape {shape:?}, expected [>= {min_rows}, {hidden}]")));
            }
            Ok(data)
        }
        fn lin(t: &mut Tensors, p: &str, name: &str, dout: usize, din: usize) -> io::Result<Lin> {
            Ok(Lin { w: take(t, &format!("{p}.{name}.weight"), &[dout, din])?, b: take(t, &format!("{p}.{name}.bias"), &[dout])?, din, dout })
        }
        fn norm(t: &mut Tensors, name: &str, d: usize) -> io::Result<Norm> {
            Ok(Norm { g: take(t, &format!("{name}.weight"), &[d])?, b: take(t, &format!("{name}.bias"), &[d])? })
        }
        let word = rows(&mut t, "embeddings.word_embeddings.weight", vl.len().max(1), hidden)?;
        let pos_e = rows(&mut t, "embeddings.position_embeddings.weight", max_tokens, hidden)?;
        let typ = rows(&mut t, "embeddings.token_type_embeddings.weight", 1, hidden)?[..hidden].to_vec();
        let ln0 = norm(&mut t, "embeddings.LayerNorm", hidden)?;
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = format!("encoder.layer.{l}");
            layers.push(Layer {
                q: lin(&mut t, &p, "attention.self.query", hidden, hidden)?,
                k: lin(&mut t, &p, "attention.self.key", hidden, hidden)?,
                v: lin(&mut t, &p, "attention.self.value", hidden, hidden)?,
                o: lin(&mut t, &p, "attention.output.dense", hidden, hidden)?,
                ln1: norm(&mut t, &format!("{p}.attention.output.LayerNorm"), hidden)?,
                up: lin(&mut t, &p, "intermediate.dense", inter, hidden)?,
                down: lin(&mut t, &p, "output.dense", hidden, inter)?,
                ln2: norm(&mut t, &format!("{p}.output.LayerNorm"), hidden)?,
            });
        }
        Ok(Model {
            name: match h.get("name") {
                Some(Value::Str(s)) => s.clone(),
                _ => "model".into(),
            },
            dim: hidden,
            fingerprint,
            min_similarity: h.get("min_similarity").and_then(|v| v.as_f64()).filter(|x| x.is_finite() && (-1.0..1.0).contains(x)).map(|x| x as f32),
            heads,
            eps,
            max_tokens,
            vocab,
            cls,
            sep,
            unk,
            word,
            pos: pos_e,
            typ,
            ln0,
            layers,
        })
    }

    /// Word pieces of `text` (no [CLS]/[SEP]), stopping after `limit` pieces: a huge text costs
    /// only as much as the part that is used.
    fn pieces(&self, text: &str, limit: usize) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut word = String::new();
        let mut cand = String::new();
        let mut done = false;
        let mut flush = |word: &mut String, ids: &mut Vec<u32>, done: &mut bool| {
            if word.is_empty() {
                return;
            }
            if ids.len() >= limit {
                *done = true;
            } else {
                self.word_pieces(word, ids, limit, &mut cand);
            }
            word.clear();
        };
        for c in text.chars() {
            if done {
                break;
            }
            if c == '\0' || c == '\u{fffd}' || (c.is_control() && !c.is_whitespace()) {
                continue;
            }
            let mut emit = |e: char| {
                if e.is_whitespace() {
                    flush(&mut word, &mut ids, &mut done);
                } else if is_punct(e) {
                    flush(&mut word, &mut ids, &mut done);
                    word.push(e);
                    flush(&mut word, &mut ids, &mut done);
                } else {
                    word.push(e);
                }
            };
            if is_cjk(c) {
                emit(' ');
                emit(c);
                emit(' ');
            } else {
                fold(c, &mut emit);
            }
        }
        flush(&mut word, &mut ids, &mut done);
        ids
    }

    /// Greedy longest-match WordPiece for one word; [UNK] when it cannot be split.
    fn word_pieces(&self, w: &str, out: &mut Vec<u32>, limit: usize, cand: &mut String) {
        let chars: Vec<char> = w.chars().collect();
        if chars.len() > 100 {
            out.push(self.unk);
            return;
        }
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                cand.clear();
                if start > 0 {
                    cand.push_str("##");
                }
                cand.extend(&chars[start..end]);
                if let Some(&id) = self.vocab.get(cand.as_str()) {
                    found = Some(id);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(id) => {
                    pieces.push(id);
                    start = end;
                }
                None => {
                    out.push(self.unk);
                    return;
                }
            }
        }
        for p in pieces {
            if out.len() >= limit {
                break;
            }
            out.push(p);
        }
    }

    /// BERT-uncased tokenisation: [CLS] word pieces [SEP], truncated to the model's limit.
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        let mut ids = vec![self.cls];
        ids.extend(self.pieces(text, self.max_tokens - 2));
        ids.push(self.sep);
        ids
    }

    /// A long text as overlapping windows of the model's length (each [CLS] ... [SEP]); the first
    /// window is exactly `tokenize(text)`. At most `MAX_WINDOWS` windows.
    pub fn windows(&self, text: &str) -> Vec<Vec<u32>> {
        let w = self.max_tokens - 2;
        let stride = (w * 3 / 4).max(1);
        let all = self.pieces(text, w + (MAX_WINDOWS - 1) * stride);
        let mut out = Vec::new();
        let mut s = 0;
        loop {
            let e = (s + w).min(all.len());
            let mut ids = Vec::with_capacity(e - s + 2);
            ids.push(self.cls);
            ids.extend_from_slice(&all[s..e]);
            ids.push(self.sep);
            out.push(ids);
            if e >= all.len() {
                return out;
            }
            s += stride;
        }
    }

    /// Embed one text (its first window): a unit-length vector of `dim` numbers.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        self.embed_ids(&self.tokenize(text))
    }

    /// Embed token ids from `tokenize` / `windows`.
    pub fn embed_ids(&self, ids: &[u32]) -> Vec<f32> {
        let n = ids.len().min(self.max_tokens);
        let d = self.dim;
        let rows = self.word.len() / d;
        let mut x = vec![0.0f32; n * d];
        for (i, &id) in ids[..n].iter().enumerate() {
            let id = (id as usize).min(rows - 1);
            let row = &mut x[i * d..(i + 1) * d];
            for j in 0..d {
                row[j] = self.word[id * d + j] + self.pos[i * d + j] + self.typ[j];
            }
        }
        layer_norm(&mut x, d, &self.ln0, self.eps);
        let hd = d / self.heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut sc = vec![0.0f32; n];
        for l in &self.layers {
            let q = linear(&l.q, &x, n);
            let k = linear(&l.k, &x, n);
            let v = linear(&l.v, &x, n);
            let mut ctx = vec![0.0f32; n * d];
            for h in 0..self.heads {
                let o = h * hd;
                for i in 0..n {
                    let qi = &q[i * d + o..i * d + o + hd];
                    let mut max = f32::MIN;
                    for j in 0..n {
                        sc[j] = dot(qi, &k[j * d + o..j * d + o + hd]) * scale;
                        max = max.max(sc[j]);
                    }
                    let mut sum = 0.0;
                    for s in sc.iter_mut() {
                        *s = (*s - max).exp();
                        sum += *s;
                    }
                    let out = &mut ctx[i * d + o..i * d + o + hd];
                    for j in 0..n {
                        let wgt = sc[j] / sum;
                        let vj = &v[j * d + o..j * d + o + hd];
                        for c in 0..hd {
                            out[c] += wgt * vj[c];
                        }
                    }
                }
            }
            let mut a = linear(&l.o, &ctx, n);
            for (ai, xi) in a.iter_mut().zip(&x) {
                *ai += xi;
            }
            layer_norm(&mut a, d, &l.ln1, self.eps);
            let mut f = linear(&l.up, &a, n);
            for v in f.iter_mut() {
                *v = 0.5 * *v * (1.0 + erf(*v * std::f32::consts::FRAC_1_SQRT_2));
            }
            let mut o = linear(&l.down, &f, n);
            for (oi, ai) in o.iter_mut().zip(&a) {
                *oi += ai;
            }
            layer_norm(&mut o, d, &l.ln2, self.eps);
            x = o;
        }
        let mut e = vec![0.0f32; d];
        for row in x.chunks_exact(d) {
            for j in 0..d {
                e[j] += row[j];
            }
        }
        let norm = e.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            e.iter_mut().for_each(|v| *v /= norm);
        }
        e
    }

    /// Embed many texts (first window of each) using every CPU core.
    pub fn embed_many(&self, texts: &[String]) -> Vec<Vec<f32>> {
        let ids: Vec<Vec<u32>> = texts.iter().map(|t| self.tokenize(t)).collect();
        self.embed_ids_many(&ids)
    }

    /// Embed many token sequences using every CPU core.
    pub fn embed_ids_many(&self, seqs: &[Vec<u32>]) -> Vec<Vec<f32>> {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(seqs.len().max(1));
        if threads <= 1 {
            return seqs.iter().map(|s| self.embed_ids(s)).collect();
        }
        let chunk = seqs.len().div_ceil(threads);
        std::thread::scope(|s| {
            let hs: Vec<_> = seqs.chunks(chunk).map(|c| s.spawn(move || c.iter().map(|x| self.embed_ids(x)).collect::<Vec<_>>())).collect();
            hs.into_iter().flat_map(|h| h.join().expect("embedding thread panicked")).collect()
        })
    }
}

fn linear(l: &Lin, x: &[f32], n: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n * l.dout];
    for r in 0..n {
        let xr = &x[r * l.din..(r + 1) * l.din];
        let yr = &mut y[r * l.dout..(r + 1) * l.dout];
        for o in 0..l.dout {
            yr[o] = l.b[o] + dot(xr, &l.w[o * l.din..(o + 1) * l.din]);
        }
    }
    y
}

fn layer_norm(x: &mut [f32], d: usize, n: &Norm, eps: f32) {
    for row in x.chunks_exact_mut(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..d {
            row[i] = (row[i] - mean) * inv * n.g[i] + n.b[i];
        }
    }
}

/// What `find_model_file` found.
pub enum ModelSource {
    File(PathBuf),
    /// STRATA_MODEL is "none" (or off / 0 / false).
    Off,
    NotFound,
    /// STRATA_MODEL names a path that holds no model file.
    Missing(String),
}

/// Where Strata looks for the built-in model, in order:
///   * `$STRATA_MODEL`: a `.smod` file, or a folder holding `creative4ai-minilang.smod`
///     ("none" turns the model off; empty means unset)
///   * the running program's folder, its `models/` subfolder, and `../../models` (for builds in
///     `target/release`)
///   * `~/.strata/models/`
///   * `./models/`
pub fn find_model_file() -> ModelSource {
    if let Ok(v) = std::env::var("STRATA_MODEL") {
        let v = v.trim();
        if !v.is_empty() {
            if ["none", "off", "0", "false"].contains(&v.to_ascii_lowercase().as_str()) {
                return ModelSource::Off;
            }
            let p = PathBuf::from(v);
            if p.is_file() {
                return ModelSource::File(p);
            }
            if p.join(MODEL_FILE).is_file() {
                return ModelSource::File(p.join(MODEL_FILE));
            }
            return ModelSource::Missing(format!("STRATA_MODEL is {v}, but no model file is there"));
        }
    }
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            dirs.push(d.to_path_buf());
            dirs.push(d.join("models"));
            if let Some(dd) = d.parent().and_then(|p| p.parent()) {
                dirs.push(dd.join("models"));
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        dirs.push(PathBuf::from(home).join(".strata").join("models"));
    }
    dirs.push(PathBuf::from("models"));
    match dirs.into_iter().map(|d| d.join(MODEL_FILE)).find(|p| p.is_file()) {
        Some(p) => ModelSource::File(p),
        None => ModelSource::NotFound,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }

    #[test]
    fn accent_table_lines_up() {
        assert_eq!(FOLD_FROM.chars().count(), FOLD_TO.chars().count());
        let f = |s: &str| {
            let mut o = String::new();
            for c in s.chars() {
                fold(c, &mut |x| o.push(x));
            }
            o
        };
        assert_eq!(f("Crème Niño più Łódź Škoda ŧ ÿ ž"), "creme nino piu lodz skoda t y z");
    }

    /// A tiny random model in the .smod format, built here (no file needed).
    fn tiny(edit: impl Fn(&mut String)) -> Vec<u8> {
        let (d, inter, layers, maxt) = (8usize, 16usize, 1usize, 6usize);
        let vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b", "##b", "ab", "."];
        let mut tensors: Vec<(String, Vec<usize>)> = vec![
            ("embeddings.word_embeddings.weight".into(), vec![vocab.len(), d]),
            ("embeddings.position_embeddings.weight".into(), vec![maxt, d]),
            ("embeddings.token_type_embeddings.weight".into(), vec![1, d]),
            ("embeddings.LayerNorm.weight".into(), vec![d]),
            ("embeddings.LayerNorm.bias".into(), vec![d]),
        ];
        for l in 0..layers {
            let p = format!("encoder.layer.{l}");
            for (n, o, i) in [("attention.self.query", d, d), ("attention.self.key", d, d), ("attention.self.value", d, d), ("attention.output.dense", d, d), ("intermediate.dense", inter, d), ("output.dense", d, inter)] {
                tensors.push((format!("{p}.{n}.weight"), vec![o, i]));
                tensors.push((format!("{p}.{n}.bias"), vec![o]));
            }
            for n in ["attention.output.LayerNorm", "output.LayerNorm"] {
                tensors.push((format!("{p}.{n}.weight"), vec![d]));
                tensors.push((format!("{p}.{n}.bias"), vec![d]));
            }
        }
        let tl: Vec<String> = tensors.iter().map(|(n, s)| format!("[\"{n}\",{:?}]", s)).collect();
        let vl: Vec<String> = vocab.iter().map(|v| format!("\"{v}\"")).collect();
        let mut header = format!(
            "{{\"name\":\"tiny\",\"config\":{{\"hidden\":{d},\"layers\":{layers},\"heads\":2,\"intermediate\":{inter},\"max_tokens\":{maxt},\"eps\":1e-12}},\"vocab\":[{}],\"tensors\":[{}]}}",
            vl.join(","),
            tl.join(",")
        );
        edit(&mut header);
        let mut b = b"STRATAM1".to_vec();
        b.extend_from_slice(&(header.len() as u32).to_le_bytes());
        b.extend_from_slice(header.as_bytes());
        let mut seed = 7u32;
        for (_, s) in &tensors {
            for _ in 0..s.iter().product::<usize>() {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let x = ((seed >> 16) as f32 / 65536.0 - 0.5) * 0.2;
                // f32 -> f16 for small normal numbers (enough for a test model)
                let bits = x.to_bits();
                let sign = ((bits >> 16) & 0x8000) as u16;
                let e = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                let h = if e <= 0 { sign } else { sign | ((e as u16) << 10) | ((bits >> 13) & 0x3ff) as u16 };
                b.extend_from_slice(&h.to_le_bytes());
            }
        }
        b
    }

    #[test]
    fn tiny_model_loads_embeds_and_windows() {
        let m = Model::from_bytes(&tiny(|_| {})).unwrap();
        let e = m.embed("ab b. a");
        assert_eq!(e.len(), 8);
        assert!((e.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-4);
        assert_eq!(m.tokenize("ab"), vec![2, 8, 3]);
        assert_eq!(m.tokenize("abb"), vec![2, 8, 7, 3]);
        assert_eq!(m.tokenize("xyz"), vec![2, 1, 3]);
        // 4 content tokens per window (max_tokens 6), stride 3
        let w = m.windows("a b a b a b a");
        assert_eq!(w[0], m.tokenize("a b a b a b a"));
        assert_eq!(w.len(), 2);
        assert_eq!(w[1], vec![2, 6, 5, 6, 5, 3]);
        assert_eq!(m.embed_ids_many(&w).len(), 2);
    }

    #[test]
    fn damaged_or_mismatched_models_are_refused() {
        assert!(Model::from_bytes(&tiny(|h| *h = h.replace("\"heads\":2", "\"heads\":0"))).is_err());
        assert!(Model::from_bytes(&tiny(|h| *h = h.replace("\"heads\":2", "\"heads\":3"))).is_err());
        assert!(Model::from_bytes(&tiny(|h| *h = h.replace("\"max_tokens\":6", "\"max_tokens\":60"))).is_err());
        assert!(Model::from_bytes(&tiny(|h| *h = h.replace("\"[UNK]\",", ""))).is_err());
        let full = tiny(|_| {});
        assert!(Model::from_bytes(&full[..full.len() - 2]).is_err(), "truncated file");
        let a = Model::from_bytes(&full).unwrap();
        let renamed = Model::from_bytes(&tiny(|h| *h = h.replace("\"name\":\"tiny\"", "\"name\":\"other\""))).unwrap();
        assert_eq!(a.fingerprint, renamed.fingerprint, "the name is not part of the fingerprint");
        let mut changed = full.clone();
        let last = changed.len() - 1;
        changed[last] ^= 0x01;
        assert_ne!(a.fingerprint, Model::from_bytes(&changed).unwrap().fingerprint, "weights are");
    }

    #[test]
    fn matches_training_reference() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        let Some(mp) = ["creative4ai-minilang.smod", "creative4ai-minilang-quick.smod"].iter().map(|f| root.join(f)).find(|p| p.is_file()) else {
            eprintln!("model file not present; skipped");
            return;
        };
        let rp = mp.with_extension("reference.json");
        let Ok(text) = std::fs::read_to_string(&rp) else {
            eprintln!("{} not present; skipped", rp.display());
            return;
        };
        let m = Model::load(&mp).unwrap();
        let Value::Arr(refs) = Value::parse(&text).unwrap() else { panic!("reference file is not a list") };
        for r in refs {
            let Value::Str(text) = r.get("text").unwrap() else { panic!() };
            let want_ids: Vec<u32> = match r.get("ids").unwrap() {
                Value::Arr(a) => a.iter().map(|x| x.as_f64().unwrap() as u32).collect(),
                _ => panic!(),
            };
            assert_eq!(m.tokenize(text), want_ids, "tokens for {text:?}");
            assert_eq!(m.windows(text)[0], want_ids, "first window for {text:?}");
            let want = r.get("embedding").unwrap().as_vector().unwrap();
            let cos = dot(&want, &m.embed(text));
            assert!(cos > 0.999, "cosine {cos} for {text:?}");
        }
    }
}
