//! Built-in sentence embedding model, run by Strata itself: no Python, no Ollama, no ML library.
//!
//! Model: Creative4AI MiniLang, our own small encoder (4 layers, 256-d, 16k-piece vocabulary),
//! trained from scratch by `training/train_creative4ai_minilang.py`: texts with similar meaning get
//! similar vectors. Weights ship as one `.smod` file (f16, ~15 MB).
//!
//! Everything here is written from scratch: the BERT WordPiece tokenizer (uncased), the
//! transformer forward pass (embeddings, self-attention, GELU feed-forward, LayerNorm), mean
//! pooling and L2 normalisation. Checked against the PyTorch reference in tests.

use std::collections::HashMap;
use std::io;
use std::path::Path;

pub struct Model {
    pub name: String,
    pub dim: usize,
    layers: usize,
    heads: usize,
    eps: f32,
    max_tokens: usize,
    vocab: HashMap<String, u32>,
    cls: u32,
    sep: u32,
    unk: u32,
    t: HashMap<String, (Vec<usize>, Vec<f32>)>,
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

/// Lowercase and remove accents (what BERT-uncased does with NFD + dropping combining marks),
/// for Latin letters; other scripts pass through lowercased.
fn fold(c: char, out: &mut String) {
    const FROM: &str = "àáâãäåāăąçćĉċčďđèéêëēĕėęěĝğġģĥħìíîïĩīĭįıĵķĺļľŀłñńņňòóôõöøōŏőŕŗřśŝşšţťŧùúûüũūŭůűųŵýÿŷźżž";
    const TO: &str = "aaaaaaaaaccccccddeeeeeeeeegggghhiiiiiiiiijklllllnnnnoooooooooorrrssssttuuuuuuuuuuuwyyyzzz";
    for l in c.to_lowercase() {
        if (0x0300..=0x036F).contains(&(l as u32)) {
            continue; // combining accent
        }
        match FROM.chars().position(|f| f == l) {
            Some(i) => out.push(TO.chars().nth(i).unwrap()),
            None => out.push(l),
        }
    }
}

impl Model {
    pub fn load(path: &Path) -> io::Result<Model> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 12 || &bytes[..8] != b"STRATAM1" {
            return Err(bad("not a Strata model file"));
        }
        let hl = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let header = std::str::from_utf8(bytes.get(12..12 + hl).ok_or_else(|| bad("short model file"))?).map_err(|_| bad("bad header"))?;
        let h = crate::json::Value::parse(header).map_err(|e| bad(format!("bad header: {e:?}")))?;
        let num = |p: &str| h.get_path(p).and_then(|v| v.as_f64()).ok_or_else(|| bad(format!("header lacks {p}")));
        let hidden = num("config.hidden")? as usize;
        let mut vocab = HashMap::new();
        if let Some(crate::json::Value::Arr(v)) = h.get("vocab") {
            for (i, w) in v.iter().enumerate() {
                if let crate::json::Value::Str(w) = w {
                    vocab.insert(w.clone(), i as u32);
                }
            }
        }
        let id = |w: &str| vocab.get(w).copied().ok_or_else(|| bad(format!("vocab lacks {w}")));
        let (cls, sep, unk) = (id("[CLS]")?, id("[SEP]")?, id("[UNK]")?);
        let mut t = HashMap::new();
        let mut pos = 12 + hl;
        let Some(crate::json::Value::Arr(list)) = h.get("tensors") else { return Err(bad("header lacks tensors")) };
        for e in list {
            let (Some(crate::json::Value::Str(name)), Some(crate::json::Value::Arr(shape))) = (e.get_path("[0]"), e.get_path("[1]")) else {
                return Err(bad("bad tensor entry"));
            };
            let shape: Vec<usize> = shape.iter().filter_map(|x| x.as_f64()).map(|x| x as usize).collect();
            let n: usize = shape.iter().product();
            let raw = bytes.get(pos..pos + 2 * n).ok_or_else(|| bad("model file is truncated"))?;
            let data: Vec<f32> = raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            pos += 2 * n;
            t.insert(name.clone(), (shape, data));
        }
        let m = Model {
            name: match h.get("name") { Some(crate::json::Value::Str(s)) => s.clone(), _ => "model".into() },
            dim: hidden,
            layers: num("config.layers")? as usize,
            heads: num("config.heads")? as usize,
            eps: num("config.eps")? as f32,
            max_tokens: num("config.max_tokens")? as usize,
            vocab,
            cls,
            sep,
            unk,
            t,
        };
        m.w("embeddings.word_embeddings.weight")?;
        Ok(m)
    }

    fn w(&self, name: &str) -> io::Result<&[f32]> {
        self.t.get(name).map(|x| x.1.as_slice()).ok_or_else(|| bad(format!("model lacks tensor {name}")))
    }

    /// BERT-uncased tokenisation: [CLS] word pieces [SEP], truncated to the model's limit.
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        let mut clean = String::with_capacity(text.len());
        for c in text.chars() {
            if c == '\0' || c == '\u{fffd}' || (c.is_control() && !c.is_whitespace()) {
                continue;
            }
            if is_cjk(c) {
                clean.push(' ');
                clean.push(c);
                clean.push(' ');
            } else {
                fold(c, &mut clean);
            }
        }
        let mut words: Vec<String> = Vec::new();
        for w in clean.split_whitespace() {
            let mut cur = String::new();
            for c in w.chars() {
                if is_punct(c) {
                    if !cur.is_empty() {
                        words.push(std::mem::take(&mut cur));
                    }
                    words.push(c.to_string());
                } else {
                    cur.push(c);
                }
            }
            if !cur.is_empty() {
                words.push(cur);
            }
        }
        let mut ids = vec![self.cls];
        let limit = self.max_tokens - 1;
        'words: for w in words {
            if ids.len() >= limit {
                break;
            }
            let chars: Vec<char> = w.chars().collect();
            if chars.len() > 100 {
                ids.push(self.unk);
                continue;
            }
            let mut pieces = Vec::new();
            let mut start = 0;
            while start < chars.len() {
                let mut end = chars.len();
                let mut found = None;
                while start < end {
                    let mut s: String = chars[start..end].iter().collect();
                    if start > 0 {
                        s.insert_str(0, "##");
                    }
                    if let Some(&id) = self.vocab.get(&s) {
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
                        ids.push(self.unk);
                        continue 'words;
                    }
                }
            }
            for p in pieces {
                if ids.len() >= limit {
                    break;
                }
                ids.push(p);
            }
        }
        ids.push(self.sep);
        ids
    }

    fn linear(&self, x: &[f32], n: usize, din: usize, name: &str) -> io::Result<Vec<f32>> {
        let w = self.w(&format!("{name}.weight"))?;
        let b = self.w(&format!("{name}.bias"))?;
        let dout = b.len();
        let mut y = vec![0.0f32; n * dout];
        for r in 0..n {
            let xr = &x[r * din..(r + 1) * din];
            let yr = &mut y[r * dout..(r + 1) * dout];
            for o in 0..dout {
                yr[o] = b[o] + dot(xr, &w[o * din..(o + 1) * din]);
            }
        }
        Ok(y)
    }

    fn layer_norm(&self, x: &mut [f32], d: usize, name: &str) -> io::Result<()> {
        let g = self.w(&format!("{name}.weight"))?;
        let b = self.w(&format!("{name}.bias"))?;
        for row in x.chunks_exact_mut(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + self.eps).sqrt();
            for i in 0..d {
                row[i] = (row[i] - mean) * inv * g[i] + b[i];
            }
        }
        Ok(())
    }

    /// Embed one text: a unit-length vector of `dim` numbers.
    pub fn embed(&self, text: &str) -> io::Result<Vec<f32>> {
        let ids = self.tokenize(text);
        let n = ids.len();
        let d = self.dim;
        let (we, pe, te) = (self.w("embeddings.word_embeddings.weight")?, self.w("embeddings.position_embeddings.weight")?, self.w("embeddings.token_type_embeddings.weight")?);
        let mut x = vec![0.0f32; n * d];
        for (i, &id) in ids.iter().enumerate() {
            let row = &mut x[i * d..(i + 1) * d];
            for j in 0..d {
                row[j] = we[id as usize * d + j] + pe[i * d + j] + te[j];
            }
        }
        self.layer_norm(&mut x, d, "embeddings.LayerNorm")?;
        let hd = d / self.heads;
        let scale = 1.0 / (hd as f32).sqrt();
        for l in 0..self.layers {
            let p = format!("encoder.layer.{l}");
            let q = self.linear(&x, n, d, &format!("{p}.attention.self.query"))?;
            let k = self.linear(&x, n, d, &format!("{p}.attention.self.key"))?;
            let v = self.linear(&x, n, d, &format!("{p}.attention.self.value"))?;
            let mut ctx = vec![0.0f32; n * d];
            let mut sc = vec![0.0f32; n];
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
            let mut a = self.linear(&ctx, n, d, &format!("{p}.attention.output.dense"))?;
            for (ai, xi) in a.iter_mut().zip(&x) {
                *ai += xi;
            }
            self.layer_norm(&mut a, d, &format!("{p}.attention.output.LayerNorm"))?;
            let mut f = self.linear(&a, n, d, &format!("{p}.intermediate.dense"))?;
            for v in f.iter_mut() {
                *v = 0.5 * *v * (1.0 + erf(*v * std::f32::consts::FRAC_1_SQRT_2));
            }
            let di = f.len() / n;
            let mut o = self.linear(&f, n, di, &format!("{p}.output.dense"))?;
            for (oi, ai) in o.iter_mut().zip(&a) {
                *oi += ai;
            }
            self.layer_norm(&mut o, d, &format!("{p}.output.LayerNorm"))?;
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
        Ok(e)
    }

    /// Embed many texts using every CPU core.
    pub fn embed_many(&self, texts: &[String]) -> io::Result<Vec<Vec<f32>>> {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(texts.len().max(1));
        if threads <= 1 {
            return texts.iter().map(|t| self.embed(t)).collect();
        }
        let chunk = texts.len().div_ceil(threads);
        std::thread::scope(|s| {
            let hs: Vec<_> = texts.chunks(chunk).map(|c| s.spawn(move || c.iter().map(|t| self.embed(t)).collect::<io::Result<Vec<_>>>())).collect();
            let mut out = Vec::with_capacity(texts.len());
            for h in hs {
                out.extend(h.join().map_err(|_| bad("embedding thread failed"))??);
            }
            Ok(out)
        })
    }
}

/// Where Strata looks for the built-in model: $STRATA_MODEL, then next to the running
/// program / library, then ./models. None if no model file is present.
pub fn find_model_file() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("STRATA_MODEL") {
        let p = std::path::PathBuf::from(p);
        return p.is_file().then_some(p);
    }
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            dirs.push(d.to_path_buf());
            dirs.push(d.join("models"));
            if let Some(dd) = d.parent().and_then(|p| p.parent()) {
                dirs.push(dd.join("models")); // target/release -> repo/models
            }
        }
    }
    dirs.push(std::path::PathBuf::from("models"));
    dirs.into_iter().map(|d| d.join("creative4ai-minilang.smod")).find(|p| p.is_file())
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
    fn matches_training_reference() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        let Some(mp) = ["creative4ai-minilang.smod", "creative4ai-minilang-quick.smod"].iter().map(|f| root.join(f)).find(|p| p.is_file()) else {
            eprintln!("model file not present; skipped");
            return;
        };
        let rp = mp.with_extension("reference.json");
        let m = Model::load(&mp).unwrap();
        let refs = crate::json::Value::parse(&std::fs::read_to_string(rp).unwrap()).unwrap();
        let crate::json::Value::Arr(refs) = refs else { panic!() };
        for r in refs {
            let crate::json::Value::Str(text) = r.get("text").unwrap() else { panic!() };
            let want_ids: Vec<u32> = match r.get("ids").unwrap() {
                crate::json::Value::Arr(a) => a.iter().map(|x| x.as_f64().unwrap() as u32).collect(),
                _ => panic!(),
            };
            assert_eq!(m.tokenize(text), want_ids, "tokens for {text:?}");
            let want = r.get("embedding").unwrap().as_vector().unwrap();
            let got = m.embed(text).unwrap();
            let cos = dot(&want, &got);
            assert!(cos > 0.999, "cosine {cos} for {text:?}");
        }
    }
}
