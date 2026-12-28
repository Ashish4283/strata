//! Recall/speed sweep for the HNSW index: cargo run --release --example recall -- [n] [dim] [M] [ef_construction]
use std::time::Instant;
use strata::hnsw::{normalize, Hnsw};

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
    let (n, dim, m, efc) = (*a.first().unwrap_or(&10000), *a.get(1).unwrap_or(&384), *a.get(2).unwrap_or(&16), *a.get(3).unwrap_or(&100));
    let mut s = 42u64;
    let mut g = || {
        // Box-Muller gaussian
        let mut u = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64 };
        ((-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos()) as f32
    };
    let data: Vec<Vec<f32>> = (0..n).map(|_| (0..dim).map(|_| g()).collect()).collect();
    let qs: Vec<Vec<f32>> = (0..50).map(|_| (0..dim).map(|_| g()).collect()).collect();
    let t = Instant::now();
    let mut h = Hnsw::new(m, efc);
    for (i, v) in data.iter().enumerate() { h.insert(i as u64, v); }
    println!("n={n} dim={dim} M={m} efc={efc} build {:.2}s", t.elapsed().as_secs_f64());
    let nd: Vec<Vec<f32>> = data.iter().map(|v| normalize(v).unwrap()).collect();
    let truth: Vec<Vec<u64>> = qs.iter().map(|q| {
        let q = normalize(q).unwrap();
        let mut sc: Vec<(f32, u64)> = nd.iter().enumerate().map(|(i, v)| (v.iter().zip(&q).map(|(a, b)| a * b).sum(), i as u64)).collect();
        sc.sort_by(|a, b| b.0.total_cmp(&a.0));
        sc.iter().take(10).map(|x| x.1).collect()
    }).collect();
    for ef in [64, 160, 400, 800] {
        let t = Instant::now();
        let mut hit = 0;
        for (q, tr) in qs.iter().zip(&truth) {
            hit += h.search(q, 10, ef, &|_| true).iter().filter(|x| tr.contains(&x.0)).count();
        }
        println!("  ef={ef:<4} recall {:.1}%  {:.3} ms/query", hit as f64 / 5.0, t.elapsed().as_secs_f64() * 1000.0 / 50.0);
    }
}
