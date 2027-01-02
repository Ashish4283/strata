//! `strata` command-line shell.
//!   strata <data-dir>                 interactive shell (also reads commands piped on stdin)
//!   strata <data-dir> -c "<command>"  run one command

use std::io::{self, BufRead, Write};
use std::time::Instant;
use strata::{Db, Durability, Filter, Op, Value};

const HELP: &str = "\
Commands (JSON is written inline):
  insert  <coll> <json>                       add a document, prints its id
  get     <coll> <id>                         current version
  update  <coll> <id> <json>                  replace (keeps the old version)
  delete  <coll> <id>
  find    <coll> [<path> <op> <value> [and ...]] [limit N]
          ops: = != > >= < <= contains        e.g. find cases court = \"Bombay HC\"
  nearest <coll> <path> <k> <json-vector> [where <path> <op> <value> [and ...]]
  index   <coll> <path>                       secondary index on a JSON path
  vindex  <coll> <path>                       vector index (HNSW) on a field of number arrays
  tindex  <coll> <path>                       text index (BM25 + built-in embeddings)
  search  <coll> <path> <words...>            hybrid text search on a text-indexed field
  history <coll> <id>                         every kept version with its seq
  asof    <coll> <id> <seq>                   the document as it was at seq
  list                                        collections, sizes, indexes
  stats | compact | bench <n> | help | quit";

const SERVE_USAGE: &str = "strata serve <data-dir> [--port 7070] [--redis-port 6380] [--host 127.0.0.1] [--cache 100000]
                          [--allow-origin https://app.example] [--compact-at 1024 (MB of log; 0 = never)]
                          [--password-file <file>] [--max-clients 1000] [--insecure-no-password]
  The password can also come from the STRATA_PASSWORD environment variable. Listening on an
  address other than localhost needs a password (or --insecure-no-password on a trusted network).";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("serve") {
        std::process::exit(serve_cmd(&args[2..]));
    }
    let Some(dir) = args.get(1) else {
        eprintln!("usage: strata <data-dir> [-c \"command\"]\n       {SERVE_USAGE}\n\n{HELP}");
        std::process::exit(2);
    };
    let mut db = match Db::open(dir) {
        Ok(db) => db,
        Err(e) => {
            eprintln!("cannot open {dir}: {e}");
            std::process::exit(1);
        }
    };
    if db.stats().recovered_torn_tail {
        eprintln!("note: a write torn by a crash was found at the end of the log and cut off");
    }
    if args.get(2).map(|s| s.as_str()) == Some("-c") {
        let cmd = args[3..].join(" ");
        let ok = run(&mut db, &cmd);
        std::process::exit(if ok { 0 } else { 1 });
    }
    let stdin = io::stdin();
    let interactive = std::io::IsTerminal::is_terminal(&stdin);
    if interactive {
        println!("Creative4AI Strata {} · {dir} · type help", env!("CARGO_PKG_VERSION"));
    }
    loop {
        if interactive {
            print!("strata> ");
            let _ = io::stdout().flush();
        }
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "quit" || line == "exit" {
            break;
        }
        run(&mut db, line);
    }
}

/// Split off the first `n` whitespace-separated words; the rest stays as one string.
fn words(s: &str, n: usize) -> (Vec<&str>, &str) {
    let mut out = Vec::new();
    let mut rest = s.trim_start();
    for _ in 0..n {
        if rest.is_empty() {
            break;
        }
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        out.push(&rest[..end]);
        rest = rest[end..].trim_start();
    }
    (out, rest)
}

fn value(s: &str) -> Value {
    Value::parse(s).unwrap_or_else(|_| Value::Str(s.to_string()))
}

/// Parse `path op value [and path op value ...]`. Values may be quoted JSON strings with spaces.
fn filters(mut s: &str) -> Result<(Vec<Filter>, Option<usize>), String> {
    let mut out = Vec::new();
    let mut limit = None;
    loop {
        s = s.trim_start();
        if s.is_empty() {
            break;
        }
        let (w, rest) = words(s, 1);
        if w[0] == "limit" {
            let (n, rest) = words(rest, 1);
            limit = Some(n.first().and_then(|x| x.parse().ok()).ok_or("limit needs a number")?);
            s = rest;
            continue;
        }
        if w[0] == "and" {
            s = rest;
            continue;
        }
        let (pw, rest) = words(s, 2);
        if pw.len() < 2 {
            return Err("expected <path> <op> <value>".into());
        }
        let op = Op::parse(pw[1]).ok_or_else(|| format!("unknown operator {}", pw[1]))?;
        let rest = rest.trim_start();
        let (val, after) = if rest.starts_with('"') {
            let mut end = 1;
            let b = rest.as_bytes();
            while end < b.len() && !(b[end] == b'"' && b[end - 1] != b'\\') {
                end += 1;
            }
            (&rest[..(end + 1).min(rest.len())], &rest[(end + 1).min(rest.len())..])
        } else {
            let (v, a) = words(rest, 1);
            (*v.first().ok_or("missing value")?, a)
        };
        out.push(Filter::new(pw[0], op, value(val)));
        s = after;
    }
    Ok((out, limit))
}

fn show(id: u64, doc: &Value) {
    println!("{id}\t{}", doc.to_json());
}

fn run(db: &mut Db, line: &str) -> bool {
    match exec(db, line) {
        Ok(()) => true,
        Err(e) => {
            println!("error: {e}");
            false
        }
    }
}

fn id_arg(s: Option<&&str>) -> Result<u64, String> {
    s.and_then(|x| x.parse().ok()).ok_or_else(|| "expected a numeric id".to_string())
}

fn exec(db: &mut Db, line: &str) -> Result<(), String> {
    let (cmd, rest) = words(line, 1);
    let e = |x: io::Error| x.to_string();
    match cmd[0] {
        "help" => println!("{HELP}"),
        "insert" => {
            let (w, json) = words(rest, 1);
            let coll = w.first().ok_or("insert <coll> <json>")?;
            let doc = Value::parse(json).map_err(|x| x.to_string())?;
            println!("{}", db.insert(coll, doc).map_err(e)?);
        }
        "get" => {
            let (w, _) = words(rest, 2);
            let id = id_arg(w.get(1))?;
            match db.get(w[0], id).map_err(e)? {
                Some(d) => show(id, &d),
                None => println!("(none)"),
            }
        }
        "update" => {
            let (w, json) = words(rest, 2);
            let id = id_arg(w.get(1))?;
            let doc = Value::parse(json).map_err(|x| x.to_string())?;
            db.update(w[0], id, doc).map_err(e)?;
            println!("ok");
        }
        "delete" => {
            let (w, _) = words(rest, 2);
            let id = id_arg(w.get(1))?;
            println!("{}", if db.delete(w[0], id).map_err(e)? { "deleted" } else { "(none)" });
        }
        "search" => {
            // search <coll> <path> <words...>
            let (w, q) = words(rest, 2);
            if w.len() < 2 || q.trim().is_empty() {
                return Err("search <coll> <path> <query words>".into());
            }
            for (id, score, d) in db.search(w[0], w[1], q.trim(), 10, strata::SearchMode::Hybrid, None, &[]).map_err(e)? {
                println!("{id}\t{score:.4}\t{}", d.to_json());
            }
        }
        "index" | "vindex" | "tindex" => {
            let (w, _) = words(rest, 2);
            if w.len() < 2 {
                return Err("index|vindex|tindex <coll> <path>".into());
            }
            match cmd[0] {
                "vindex" => db.create_vector_index(w[0], w[1]).map_err(e)?,
                "tindex" => db.create_text_index(w[0], w[1]).map_err(e)?,
                _ => db.create_index(w[0], w[1]).map_err(e)?,
            }
            println!("ok");
        }
        "find" => {
            let (w, f) = words(rest, 1);
            let coll = w.first().ok_or("find <coll> ...")?;
            let (fs, limit) = filters(f)?;
            let t = Instant::now();
            let rows = db.find(coll, &fs, limit.unwrap_or(100)).map_err(e)?;
            for (id, d) in &rows {
                show(*id, d);
            }
            println!("({} rows, {:.2} ms)", rows.len(), t.elapsed().as_secs_f64() * 1e3);
        }
        "nearest" => {
            let (w, tail) = words(rest, 3);
            if w.len() < 3 {
                return Err("nearest <coll> <path> <k> <json-vector> [where ...]".into());
            }
            let k: usize = w[2].parse().map_err(|_| "k must be a number")?;
            let (vec_text, where_text) = match tail.find(" where ") {
                Some(i) => (&tail[..i], &tail[i + 7..]),
                None => (tail, ""),
            };
            let q = Value::parse(vec_text.trim()).map_err(|x| x.to_string())?.as_vector().ok_or("the query must be a numeric array")?;
            let (fs, _) = filters(where_text)?;
            let t = Instant::now();
            let hits = db.nearest(w[0], w[1], &q, k, &fs).map_err(e)?;
            for (id, score, d) in &hits {
                println!("{id}\t{score:.4}\t{}", d.to_json());
            }
            println!("({} hits, {:.2} ms)", hits.len(), t.elapsed().as_secs_f64() * 1e3);
        }
        "history" => {
            let (w, _) = words(rest, 2);
            let id = id_arg(w.get(1))?;
            for (seq, d) in db.history(w[0], id).map_err(e)? {
                println!("seq {seq}\t{}", d.map(|x| x.to_json()).unwrap_or_else(|| "(deleted)".into()));
            }
        }
        "asof" => {
            let (w, _) = words(rest, 3);
            let id = id_arg(w.get(1))?;
            let seq = id_arg(w.get(2))?;
            match db.as_of(w[0], id, seq).map_err(e)? {
                Some(d) => show(id, &d),
                None => println!("(none at seq {seq})"),
            }
        }
        "list" => {
            for (name, n, idx) in db.collections() {
                println!("{name}\t{n} documents\tindexes: {}", if idx.is_empty() { "-".into() } else { idx.join(", ") });
            }
        }
        "stats" => {
            let s = db.stats();
            println!(
                "collections {} · documents {} · versions {} · seq {} · log {} bytes",
                s.collections, s.documents, s.versions, s.seq, s.log_bytes
            );
        }
        "compact" => {
            db.compact().map_err(e)?;
            println!("ok");
        }
        "bench" => {
            let (w, _) = words(rest, 1);
            let n: usize = w.first().and_then(|x| x.parse().ok()).unwrap_or(100_000);
            bench(n).map_err(e)?;
        }
        other => return Err(format!("unknown command {other} (try help)")),
    }
    Ok(())
}

/// A quick benchmark in a throw-away directory.
fn bench(n: usize) -> io::Result<()> {
    let dir = std::env::temp_dir().join(format!("strata-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut db = Db::open_with(&dir, Durability::Always)?;
    db.create_index("leads", "country")?;
    let countries = ["US", "UK", "IN", "DE", "FR"];
    let mut seed = 42u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 10_000) as f64 / 10_000.0
    };
    let docs: Vec<Value> = (0..n)
        .map(|i| {
            let v: Vec<String> = (0..32).map(|_| format!("{:.4}", rnd() - 0.5)).collect();
            Value::parse(&format!(
                r#"{{"name":"company {i}","country":"{}","score":{},"embedding":[{}]}}"#,
                countries[i % 5],
                i % 100,
                v.join(",")
            ))
            .unwrap()
        })
        .collect();

    let t = Instant::now();
    for chunk in docs.chunks(1000) {
        db.insert_many("leads", chunk.to_vec())?;
    }
    let ins = t.elapsed().as_secs_f64();
    println!("insert   {n} docs (32-d vectors, fsync per 1,000): {:.2} s = {:.0} docs/s", ins, n as f64 / ins);

    let t = Instant::now();
    let reads = n.min(100_000);
    let mut hit = 0;
    for i in 0..reads {
        if db.get("leads", (i * 7919 % n) as u64)?.is_some() {
            hit += 1;
        }
    }
    let r = t.elapsed().as_secs_f64();
    println!("get      {reads} point reads: {:.3} s = {:.2} µs each ({hit} found)", r, r * 1e6 / reads as f64);

    let t = Instant::now();
    let rows = db.find("leads", &[Filter::new("country", Op::Eq, Value::Str("IN".into())), Filter::new("score", Op::Gt, Value::Num(90.0))], usize::MAX)?;
    println!("find     country = IN and score > 90 (indexed): {} rows in {:.2} ms", rows.len(), t.elapsed().as_secs_f64() * 1e3);

    let q: Vec<f32> = (0..32).map(|_| (rnd() - 0.5) as f32).collect();
    let t = Instant::now();
    let hits = db.nearest("leads", "embedding", &q, 10, &[Filter::new("country", Op::Eq, Value::Str("UK".into()))])?;
    println!("nearest  top 10 by cosine among country = UK (exact scan): {} hits in {:.2} ms", hits.len(), t.elapsed().as_secs_f64() * 1e3);

    let t = Instant::now();
    db.create_vector_index("leads", "embedding")?;
    println!("vindex   build HNSW over {n} vectors: {:.2} s", t.elapsed().as_secs_f64());
    let queries: Vec<Vec<f32>> = (0..100).map(|_| (0..32).map(|_| (rnd() - 0.5) as f32).collect()).collect();
    let (mut te, mut th, mut hit) = (0.0, 0.0, 0usize);
    for q in &queries {
        let t = Instant::now();
        let exact = db.nearest_exact("leads", "embedding", q, 10, &[])?;
        te += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let approx = db.nearest("leads", "embedding", q, 10, &[])?;
        th += t.elapsed().as_secs_f64();
        hit += approx.iter().filter(|a| exact.iter().any(|x| x.0 == a.0)).count();
    }
    println!(
        "nearest  top 10, 100 queries: exact {:.2} ms each, HNSW {:.3} ms each ({:.0}x faster), recall {:.1}%",
        te * 10.0, th * 10.0, te / th, hit as f64 / 10.0
    );

    drop(db);
    let t = Instant::now();
    let db = Db::open(&dir)?;
    println!("recover  reopen and replay the log: {} docs in {:.2} s", db.stats().documents, t.elapsed().as_secs_f64());
    drop(db);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

fn serve_cmd(a: &[String]) -> i32 {
    let Some(dir) = a.first() else {
        eprintln!("usage: {SERVE_USAGE}");
        return 2;
    };
    let (mut host, mut port, mut rport, mut cache) = ("127.0.0.1".to_string(), 7070u16, 6380u16, 100_000usize);
    let mut opts = strata::server::ServeOptions { handle_signals: true, ..Default::default() };
    opts.password = std::env::var("STRATA_PASSWORD").ok().filter(|p| !p.is_empty());
    let mut insecure = false;
    let mut i = 1;
    while i < a.len() {
        if a[i] == "--insecure-no-password" {
            insecure = true;
            i += 1;
            continue;
        }
        let Some(v) = a.get(i + 1).cloned() else {
            eprintln!("{} needs a value", a[i]);
            return 2;
        };
        let num = |v: &str| v.parse::<u64>().ok();
        match a[i].as_str() {
            "--host" => host = v,
            "--port" => port = num(&v).and_then(|x| u16::try_from(x).ok()).unwrap_or(port),
            "--redis-port" => rport = num(&v).and_then(|x| u16::try_from(x).ok()).unwrap_or(rport),
            "--cache" => cache = num(&v).map(|x| x as usize).unwrap_or(cache),
            "--allow-origin" => opts.allow_origins.push(v.trim_end_matches('/').to_string()),
            "--compact-at" => opts.compact_at = num(&v).map(|mb| mb << 20).unwrap_or(opts.compact_at),
            "--max-clients" => opts.max_clients = num(&v).map(|x| x.max(1) as usize).unwrap_or(opts.max_clients),
            "--password-file" => match std::fs::read_to_string(&v) {
                Ok(p) if !p.trim().is_empty() => opts.password = Some(p.trim().to_string()),
                Ok(_) => {
                    eprintln!("the password file {v} is empty");
                    return 2;
                }
                Err(e) => {
                    eprintln!("cannot read the password file {v}: {e}");
                    return 2;
                }
            },
            o => {
                eprintln!("unknown option {o}");
                return 2;
            }
        }
        i += 2;
    }
    opts.local_only = strata::server::is_loopback(&host);
    if !opts.local_only && opts.password.is_none() {
        if !insecure {
            eprintln!("refusing to listen on {host} without a password: anyone who can reach it could read and change the data.\n\
                       Set STRATA_PASSWORD or --password-file, listen on 127.0.0.1, or pass --insecure-no-password on a trusted network.");
            return 2;
        }
        eprintln!("warning: no password; anyone who can reach {host} can read and change the data");
    }
    if opts.password.as_ref().is_some_and(|p| p.len() < 12) {
        eprintln!("warning: the password is short; use 12 or more random characters");
    }
    let db = match strata::Db::open_with(dir, strata::Durability::Flush) {
        Ok(db) => db,
        Err(e) => {
            eprintln!("cannot open {dir}: {e}");
            return 1;
        }
    };
    if db.stats().recovered_torn_tail {
        eprintln!("note: a write torn by a crash was found at the end of the log and cut off");
    }
    let store = match strata::server::Store::new(db, cache) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot load the key-value store: {e}");
            return 1;
        }
    };
    let bind = |p: u16| std::net::TcpListener::bind((host.as_str(), p));
    let (http, resp) = match (bind(port), bind(rport)) {
        (Ok(h), Ok(r)) => (h, r),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("cannot listen on {host}: {e}");
            return 1;
        }
    };
    println!("Creative4AI Strata {} serving {dir}", env!("CARGO_PKG_VERSION"));
    println!("  web UI + JSON API  http://{host}:{port}/");
    println!("  Redis protocol     {host}:{rport}   (try: redis-cli -p {rport})");
    println!("  embedder           {}", strata::db::embedder_status());
    println!("  sign-in            {}", if opts.password.is_some() { "password required (AUTH / Authorization: Bearer)" } else if opts.local_only { "none (localhost only)" } else { "NONE: open to the network" });
    match strata::server::serve_on(store, http, resp, opts) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("server stopped: {e}");
            1
        }
    }
}
