use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use strata::{Db, Durability, Filter, Op, Value};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("strata-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn j(s: &str) -> Value {
    Value::parse(s).unwrap()
}

#[test]
fn survives_reopen() {
    let d = tmp("reopen");
    {
        let mut db = Db::open(&d).unwrap();
        let a = db.insert("cases", j(r#"{"court":"Bombay HC","n":1}"#)).unwrap();
        db.insert("cases", j(r#"{"court":"Delhi HC","n":2}"#)).unwrap();
        db.update("cases", a, j(r#"{"court":"Bombay HC","n":10}"#)).unwrap();
        db.delete("cases", 1).unwrap();
    }
    let db = Db::open(&d).unwrap();
    assert_eq!(db.get("cases", 0).unwrap(), Some(j(r#"{"court":"Bombay HC","n":10}"#)));
    assert_eq!(db.get("cases", 1).unwrap(), None);
    assert_eq!(db.stats().documents, 1);
}

#[test]
fn torn_tail_is_cut_off_and_earlier_data_kept() {
    let d = tmp("torn");
    {
        let mut db = Db::open(&d).unwrap();
        for i in 0..10 {
            db.insert("t", j(&format!(r#"{{"i":{i}}}"#))).unwrap();
        }
    }
    // Simulate a crash mid-write: half a record at the end of the log.
    let log = d.join("strata.log");
    let full = std::fs::read(&log).unwrap();
    let mut f = OpenOptions::new().append(true).open(&log).unwrap();
    f.write_all(&full[..full.len() / 20]).unwrap();
    drop(f);
    let mut db = Db::open(&d).unwrap();
    assert!(db.stats().recovered_torn_tail);
    assert_eq!(db.stats().documents, 10);
    // Writing after recovery works and survives another reopen.
    db.insert("t", j(r#"{"i":10}"#)).unwrap();
    drop(db);
    let db = Db::open(&d).unwrap();
    assert_eq!(db.stats().documents, 11);
    assert!(!db.stats().recovered_torn_tail);
}

#[test]
fn corrupt_byte_stops_replay_at_that_record() {
    let d = tmp("corrupt");
    {
        let mut db = Db::open(&d).unwrap();
        for i in 0..5 {
            db.insert("t", j(&format!(r#"{{"i":{i}}}"#))).unwrap();
        }
    }
    let log = d.join("strata.log");
    let mut bytes = std::fs::read(&log).unwrap();
    let last = bytes.len() - 3;
    bytes[last] ^= 0xFF; // flip a bit inside the last record
    std::fs::write(&log, bytes).unwrap();
    let db = Db::open(&d).unwrap();
    assert!(db.stats().recovered_torn_tail);
    assert_eq!(db.stats().documents, 4, "the damaged record is never served");
}

#[test]
fn time_travel_and_history() {
    let d = tmp("asof");
    let mut db = Db::open(&d).unwrap();
    let id = db.insert("p", j(r#"{"v":1}"#)).unwrap();
    let s1 = db.seq();
    db.update("p", id, j(r#"{"v":2}"#)).unwrap();
    db.delete("p", id).unwrap();
    assert_eq!(db.as_of("p", id, s1).unwrap(), Some(j(r#"{"v":1}"#)));
    assert_eq!(db.as_of("p", id, s1 + 1).unwrap(), Some(j(r#"{"v":2}"#)));
    assert_eq!(db.get("p", id).unwrap(), None);
    assert_eq!(db.history("p", id).unwrap().len(), 3);
}

#[test]
fn indexed_and_scanned_find_agree() {
    let d = tmp("find");
    let mut db = Db::open_with(&d, Durability::Manual).unwrap();
    let docs: Vec<Value> = (0..500)
        .map(|i| j(&format!(r#"{{"country":"{}","score":{},"tags":["a{}"],"name":"Lead {i}"}}"#, ["US", "UK", "IN"][i % 3], i % 50, i % 7)))
        .collect();
    db.insert_many("leads", docs).unwrap();
    let f = [Filter::new("country", Op::Eq, j(r#""IN""#)), Filter::new("score", Op::Ge, j("40"))];
    let scanned: Vec<u64> = db.find("leads", &f, usize::MAX).unwrap().into_iter().map(|(id, _)| id).collect();
    db.create_index("leads", "country").unwrap();
    db.create_index("leads", "score").unwrap();
    let indexed: Vec<u64> = db.find("leads", &f, usize::MAX).unwrap().into_iter().map(|(id, _)| id).collect();
    assert_eq!(scanned, indexed);
    assert!(!indexed.is_empty());
    // Index follows updates.
    let first = indexed[0];
    db.update("leads", first, j(r#"{"country":"DE","score":1}"#)).unwrap();
    assert!(!db.find("leads", &f, usize::MAX).unwrap().iter().any(|(id, _)| *id == first));
    // contains on arrays and strings
    assert!(!db.find("leads", &[Filter::new("tags", Op::Contains, j(r#""a3""#))], 10).unwrap().is_empty());
    assert!(!db.find("leads", &[Filter::new("name", Op::Contains, j(r#""lead 49""#))], 10).unwrap().is_empty());
}

#[test]
fn nearest_with_filter() {
    let d = tmp("vec");
    let mut db = Db::open(&d).unwrap();
    db.insert("m", j(r#"{"k":"x","e":[1,0,0]}"#)).unwrap();
    db.insert("m", j(r#"{"k":"y","e":[0.9,0.1,0]}"#)).unwrap();
    db.insert("m", j(r#"{"k":"x","e":[0,1,0]}"#)).unwrap();
    let hits = db.nearest("m", "e", &[1.0, 0.0, 0.0], 2, &[]).unwrap();
    assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), vec![0, 1]);
    let hits = db.nearest("m", "e", &[1.0, 0.0, 0.0], 2, &[Filter::new("k", Op::Eq, j(r#""x""#))]).unwrap();
    assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), vec![0, 2]);
}

#[test]
fn compaction_keeps_state_and_ids() {
    let d = tmp("compact");
    {
        let mut db = Db::open(&d).unwrap();
        db.create_index("c", "k").unwrap();
        for i in 0..20 {
            db.insert("c", j(&format!(r#"{{"k":{i}}}"#))).unwrap();
        }
        db.delete("c", 19).unwrap();
        db.compact().unwrap();
        db.insert("c", j(r#"{"k":100}"#)).unwrap(); // after compaction: goes to the new log
    }
    let mut db = Db::open(&d).unwrap();
    assert_eq!(db.stats().documents, 20);
    assert_eq!(db.get("c", 20).unwrap(), Some(j(r#"{"k":100}"#)), "deleted id 19 is not reused");
    assert_eq!(db.find("c", &[Filter::new("k", Op::Eq, j("5"))], 10).unwrap().len(), 1);
    assert_eq!(db.collections()[0].2, vec!["k".to_string()]);
    let id = db.insert("c", j(r#"{"k":101}"#)).unwrap();
    assert_eq!(id, 21);
}

#[test]
fn rejects_bad_input() {
    let d = tmp("bad");
    let mut db = Db::open(&d).unwrap();
    assert!(db.insert("c", j("[1,2]")).is_err());
    assert!(db.insert("bad name", j("{}")).is_err());
    assert!(db.update("c", 99, j("{}")).is_err());
}

#[test]
fn reads_come_from_disk_after_reopen_and_compaction() {
    let d = tmp("disk");
    {
        let mut db = Db::open(&d).unwrap();
        let big = "x".repeat(10_000);
        let docs: Vec<Value> = (0..300).map(|i| j(&format!(r#"{{"i":{i},"pad":"{big}"}}"#))).collect();
        db.insert_many("big", docs).unwrap();
        db.update("big", 7, j(r#"{"i":7,"pad":"changed"}"#)).unwrap();
        db.compact().unwrap();
        db.update("big", 8, j(r#"{"i":8,"pad":"after"}"#)).unwrap();
        assert_eq!(db.get("big", 7).unwrap().unwrap().get("pad"), Some(&j(r#""changed""#)));
    }
    let db = Db::open(&d).unwrap();
    assert_eq!(db.get("big", 8).unwrap().unwrap().get("pad"), Some(&j(r#""after""#)));
    assert_eq!(db.get("big", 299).unwrap().unwrap().get("i"), Some(&j("299")));
    assert!(db.stats().snap_bytes > 3_000_000);
}

#[test]
fn transaction_is_all_or_nothing_after_a_crash() {
    use strata::Write;
    let dir = tmp("txn");
    {
        let mut db = Db::open(&dir).unwrap();
        db.insert("acct", Value::parse(r#"{"name":"a","bal":100}"#).unwrap()).unwrap();
        db.insert("acct", Value::parse(r#"{"name":"b","bal":0}"#).unwrap()).unwrap();
        // A committed transfer.
        db.write_batch(vec![
            Write::Update { coll: "acct".into(), id: 0, doc: Value::parse(r#"{"name":"a","bal":60}"#).unwrap() },
            Write::Update { coll: "acct".into(), id: 1, doc: Value::parse(r#"{"name":"b","bal":40}"#).unwrap() },
        ])
        .unwrap();
        // A bad batch is refused before anything is written.
        assert!(db.write_batch(vec![Write::Delete { coll: "acct".into(), id: 0 }, Write::Delete { coll: "acct".into(), id: 99 }]).is_err());
        assert!(db.get("acct", 0).unwrap().is_some());
        db.write_batch(vec![
            Write::Update { coll: "acct".into(), id: 0, doc: Value::parse(r#"{"name":"a","bal":0}"#).unwrap() },
            Write::Update { coll: "acct".into(), id: 1, doc: Value::parse(r#"{"name":"b","bal":100}"#).unwrap() },
        ])
        .unwrap();
    }
    // Simulate a crash that kept the second transfer's first record but lost its END marker:
    // cut the log just before the END record (its encoded size is 8 + 1 + 8 + 2 + 0 + 8 + 4 = 31 bytes).
    let log = dir.join("strata.log");
    let len = std::fs::metadata(&log).unwrap().len();
    std::fs::OpenOptions::new().write(true).open(&log).unwrap().set_len(len - 31).unwrap();
    let db = Db::open(&dir).unwrap();
    assert!(db.stats().recovered_torn_tail);
    let bal = |id| db.get("acct", id).unwrap().unwrap().get("bal").unwrap().as_f64().unwrap();
    assert_eq!((bal(0), bal(1)), (60.0, 40.0), "the half-written transfer must vanish entirely");
    drop(db);
    let mut db = Db::open(&dir).unwrap();
    assert!(!db.stats().recovered_torn_tail, "the dangling part was cut off for good");
    db.insert("acct", Value::parse(r#"{"name":"c","bal":1}"#).unwrap()).unwrap();
    drop(db);
    assert_eq!(Db::open(&dir).unwrap().stats().documents, 3);
}

#[test]
fn text_search_keyword_semantic_hybrid() {
    use strata::SearchMode;
    let dir = tmp("text");
    let mut db = Db::open(&dir).unwrap();
    for t in [
        "Refund policy: annual plans can be refunded within 30 days",
        "How to reset your password from the login page",
        "Our office is closed on public holidays",
        "Refunds for monthly subscriptions are not available",
    ] {
        db.insert("kb", Value::parse(&format!(r#"{{"body":"{t}","lang":"en"}}"#)).unwrap()).unwrap();
    }
    db.create_text_index("kb", "body").unwrap();
    for mode in [SearchMode::Keyword, SearchMode::Semantic, SearchMode::Hybrid] {
        let r = db.search("kb", "body", "refund for an annual plan", 2, mode, None, &[]).unwrap();
        assert_eq!(r[0].0, 0, "{mode:?}");
    }
    let r = db.search("kb", "body", "forgot password", 1, SearchMode::Hybrid, None, &[]).unwrap();
    assert_eq!(r[0].0, 1);
    // Index follows updates and deletes, and survives reopen (rebuilt from the log).
    db.update("kb", 1, Value::parse(r#"{"body":"Parking information","lang":"en"}"#).unwrap()).unwrap();
    db.delete("kb", 0).unwrap();
    drop(db);
    let db = Db::open(&dir).unwrap();
    let r = db.search("kb", "body", "refund", 5, SearchMode::Keyword, None, &[]).unwrap();
    assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![3]);
    assert!(db.search("kb", "body", "password", 5, SearchMode::Keyword, None, &[]).unwrap().is_empty());
}

fn graph_files(dir: &std::path::Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "hnsw")).collect();
    v.sort();
    v
}

fn point(i: usize) -> Value {
    let a = i as f64 * 0.15;
    j(&format!(r#"{{"e":[{},{},0.5]}}"#, a.cos(), a.sin()))
}

#[test]
fn an_older_graph_file_is_caught_up_from_the_log() {
    let d = tmp("graph-behind");
    {
        let mut db = Db::open(&d).unwrap();
        db.create_vector_index("v", "e").unwrap();
        for i in 0..40 {
            db.insert("v", point(i)).unwrap();
        }
        db.save_vector_indexes().unwrap();
    }
    let old: Vec<(PathBuf, Vec<u8>)> = graph_files(&d).into_iter().map(|p| (p.clone(), std::fs::read(&p).unwrap())).collect();
    assert_eq!(old.len(), 1);
    {
        let mut db = Db::open(&d).unwrap();
        assert_eq!(db.insert("v", j(r#"{"e":[0,0,-1]}"#)).unwrap(), 40);
        db.delete("v", 0).unwrap();
    }
    for (p, b) in &old {
        std::fs::write(p, b).unwrap(); // as if the process died before saving the graph again
    }
    let db = Db::open(&d).unwrap();
    assert_eq!(db.nearest("v", "e", &[0.0, 0.0, -1.0], 1, &[]).unwrap()[0].0, 40);
    assert!(db.nearest("v", "e", &[1.0, 0.0, 0.5], 40, &[]).unwrap().iter().all(|h| h.0 != 0));
}

#[test]
fn a_graph_file_from_before_compaction_is_not_trusted() {
    let d = tmp("graph-stale");
    {
        let mut db = Db::open(&d).unwrap();
        db.create_vector_index("v", "e").unwrap();
        for i in 0..40 {
            db.insert("v", point(i)).unwrap();
        }
        db.save_vector_indexes().unwrap();
    }
    let old: Vec<(PathBuf, Vec<u8>)> = graph_files(&d).into_iter().map(|p| (p.clone(), std::fs::read(&p).unwrap())).collect();
    {
        let mut db = Db::open(&d).unwrap();
        db.insert("v", j(r#"{"e":[0,0,-1]}"#)).unwrap();
        for id in 0..3 {
            db.delete("v", id).unwrap(); // the three nearest to (1, 0)
        }
        db.compact().unwrap(); // the snapshot now holds the result; the log no longer has the deletes
    }
    for (p, b) in &old {
        std::fs::write(p, b).unwrap();
    }
    let db = Db::open(&d).unwrap();
    assert_eq!(db.nearest("v", "e", &[0.0, 0.0, -1.0], 1, &[]).unwrap()[0].0, 40, "the old graph must be rebuilt, not used");
    // A trusted old graph would still hold the deleted documents and fill the top 3 with them.
    let near = db.nearest("v", "e", &[1.0, 0.0, 0.5], 3, &[]).unwrap();
    assert_eq!(near.len(), 3, "{near:?}");
    assert!(near.iter().all(|h| h.0 >= 3));
}

#[test]
fn asking_for_an_index_again_changes_nothing() {
    let d = tmp("index-twice");
    let mut db = Db::open(&d).unwrap();
    db.create_text_index("notes", "text").unwrap();
    db.create_vector_index("v", "e").unwrap();
    db.insert("notes", j(r#"{"text":"refunds take five business days"}"#)).unwrap();
    db.insert("notes", j(r#"{"text":"the password reset link was sent"}"#)).unwrap();
    db.insert("v", point(1)).unwrap();
    let (vectors, seq) = (db.text_index_vectors("notes", "text"), db.seq());
    db.create_text_index("notes", "text").unwrap();
    db.create_vector_index("v", "e").unwrap();
    assert_eq!((db.text_index_vectors("notes", "text"), db.seq()), (vectors, seq), "nothing logged, nothing rebuilt");
    drop(db);
    let db = Db::open(&d).unwrap();
    assert_eq!(db.text_index_vectors("notes", "text"), vectors);
    let r = db.search("notes", "text", "refund", 1, strata::SearchMode::Keyword, None, &[]).unwrap();
    assert_eq!(r[0].0, 0);
}

#[test]
fn a_refused_write_uses_up_no_ids_or_sequence_numbers() {
    let d = tmp("refused");
    let mut db = Db::open(&d).unwrap();
    db.insert("t", j(r#"{"a":1}"#)).unwrap();
    let seq = db.seq();
    assert!(db.insert_many("t", vec![j(r#"{"a":2}"#), j("[1,2]")]).is_err(), "an array is not a document");
    let huge = Value::Str("x".repeat(strata::db::MAX_DOC_BYTES + 1));
    assert!(db.insert("t", Value::Obj(vec![("big".into(), huge)])).is_err());
    assert_eq!(db.seq(), seq);
    assert_eq!(db.stats().documents, 1);
    assert_eq!(db.insert("t", j(r#"{"a":3}"#)).unwrap(), 1);
    assert_eq!(db.seq(), seq + 1);
    drop(db);
    let db = Db::open(&d).unwrap();
    assert_eq!(db.seq(), seq + 1);
    assert_eq!(db.get("t", 1).unwrap(), Some(j(r#"{"a":3}"#)));
}

#[test]
fn long_texts_are_searched_to_the_end() {
    if strata::db::builtin_model().is_none() {
        eprintln!("skipped: the Creative4AI MiniLang model file is not installed");
        return;
    }
    let d = tmp("windows");
    let mut db = Db::open(&d).unwrap();
    db.create_text_index("docs", "text").unwrap();
    let filler = "The committee reviewed the quarterly budget and approved the minutes of the previous meeting. ".repeat(40);
    let long = format!("{filler}Finally, the tenant may terminate the lease early by giving thirty days written notice to the landlord.");
    let id = db.insert("docs", Value::Obj(vec![("text".into(), Value::Str(long))])).unwrap();
    db.insert("docs", j(r#"{"text":"The cafeteria menu changes every Monday."}"#)).unwrap();
    db.insert("docs", j(r#"{"text":"Server backups run every night at 2 am."}"#)).unwrap();
    assert!(db.text_index_vectors("docs", "text").unwrap() > 5, "a long text gets one vector per window");
    let r = db.search("docs", "text", "how can a renter end the rental agreement early", 1, strata::SearchMode::Semantic, None, &[]).unwrap();
    assert_eq!(r.first().map(|x| x.0), Some(id), "{r:?}");
}

#[test]
fn a_filtered_text_search_finds_a_rare_match() {
    let d = tmp("rare");
    let mut db = Db::open(&d).unwrap();
    db.create_text_index("notes", "text").unwrap();
    let mut docs: Vec<Value> = (0..1500).map(|i| j(&format!(r#"{{"text":"refund request number {i}","user":"common"}}"#))).collect();
    // The one match for the filter ranks last for "refund": its text is long and says it once.
    docs.push(j(r#"{"text":"a long note about many other things, shipping, invoices, addresses, and one refund","user":"rare"}"#));
    db.insert_many("notes", docs).unwrap();
    let rare = [Filter::new("user", Op::Eq, Value::Str("rare".into()))];
    for mode in [strata::SearchMode::Keyword, strata::SearchMode::Hybrid] {
        let r = db.search("notes", "text", "refund", 1, mode, None, &rare).unwrap();
        assert_eq!(r.first().map(|x| x.0), Some(1500), "{mode:?}");
    }
}
