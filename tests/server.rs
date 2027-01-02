//! The server over real sockets: the web-page guards, sign-in, slow and broken Redis clients,
//! and the connection limit. Each test serves its own database on ports picked by the OS.

use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use strata::server::{serve_on, ServeOptions, Store};
use strata::Db;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("strata-srv-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Serve a fresh database; returns (HTTP port, Redis port).
fn start(name: &str, opts: ServeOptions) -> (u16, u16) {
    let db = Db::open(tmp(name)).unwrap();
    let store = Store::new(db, 1000).unwrap();
    let http = TcpListener::bind("127.0.0.1:0").unwrap();
    let resp = TcpListener::bind("127.0.0.1:0").unwrap();
    let ports = (http.local_addr().unwrap().port(), resp.local_addr().unwrap().port());
    std::thread::spawn(move || serve_on(store, http, resp, opts));
    ports
}

/// Send one raw HTTP request; returns (status, whole response).
fn http(port: u16, raw: &str) -> (u16, String) {
    let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
    c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    c.write_all(raw.as_bytes()).unwrap();
    c.shutdown(Shutdown::Write).unwrap();
    let mut out = String::new();
    c.read_to_string(&mut out).unwrap();
    let status = out.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    (status, out)
}

fn get(port: u16, path: &str, host: &str, extra: &str) -> u16 {
    http(port, &format!("GET {path} HTTP/1.1\r\nHost: {host}\r\n{extra}\r\n")).0
}

fn post(port: u16, path: &str, body: &str, extra: &str) -> (u16, String) {
    http(port, &format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\n{extra}\r\n{body}", body.len()))
}

const JSON: &str = "Content-Type: application/json\r\n";

/// A Redis connection: send bytes, read what has arrived within the timeout.
struct Redis(TcpStream);

impl Redis {
    fn connect(port: u16) -> Redis {
        let c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        Redis(c)
    }

    fn send(&mut self, b: &str) {
        self.0.write_all(b.as_bytes()).unwrap();
    }

    /// Read `lines` reply lines (each ends with CRLF), or less if the server closes the
    /// connection or nothing more comes within the timeout.
    fn read(&mut self, lines: usize) -> String {
        let mut out = Vec::new();
        let mut b = [0u8; 1];
        while out.windows(2).filter(|w| w == b"\r\n").count() < lines {
            match self.0.read(&mut b) {
                Ok(1) => out.push(b[0]),
                _ => break,
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// True when the server has closed the connection.
    fn closed(&mut self) -> bool {
        let mut b = [0u8; 1];
        matches!(self.0.read(&mut b), Ok(0) | Err(_))
    }
}

#[test]
fn web_pages_cannot_reach_the_api() {
    let (hp, _) = start("guard", ServeOptions::default());
    let me = format!("127.0.0.1:{hp}");
    assert_eq!(get(hp, "/api/stats", &me, ""), 200);
    assert_eq!(get(hp, "/api/stats", &format!("localhost:{hp}"), ""), 200);
    assert_eq!(get(hp, "/api/stats", &format!("[::1]:{hp}"), ""), 200);
    // DNS rebinding: a page on another name that resolves to this machine
    assert_eq!(get(hp, "/api/stats", &format!("attacker.example:{hp}"), ""), 403);
    assert_eq!(get(hp, "/api/stats", &format!("127.attacker.example:{hp}"), ""), 403);
    // cross-site requests from a page
    assert_eq!(get(hp, "/api/stats", &me, "Origin: https://attacker.example\r\n"), 403);
    assert_eq!(get(hp, "/api/stats", &me, &format!("Origin: http://{me}\r\n")), 200);
    let doc = r#"{"coll":"notes","doc":{"text":"hi"}}"#;
    assert_eq!(post(hp, "/api/insert", doc, "Content-Type: text/plain\r\n").0, 415);
    assert_eq!(post(hp, "/api/insert", doc, "").0, 415);
    assert_eq!(post(hp, "/api/insert", doc, &format!("{JSON}Origin: https://attacker.example\r\n")).0, 403);
    assert_eq!(post(hp, "/api/insert", doc, &format!("{JSON}Transfer-Encoding: chunked\r\n")).0, 411);
    let (code, body) = post(hp, "/api/insert", doc, JSON);
    assert_eq!(code, 200, "{body}");
    // Strata's own collection cannot be changed by clients
    assert_eq!(post(hp, "/api/insert", r#"{"coll":"_kv","doc":{"key":"x"}}"#, JSON).0, 403);
    assert_eq!(post(hp, "/api/batch", r#"{"writes":[{"op":"delete","coll":"_kv","id":0}]}"#, JSON).0, 403);
}

#[test]
fn a_password_is_required_when_set() {
    let pw = "correct horse battery staple";
    let (hp, rp) = start("auth", ServeOptions { password: Some(pw.into()), ..Default::default() });
    let me = format!("127.0.0.1:{hp}");
    assert_eq!(get(hp, "/api/stats", &me, ""), 401);
    assert_eq!(get(hp, "/api/stats", &me, "Authorization: Bearer wrong\r\n"), 401);
    assert_eq!(get(hp, "/api/stats", &me, &format!("Authorization: Bearer {pw}\r\n")), 200);
    assert_eq!(get(hp, "/", &me, ""), 200, "the UI page itself holds no data");
    assert_eq!(post(hp, "/api/insert", r#"{"coll":"n","doc":{}}"#, JSON).0, 401);

    let mut r = Redis::connect(rp);
    r.send("PING\r\n");
    assert!(r.read(1).starts_with("-NOAUTH"));
    r.send("AUTH nope\r\n");
    assert!(r.read(1).starts_with("-WRONGPASS"));
    r.send("SET a 1\r\n");
    assert!(r.read(1).starts_with("-NOAUTH"));
    r.send(&format!("*3\r\n$4\r\nAUTH\r\n$7\r\ndefault\r\n${}\r\n{pw}\r\n", pw.len()));
    assert_eq!(r.read(1), "+OK\r\n");
    r.send("SET a 1\r\nGET a\r\n");
    assert_eq!(r.read(3), "+OK\r\n$1\r\n1\r\n");
}

#[test]
fn a_slow_redis_client_does_not_hold_up_others() {
    let (_, rp) = start("slow", ServeOptions::default());
    let mut slow = Redis::connect(rp);
    slow.send("*3\r\n$3\r\nSET\r\n$1\r\nk\r\n$5\r\nhel"); // half a command, then silence
    std::thread::sleep(Duration::from_millis(100));
    let mut other = Redis::connect(rp);
    let t = Instant::now();
    other.send("PING\r\n");
    assert_eq!(other.read(1), "+PONG\r\n");
    assert!(t.elapsed() < Duration::from_secs(2), "PING waited {:?}", t.elapsed());
    slow.send("lo\r\nGET k\r\n");
    assert_eq!(slow.read(3), "+OK\r\n$5\r\nhello\r\n");
}

#[test]
fn replies_come_before_a_protocol_error_closes_the_connection() {
    let (_, rp) = start("proto", ServeOptions::default());
    let mut r = Redis::connect(rp);
    r.send("PING\r\nSET x 1\r\n*x\r\nPING\r\n");
    let got = r.read(4);
    assert!(got.starts_with("+PONG\r\n+OK\r\n-ERR Protocol error"), "{got:?}");
    assert!(r.closed());
    // a command with an argument that is not UTF-8 gets an error; the connection lives on
    let mut r = Redis::connect(rp);
    r.0.write_all(b"*2\r\n$3\r\nGET\r\n$2\r\n\xff\xfe\r\nPING\r\n").unwrap();
    let got = r.read(2);
    assert!(got.starts_with("-ERR") && got.ends_with("+PONG\r\n"), "{got:?}");
}

#[test]
fn http_sent_to_the_redis_port_is_cut_off() {
    let (_, rp) = start("xproto", ServeOptions::default());
    let mut r = Redis::connect(rp);
    r.send("POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 9\r\n\r\nFLUSHALL\n");
    assert_eq!(r.read(1), "", "no command from an HTTP request may run");
    assert!(r.closed());
    let mut r = Redis::connect(rp);
    r.send("GET / HTTP/1.1\r\n");
    assert!(r.closed());
}

#[test]
fn connections_beyond_the_limit_are_turned_away() {
    let (_, rp) = start("limit", ServeOptions { max_clients: 2, ..Default::default() });
    let mut a = Redis::connect(rp);
    let mut b = Redis::connect(rp);
    a.send("PING\r\n");
    b.send("PING\r\n");
    assert_eq!(a.read(1), "+PONG\r\n");
    assert_eq!(b.read(1), "+PONG\r\n");
    let mut c = Redis::connect(rp);
    assert!(c.read(1).starts_with("-ERR max number of clients"));
    drop(a);
    // the slot comes back once a client leaves
    let t = Instant::now();
    loop {
        let mut d = Redis::connect(rp);
        d.send("PING\r\n");
        if d.read(1) == "+PONG\r\n" {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(5), "the freed slot was not given back");
        std::thread::sleep(Duration::from_millis(50));
    }
}
