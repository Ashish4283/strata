//! Write-ahead log: every change is appended as a checksummed record before it is applied.
//!
//! Record on disk: `[len: u32 LE][crc32(payload): u32 LE][payload: len bytes]`.
//! Payload: `[op: u8][seq: u64][coll_len: u16][coll][id: u64][body_len: u32][body]`.
//! On recovery a short or checksum-failing record ends the log: it is a write torn by a crash,
//! and everything after it is cut off (never served).
//!
//! Files are read as a stream, one record in memory at a time, so opening a database needs RAM
//! for its indexes, not for its data. A write that fails part-way is cut back out of the file,
//! so a half-written record can never hide the records written after it.

use crate::crc::crc32;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const OP_PUT: u8 = 1;
pub const OP_DELETE: u8 = 2;
pub const OP_INDEX: u8 = 3;
/// Largest record payload; anything bigger is refused when written (and read as damage).
pub const MAX_RECORD: u32 = 64 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// Byte offset of `body` in the file it was read from (not stored; set on read).
    pub body_pos: u64,
    pub op: u8,
    pub seq: u64,
    pub coll: String,
    pub id: u64,
    pub body: Vec<u8>,
}

impl Record {
    /// Bytes from the start of a record to the start of its body.
    pub fn body_offset(&self) -> u64 {
        (8 + 1 + 8 + 2 + self.coll.len() + 8 + 4) as u64
    }

    /// Payload size on disk (must stay within `MAX_RECORD`).
    pub fn payload_len(&self) -> usize {
        1 + 8 + 2 + self.coll.len() + 8 + 4 + self.body.len()
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        let mut p = Vec::with_capacity(self.payload_len());
        p.push(self.op);
        p.extend_from_slice(&self.seq.to_le_bytes());
        p.extend_from_slice(&(self.coll.len() as u16).to_le_bytes());
        p.extend_from_slice(self.coll.as_bytes());
        p.extend_from_slice(&self.id.to_le_bytes());
        p.extend_from_slice(&(self.body.len() as u32).to_le_bytes());
        p.extend_from_slice(&self.body);
        out.extend_from_slice(&(p.len() as u32).to_le_bytes());
        out.extend_from_slice(&crc32(&p).to_le_bytes());
        out.extend_from_slice(&p);
    }

    fn decode(p: &[u8]) -> Option<Record> {
        let mut i = 0usize;
        let take = |i: &mut usize, n: usize| -> Option<&[u8]> {
            let s = p.get(*i..i.checked_add(n)?)?;
            *i += n;
            Some(s)
        };
        let op = *take(&mut i, 1)?.first()?;
        let seq = u64::from_le_bytes(take(&mut i, 8)?.try_into().ok()?);
        let cl = u16::from_le_bytes(take(&mut i, 2)?.try_into().ok()?) as usize;
        let coll = String::from_utf8(take(&mut i, cl)?.to_vec()).ok()?;
        let id = u64::from_le_bytes(take(&mut i, 8)?.try_into().ok()?);
        let bl = u32::from_le_bytes(take(&mut i, 4)?.try_into().ok()?) as usize;
        let body = take(&mut i, bl)?.to_vec();
        if i != p.len() {
            return None;
        }
        Some(Record { body_pos: 0, op, seq, coll, id, body })
    }
}

/// Reads a log or snapshot file record by record.
pub struct Reader {
    r: Option<BufReader<File>>,
    pos: u64,
    /// True when a torn or damaged record was found; reading stopped in front of it.
    pub torn: bool,
}

impl Reader {
    /// A missing file reads as empty.
    pub fn open(path: &Path) -> io::Result<Reader> {
        let r = match File::open(path) {
            Ok(f) => Some(BufReader::with_capacity(1 << 20, f)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        Ok(Reader { r, pos: 0, torn: false })
    }

    /// Byte offset just after the last good record read so far.
    pub fn pos(&self) -> u64 {
        self.pos
    }

    /// The next record; None at the end of the file or at a damaged record (then `torn` is set).
    pub fn next_record(&mut self) -> io::Result<Option<Record>> {
        if self.torn {
            return Ok(None);
        }
        let Some(r) = self.r.as_mut() else { return Ok(None) };
        let mut head = [0u8; 8];
        match fill(r, &mut head)? {
            0 => return Ok(None),
            n if n < head.len() => {
                self.torn = true;
                return Ok(None);
            }
            _ => {}
        }
        let len = u32::from_le_bytes(head[0..4].try_into().unwrap());
        let crc = u32::from_le_bytes(head[4..8].try_into().unwrap());
        if len > MAX_RECORD {
            self.torn = true;
            return Ok(None);
        }
        let mut p = vec![0u8; len as usize];
        if fill(r, &mut p)? < p.len() || crc32(&p) != crc {
            self.torn = true;
            return Ok(None);
        }
        let Some(mut rec) = Record::decode(&p) else {
            self.torn = true;
            return Ok(None);
        };
        rec.body_pos = self.pos + rec.body_offset();
        self.pos += 8 + len as u64;
        Ok(Some(rec))
    }
}

/// Read until `buf` is full or the file ends; returns how many bytes were read.
fn fill(r: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        match r.read(&mut buf[done..]) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// What reading a whole file found (for tools and tests; the database streams instead).
pub struct Replay {
    pub records: Vec<Record>,
    /// Byte length of the valid prefix.
    pub valid_len: u64,
    /// True when a torn or corrupt tail was found (and should be cut off).
    pub torn: bool,
}

pub fn read_all(path: &Path) -> io::Result<Replay> {
    let mut r = Reader::open(path)?;
    let mut records = Vec::new();
    while let Some(x) = r.next_record()? {
        records.push(x);
    }
    Ok(Replay { records, valid_len: r.pos(), torn: r.torn })
}

/// An open log, appended to. Each commit is one write straight to the OS.
pub struct Wal {
    file: File,
    len: u64,
    broken: Option<String>,
}

impl Wal {
    /// Open for appending, first cutting the file back to `valid_len` (drops a torn tail).
    pub fn open(path: &Path, valid_len: u64) -> io::Result<Wal> {
        let mut f = OpenOptions::new().create(true).read(true).write(true).truncate(false).open(path)?;
        f.set_len(valid_len)?;
        f.seek(SeekFrom::Start(valid_len))?;
        f.sync_all()?;
        Ok(Wal { file: f, len: valid_len, broken: None })
    }

    /// Current length of the log.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Set after a failure that left the file in an unknown state: no more writes until reopen.
    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// Append bytes. If the write fails part-way, the file is cut back to where it was.
    pub fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
        if let Some(b) = &self.broken {
            return Err(io::Error::other(b.clone()));
        }
        if let Err(e) = self.file.write_all(bytes) {
            let len = self.len;
            let undo = self.file.set_len(len).and_then(|_| self.file.seek(SeekFrom::Start(len)).map(|_| ()));
            if let Err(u) = undo {
                self.broken = Some(format!("a log write failed ({e}) and could not be undone ({u}); reopen the database"));
            }
            return Err(e);
        }
        self.len += bytes.len() as u64;
        Ok(())
    }

    /// Force everything written so far to disk. After a failed sync nothing more is written:
    /// what reached the disk is unknown, so the database must be reopened (and replays it).
    pub fn sync(&mut self) -> io::Result<()> {
        if let Some(b) = &self.broken {
            return Err(io::Error::other(b.clone()));
        }
        let r = self.file.sync_data();
        if let Err(e) = &r {
            self.broken = Some(format!("forcing the log to disk failed ({e}); reopen the database"));
        }
        r
    }
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".tmp");
    PathBuf::from(s)
}

/// Write `path.tmp` through a buffered writer and force it to disk; returns the temp path.
/// Use `replace` to move it over the target.
pub fn write_temp(path: &Path, fill: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>) -> io::Result<PathBuf> {
    let tmp = tmp_path(path);
    let res = (|| {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
        fill(&mut w)?;
        let f = w.into_inner().map_err(|e| e.into_error())?;
        f.sync_all()
    })();
    match res {
        Ok(()) => Ok(tmp),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// Rename a finished temp file over the target and persist the rename.
pub fn replace(tmp: &Path, path: &Path) -> io::Result<()> {
    std::fs::rename(tmp, path)?;
    if let Some(dir) = path.parent() {
        // Persist the rename itself where the platform allows opening a directory.
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
    }
    Ok(())
}

/// Write a whole file atomically: temp file, fsync, rename over the target.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = write_temp(path, |w| w.write_all(bytes))?;
    replace(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// Read `len` bytes at `pos` without moving any shared cursor (safe from many threads).
pub fn read_at(f: &File, pos: u64, len: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    let mut done = 0;
    while done < len {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(f, &mut buf[done..], pos + done as u64)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(f, &mut buf[done..], pos + done as u64)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"));
        }
        done += n;
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_reads_and_stops_at_damage() {
        let dir = std::env::temp_dir().join(format!("strata-wal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.log");
        let mut buf = Vec::new();
        for i in 0..3u64 {
            Record { body_pos: 0, op: OP_PUT, seq: i + 1, coll: "c".into(), id: i, body: format!("{{\"i\":{i}}}").into_bytes() }.encode(&mut buf);
        }
        let good = buf.len();
        buf.extend_from_slice(&[9, 0, 0, 0, 1, 2]); // torn header
        std::fs::write(&path, &buf).unwrap();
        let r = read_all(&path).unwrap();
        assert_eq!(r.records.len(), 3);
        assert!(r.torn);
        assert_eq!(r.valid_len, good as u64);
        assert_eq!(r.records[2].body, b"{\"i\":2}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
