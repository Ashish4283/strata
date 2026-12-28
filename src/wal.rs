//! Write-ahead log: every change is appended as a checksummed record before it is applied.
//!
//! Record on disk: `[len: u32 LE][crc32(payload): u32 LE][payload: len bytes]`.
//! Payload: `[op: u8][seq: u64][coll_len: u16][coll][id: u64][body_len: u32][body]`.
//! On recovery a short or checksum-failing record ends the log: it is a write torn by a crash,
//! and everything after it is cut off (never served).

use crate::crc::crc32;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const OP_PUT: u8 = 1;
pub const OP_DELETE: u8 = 2;
pub const OP_INDEX: u8 = 3;
const MAX_RECORD: u32 = 64 << 20; // 64 MiB per record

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

    pub fn encode(&self, out: &mut Vec<u8>) {
        let mut p = Vec::with_capacity(1 + 8 + 2 + self.coll.len() + 8 + 4 + self.body.len());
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
            let s = p.get(*i..*i + n)?;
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

/// What reading a log found.
pub struct Replay {
    pub records: Vec<Record>,
    /// Byte length of the valid prefix.
    pub valid_len: u64,
    /// True when a torn or corrupt tail was found (and should be cut off).
    pub torn: bool,
}

pub fn read_all(path: &Path) -> io::Result<Replay> {
    let mut buf = Vec::new();
    match File::open(path) {
        Ok(mut f) => {
            f.read_to_end(&mut buf)?;
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let mut records = Vec::new();
    let mut i = 0usize;
    let mut torn = false;
    while i < buf.len() {
        let Some(h) = buf.get(i..i + 8) else { torn = true; break };
        let len = u32::from_le_bytes(h[0..4].try_into().unwrap());
        let crc = u32::from_le_bytes(h[4..8].try_into().unwrap());
        if len > MAX_RECORD {
            torn = true;
            break;
        }
        let Some(p) = buf.get(i + 8..i + 8 + len as usize) else { torn = true; break };
        if crc32(p) != crc {
            torn = true;
            break;
        }
        match Record::decode(p) {
            Some(mut r) => {
                r.body_pos = i as u64 + r.body_offset();
                records.push(r)
            }
            None => {
                torn = true;
                break;
            }
        }
        i += 8 + len as usize;
    }
    Ok(Replay { records, valid_len: i as u64, torn })
}

/// An open log, appended to.
pub struct Wal {
    file: BufWriter<File>,
    len: u64,
}

impl Wal {
    /// Open for appending, first cutting the file back to `valid_len` (drops a torn tail).
    pub fn open(path: &Path, valid_len: u64) -> io::Result<Wal> {
        let f = OpenOptions::new().create(true).read(true).write(true).open(path)?;
        f.set_len(valid_len)?;
        let mut f = f;
        f.seek(SeekFrom::End(0))?;
        f.sync_all()?;
        Ok(Wal { file: BufWriter::with_capacity(1 << 20, f), len: valid_len })
    }

    /// Current length of the log, including buffered bytes.
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.file.write_all(bytes)?;
        self.len += bytes.len() as u64;
        Ok(())
    }

    /// Flush to the OS and force to disk.
    pub fn sync(&mut self) -> io::Result<()> {
        self.file.flush()?;
        self.file.get_ref().sync_data()
    }

    /// Flush to the OS only (survives a process crash, not a power cut).
    pub fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

/// Write a whole file atomically: temp file, fsync, rename over the target.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    if let Some(dir) = path.parent() {
        // Persist the rename itself where the platform allows opening a directory.
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
    }
    Ok(())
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
