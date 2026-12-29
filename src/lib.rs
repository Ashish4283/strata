//! Creative4AI Strata, prototype 0.4: an AI-native document database written from scratch.
//!
//! No third-party crates: our own JSON codec, CRC-32, write-ahead log, crash recovery,
//! versioned documents (read any past version), secondary indexes on JSON paths and
//! vector search. See docs: the Strata design document (milestones M1-M3, early cut).

pub mod crc;
pub mod db;
pub mod hnsw;
pub mod json;
pub mod kv;
pub mod model;
pub mod server;
pub mod text;
pub mod wal;

pub use db::{Db, Durability, Filter, Op, SearchMode, Write};
pub use json::Value;
pub use kv::{DocCache, Kv};
