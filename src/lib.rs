//! Creative4AI Strata, prototype 0.6: an AI-native document database written from scratch.
//!
//! No third-party crates: our own JSON codec, CRC-32, write-ahead log, crash recovery,
//! versioned documents (read any past version), secondary indexes on JSON paths, text and
//! vector search, and a built-in embedding model runtime (Creative4AI MiniLang).

pub mod crc;
pub mod db;
pub mod hnsw;
pub mod json;
pub mod kv;
pub mod model;
pub mod node;
pub mod server;
pub mod text;
pub mod wal;

pub use db::{Db, Durability, Filter, Op, SearchMode, SearchQuery, Write};
pub use json::Value;
pub use kv::{DocCache, Kv};
