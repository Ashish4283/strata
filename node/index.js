'use strict';
/**
 * Creative4AI Strata for Node.js: an AI-native database that runs inside your Node process.
 *
 *   const strata = require('@creative4ai/strata');
 *   const db = strata.open('data');                  // { durable: true } fsyncs every write
 *   const id = await db.insert('cases', { court: 'Bombay HC' });
 *   db.getSync('cases', id);                          // every method also has a Sync form
 *   await db.textIndex('law', 'text');
 *   await db.search('law', 'can I get bail', { k: 5 });
 *   await db.kv.set('session:42', 'active', { ex: 3600 });
 *
 * Async methods run on Node's worker threads, so a search never blocks the event loop; the Sync
 * forms cost a few microseconds and suit hot paths (reads, key-value). One folder may be open in
 * one process at a time; to share a database between processes, run `strata serve`.
 */
const fs = require('fs');
const path = require('path');

const MODEL_FILE = 'creative4ai-minilang.smod';
const LIB = { win32: 'strata.dll', darwin: 'libstrata.dylib' }[process.platform] || 'libstrata.so';
let addon = null;

function load() {
  if (addon) return addon;
  if (!process.env.STRATA_MODEL) {
    // The model ships separately: the @creative4ai/minilang package, a file next to this one, or ../models.
    let fromPackage = null;
    try { fromPackage = require(require.resolve('@creative4ai/minilang', { paths: [process.cwd(), __dirname] })).path; } catch { /* not installed */ }
    for (const m of [fromPackage, path.join(__dirname, MODEL_FILE), path.join(__dirname, '..', 'models', MODEL_FILE)]) {
      if (m && fs.existsSync(m)) { process.env.STRATA_MODEL = m; break; }
    }
  }
  const tried = [process.env.STRATA_NODE, path.join(__dirname, 'strata.node'), path.join(__dirname, '..', 'target', 'release', LIB)].filter(Boolean);
  for (const p of tried) {
    if (!fs.existsSync(p)) continue;
    const m = { exports: {} };
    process.dlopen(m, p);
    if (typeof m.exports.callAsync !== 'function') throw new Error(`${p} is not a Strata build with Node support (0.6 or later)`);
    return (addon = m.exports);
  }
  throw new Error(`cannot find strata.node (looked at ${tried.join(', ')}): run \`npm run build\` or set STRATA_NODE`);
}

class StrataError extends Error {
  constructor(status, message) {
    super(`${message} (${status})`);
    this.name = 'StrataError';
    this.status = status;
  }
}

function parse(raw) {
  const i = raw.indexOf('\n');
  const status = Number(raw.slice(0, i));
  const out = JSON.parse(raw.slice(i + 1));
  if (status !== 200) throw new StrataError(status, out.error || 'error');
  return out;
}

/** {age: 40} means age = 40; {age: ['>', 40]} uses an operator; an array of {path, op, value} passes through. */
function filters(where) {
  if (!where) return [];
  if (Array.isArray(where)) return where;
  return Object.entries(where).map(([p, c]) => (Array.isArray(c) && c.length === 2 && typeof c[0] === 'string' ? { path: p, op: c[0], value: c[1] } : { path: p, op: '=', value: c }));
}

const enc = encodeURIComponent;
const int = (x) => {
  const n = Number(x);
  if (!Number.isInteger(n) || n < 0) throw new TypeError(`expected an id (a whole number), got ${x}`);
  return n;
};
const rows = (r) => r.rows.map((x) => ('score' in x ? { id: x.id, score: x.score, doc: x.doc } : { id: x.id, doc: x.doc }));
const open = new Set();

/** Give every operation an async form (`name`) and a sync one (`nameSync`) from one description. */
function define(proto, name, build, call = (self) => self) {
  proto[name] = function (...a) {
    const { m, t, b, out = (r) => r, missing } = build.apply(this, a);
    return call(this)._async(m, t, b).then(out, (e) => {
      if (missing !== undefined && e.status === 404) return missing;
      throw e;
    });
  };
  proto[name + 'Sync'] = function (...a) {
    const { m, t, b, out = (r) => r, missing } = build.apply(this, a);
    let r;
    try {
      r = call(this)._sync(m, t, b);
    } catch (e) {
      if (missing !== undefined && e.status === 404) return missing;
      throw e;
    }
    return out(r);
  };
}

class Strata {
  constructor(dir, { durable = false } = {}) {
    this._id = load().open(String(dir), durable ? 1 : 0);
    this.dir = String(dir);
    this.kv = new KV(this);
    open.add(this);
  }
  _sync(m, t, b) {
    if (this._id === null) throw new StrataError(500, 'database is closed');
    return parse(addon.call(this._id, m, t, b === undefined ? '' : JSON.stringify(b)));
  }
  _async(m, t, b) {
    if (this._id === null) return Promise.reject(new StrataError(500, 'database is closed'));
    return addon.callAsync(this._id, m, t, b === undefined ? '' : JSON.stringify(b)).then(parse);
  }
  /** Save the key-value store and vector graphs, and free the folder. */
  close() {
    if (this._id === null) return;
    addon.close(this._id);
    this._id = null;
    open.delete(this);
  }
}

const P = Strata.prototype;
define(P, 'insert', (coll, doc) => ({ m: 'POST', t: '/api/insert', b: { coll, doc }, out: (r) => ('ids' in r ? r.ids : r.id) }));
define(P, 'get', (coll, id) => ({ m: 'GET', t: `/api/doc?coll=${enc(coll)}&id=${int(id)}`, out: (r) => r.doc, missing: null }));
define(P, 'update', (coll, id, doc) => ({ m: 'POST', t: '/api/update', b: { coll, id: int(id), doc }, out: () => undefined }));
define(P, 'delete', (coll, id) => ({ m: 'POST', t: '/api/delete', b: { coll, id: int(id) }, out: (r) => r.deleted }));
define(P, 'find', (coll, where, { limit = 100, after } = {}) => ({ m: 'POST', t: '/api/find', b: { coll, filters: filters(where), limit, ...(after === undefined ? {} : { after: int(after) }) }, out: rows }));
define(P, 'nearest', (coll, vector, { k = 5, path = 'embedding', where } = {}) => ({ m: 'POST', t: '/api/nearest', b: { coll, path, vector: Array.from(vector, Number), k, filters: filters(where) }, out: rows }));
define(P, 'index', (coll, path) => ({ m: 'POST', t: '/api/index', b: { coll, path }, out: () => undefined }));
define(P, 'vectorIndex', (coll, path = 'embedding') => ({ m: 'POST', t: '/api/index', b: { coll, path, vector: true }, out: () => undefined }));
define(P, 'textIndex', (coll, path = 'text') => ({ m: 'POST', t: '/api/index', b: { coll, path, text: true }, out: () => undefined }));
define(P, 'embed', (text) => ({ m: 'POST', t: '/api/embed', b: Array.isArray(text) ? { texts: text } : { text }, out: (r) => (Array.isArray(text) ? r.vectors : r.vectors[0]) }));
define(P, 'search', (coll, query, { k = 10, path = 'text', mode = 'hybrid', vector, vectorPath = 'embedding', where, minScore } = {}) => ({
  m: 'POST', t: '/api/search',
  b: { coll, path, query, k, mode, filters: filters(where), vector_path: vectorPath, ...(vector ? { vector: Array.from(vector, Number) } : {}), ...(minScore === undefined ? {} : { min_score: minScore }) },
  out: rows,
}));
define(P, 'history', (coll, id) => ({ m: 'GET', t: `/api/history?coll=${enc(coll)}&id=${int(id)}`, out: (r) => r.map((x) => ({ seq: x.seq, doc: x.doc })) }));
define(P, 'asOf', (coll, id, seq) => ({ m: 'GET', t: `/api/asof?coll=${enc(coll)}&id=${int(id)}&seq=${int(seq)}`, out: (r) => r.doc }));
define(P, 'collections', () => ({ m: 'GET', t: '/api/collections' }));
define(P, 'stats', () => ({ m: 'GET', t: '/api/stats' }));
define(P, 'compact', () => ({ m: 'POST', t: '/api/compact', b: {}, out: () => undefined }));
/** Several writes, all or nothing: [{op: 'insert', coll, doc}, {op: 'update', coll, id, doc}, {op: 'delete', coll, id}]. */
define(P, 'batch', (writes) => ({ m: 'POST', t: '/api/batch', b: { writes }, out: (r) => r.ids }));

/** `await db.transaction(tx => { tx.insert(...); tx.update(...) })`: all or nothing; returns the ids. */
P.transaction = async function (fn) { const w = collect(fn); return w.length ? this.batch(w) : []; };
P.transactionSync = function (fn) { const w = collect(fn); return w.length ? this.batchSync(w) : []; };
function collect(fn) {
  const writes = [];
  fn({
    insert: (coll, doc) => writes.push({ op: 'insert', coll, doc }),
    update: (coll, id, doc) => writes.push({ op: 'update', coll, id: int(id), doc }),
    delete: (coll, id) => writes.push({ op: 'delete', coll, id: int(id) }),
  });
  return writes;
}

/** Every document matching `where`, page by page. */
P.findAll = async function (coll, where, batch = 1000) {
  const all = [];
  for (let after; ;) {
    const page = await this.find(coll, where, { limit: batch, after });
    all.push(...page);
    if (page.length < batch) return all;
    after = page[page.length - 1].id;
  }
};
P.findAllSync = function (coll, where, batch = 1000) {
  const all = [];
  for (let after; ;) {
    const page = this.findSync(coll, where, { limit: batch, after });
    all.push(...page);
    if (page.length < batch) return all;
    after = page[page.length - 1].id;
  }
};

// Agent memory: store and recall by meaning, no setup.
const strip = ({ embedding, ...d }) => d;
P.remember = async function (text, { embedding, coll = 'memories', ...meta } = {}) {
  await this.textIndex(coll, 'text');
  if (embedding) await this.vectorIndex(coll, 'embedding');
  return this.insert(coll, { text, at: Date.now() / 1000, ...meta, ...(embedding ? { embedding: Array.from(embedding, Number) } : {}) });
};
P.rememberSync = function (text, { embedding, coll = 'memories', ...meta } = {}) {
  this.textIndexSync(coll, 'text');
  if (embedding) this.vectorIndexSync(coll, 'embedding');
  return this.insertSync(coll, { text, at: Date.now() / 1000, ...meta, ...(embedding ? { embedding: Array.from(embedding, Number) } : {}) });
};
P.recall = async function (query, { k = 5, coll = 'memories', where, embedding, minScore } = {}) {
  if (typeof query !== 'string') return (await this.nearest(coll, query, { k, where })).map((r) => ({ id: r.id, score: r.score, ...strip(r.doc) }));
  await this.textIndex(coll, 'text');
  return (await this.search(coll, query, { k, where, vector: embedding, minScore })).map((r) => ({ id: r.id, score: r.score, ...strip(r.doc) }));
};
P.recallSync = function (query, { k = 5, coll = 'memories', where, embedding, minScore } = {}) {
  if (typeof query !== 'string') return this.nearestSync(coll, query, { k, where }).map((r) => ({ id: r.id, score: r.score, ...strip(r.doc) }));
  this.textIndexSync(coll, 'text');
  return this.searchSync(coll, query, { k, where, vector: embedding, minScore }).map((r) => ({ id: r.id, score: r.score, ...strip(r.doc) }));
};
/** Record one step an agent took: what it saw, what it did, what it got. */
P.logStep = function (episode, step, observation, action, reward = 0, { coll = 'experience', ...extra } = {}) {
  return this.insert(coll, { episode, step, observation, action, reward, at: Date.now() / 1000, ...extra });
};
/** Write a collection (optionally filtered) as JSON Lines for training; returns the rows written. */
P.exportJsonl = async function (coll, outPath, where) {
  const docs = await this.findAll(coll, where);
  await fs.promises.writeFile(outPath, docs.map((r) => JSON.stringify(r.doc)).join('\n') + (docs.length ? '\n' : ''));
  return docs.length;
};

/** The Redis-style RAM store; `db.kv.command('ZADD', ...)` sends any command. */
class KV {
  constructor(db) { this._db = db; }
}
const K = KV.prototype;
const cmd = (args, out = (r) => r) => ({ m: 'POST', t: '/api/kv', b: { cmd: args.map(String) }, out: (r) => out(r.result) });
const kv = (name, build) => define(K, name, build, (self) => self._db);
kv('command', (...args) => cmd(args));
kv('get', (key) => cmd(['GET', key]));
kv('set', (key, value, { ex, px } = {}) => cmd(['SET', key, typeof value === 'string' ? value : JSON.stringify(value), ...(ex !== undefined ? ['EX', ex] : px !== undefined ? ['PX', px] : [])], () => undefined));
kv('incr', (key, by = 1) => cmd(['INCRBY', key, by], Number));
kv('del', (...keys) => cmd(['DEL', ...keys], Number));
kv('expire', (key, seconds) => cmd(['EXPIRE', key, seconds], Boolean));
kv('ttl', (key) => cmd(['TTL', key], Number));
kv('keys', (pattern = '*') => cmd(['KEYS', pattern]));
kv('lpush', (key, ...v) => cmd(['LPUSH', key, ...v], Number));
kv('rpush', (key, ...v) => cmd(['RPUSH', key, ...v], Number));
kv('lpop', (key) => cmd(['LPOP', key]));
kv('lrange', (key, start = 0, stop = -1) => cmd(['LRANGE', key, start, stop]));
kv('hset', (key, obj) => cmd(['HSET', key, ...Object.entries(obj).flat()], Number));
kv('hget', (key, field) => cmd(['HGET', key, field]));
kv('hgetall', (key) => cmd(['HGETALL', key], (flat) => Object.fromEntries(flat.flatMap((_, i) => (i % 2 ? [] : [[flat[i], flat[i + 1]]])))));
kv('save', () => cmd(['SAVE'], () => undefined));

// Save on a normal exit. (On a kill, key-value writes of the last 10 s may be lost; documents are already on disk.)
process.on('exit', () => { for (const db of open) { try { db.close(); } catch { /* already closing */ } } });

module.exports = { open: (dir, opts) => new Strata(dir, opts), Strata, StrataError, filters };
