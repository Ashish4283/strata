// Speed inside the Node process vs the same Strata over HTTP (what an app sees with a database server).
const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const strata = require('./index.js');

const us = (t0, n) => ((Number(process.hrtime.bigint() - t0) / 1e3) / n).toFixed(1);
const now = () => process.hrtime.bigint();
const N = 20000;

(async () => {
  const d1 = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-bench-'));
  const d2 = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-bench-'));
  const db = strata.open(d1);
  const docs = Array.from({ length: 10000 }, (_, i) => ({ text: `case note ${i}: hearing adjourned, the bail application is listed again`, n: i }));
  await db.textIndex('notes', 'text');
  let t = now();
  await db.insert('notes', docs);
  console.log(`insert 10k docs with meaning index   ${us(t, 10000)} µs/doc (in-process, embeddings included)`);
  const out = [];
  t = now(); for (let i = 0; i < N; i++) db.getSync('notes', i % 10000); out.push(['get doc by id', us(t, N)]);
  t = now(); for (let i = 0; i < N; i++) await db.get('notes', i % 10000); const getAsync = us(t, N);
  t = now(); for (let i = 0; i < N; i++) db.kv.setSync(`k${i}`, 'v'); out.push(['kv set', us(t, N)]);
  t = now(); for (let i = 0; i < N; i++) db.kv.getSync(`k${i}`); out.push(['kv get', us(t, N)]);
  t = now(); for (let i = 0; i < 200; i++) await db.search('notes', 'when is the bail hearing', { k: 5 }); out.push(['meaning search, top 5 of 10k', us(t, 200)]);

  // the same over HTTP: strata serve in its own process
  const exe = path.join(__dirname, '..', 'target', 'release', process.platform === 'win32' ? 'strata.exe' : 'strata');
  const srv = spawn(exe, ['serve', d2, '--port', '7391', '--redis-port', '7392'], { stdio: 'ignore' });
  const base = 'http://127.0.0.1:7391';
  const post = (p, b) => fetch(base + p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) }).then((r) => r.json());
  for (let i = 0; i < 100; i++) { try { await fetch(base + '/api/stats'); break; } catch { await new Promise((r) => setTimeout(r, 100)); } }
  await post('/api/index', { coll: 'notes', path: 'text', text: true });
  for (let i = 0; i < docs.length; i += 1000) await post('/api/insert', { coll: 'notes', doc: docs.slice(i, i + 1000) });
  const httpN = 5000;
  const http = {};
  t = now(); for (let i = 0; i < httpN; i++) await (await fetch(`${base}/api/doc?coll=notes&id=${i % 10000}`)).json(); http['get doc by id'] = us(t, httpN);
  t = now(); for (let i = 0; i < httpN; i++) await post('/api/kv', { cmd: ['SET', `k${i}`, 'v'] }); http['kv set'] = us(t, httpN);
  t = now(); for (let i = 0; i < httpN; i++) await post('/api/kv', { cmd: ['GET', `k${i}`] }); http['kv get'] = us(t, httpN);
  t = now(); for (let i = 0; i < 200; i++) await post('/api/search', { coll: 'notes', path: 'text', query: 'when is the bail hearing', k: 5 }); http['meaning search, top 5 of 10k'] = us(t, 200);
  srv.kill();
  console.log('\noperation                         in-process (Sync)   over HTTP   faster');
  for (const [name, v] of out) console.log(`${name.padEnd(34)}${(v + ' µs').padStart(12)}${(http[name] + ' µs').padStart(14)}${(http[name] / v).toFixed(1).padStart(8)}×`);
  console.log(`(async get in-process: ${getAsync} µs; it hands each call to a worker thread)`);
  db.close();
  for (const d of [d1, d2]) fs.rmSync(d, { recursive: true, force: true });
})().catch((e) => { console.error(e); process.exit(1); });
