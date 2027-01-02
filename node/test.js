// Tests for the Node package. Run: node test.js   (STRATA_MODEL=none to test without the model)
const assert = require('assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const strata = require('./index.js');

(async () => {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-node-'));
  try {
    let db = strata.open(d);
    assert.deepEqual(await db.insert('people', [{ name: 'Ada', age: 36 }, { name: 'Alan', age: 41 }]), [0, 1]);
    await db.index('people', 'age');
    assert.deepEqual((await db.find('people', { age: ['>', 40] })).map((r) => r.doc.name), ['Alan']);
    db.updateSync('people', 0, { name: 'Ada', age: 37 });
    assert.deepEqual(db.historySync('people', 0).map((v) => v.doc.age), [36, 37]);
    assert.equal(db.getSync('people', 99), null);
    assert.equal(await db.get('people', 99), null);
    await assert.rejects(db.insert('bad name!', {}), (e) => e.status === 400);
    assert.throws(() => db.insertSync('_kv', { key: 'x' }), (e) => e.status === 403);

    // a second open of the same folder is refused: two writers would mix their logs
    assert.throws(() => strata.open(d), /already open/);

    // vectors and agent memory
    await db.vectorIndex('memories');
    for (let i = 0; i < 200; i++) {
      const a = (i / 200) * 2 * Math.PI;
      db.rememberSync(`memory ${i}`, { embedding: [Math.cos(a), Math.sin(a), 0.1], topic: i % 2 ? 'odd' : 'even' });
    }
    assert.equal((await db.recall([1, 0, 0.1], { k: 3 }))[0].text, 'memory 0');
    assert.ok((await db.recall([1, 0, 0.1], { k: 3, where: { topic: 'odd' } })).every((m) => m.topic === 'odd'));

    // the RAM key-value store
    await db.kv.set('session', 'active', { ex: 60 });
    assert.equal(db.kv.getSync('session'), 'active');
    assert.ok(db.kv.ttlSync('session') > 0);
    assert.equal(await db.kv.incr('hits', 5), 5);
    db.kv.hsetSync('user:1', { name: 'Ada' });
    assert.deepEqual(await db.kv.hgetall('user:1'), { name: 'Ada' });

    // text search: Strata embeds the notes itself (Creative4AI MiniLang if installed)
    const embedder = db.statsSync().embedder;
    await db.remember('The customer asked for a refund on the annual plan', { coll: 'notes', user: 'u1' });
    await db.remember('Password reset link was sent', { coll: 'notes', user: 'u2' });
    await db.remember('Annual plan refunds take five business days', { coll: 'notes', user: 'u1' });
    assert.deepEqual(new Set((await db.recall('refund annual plan', { k: 2, coll: 'notes' })).map((h) => h.user)), new Set(['u1']));
    assert.deepEqual(await db.search('notes', 'weather forecast for Paris', { mode: 'semantic' }), []);
    if (embedder !== 'hash') {
      const [top] = await db.search('notes', 'how do I get my money back', { k: 1, mode: 'semantic' });
      assert.match(top.doc.text, /refund/i);
    }
    // many searches at once run on worker threads; the event loop stays free
    const all = await Promise.all(Array.from({ length: 50 }, () => db.search('notes', 'refund', { k: 1 })));
    assert.ok(all.every((r) => r.length === 1));

    // transactions: all or nothing
    assert.deepEqual(await db.transaction((tx) => { tx.insert('acct', { bal: 100 }); tx.insert('acct', { bal: 0 }); }), [0, 1]);
    await assert.rejects(db.transaction((tx) => { tx.update('acct', 0, { bal: 0 }); tx.delete('acct', 42); }));
    assert.equal(db.getSync('acct', 0).bal, 100);

    for (let i = 0; i < 30; i++) db.insertSync('many', { n: i, even: i % 2 === 0 });
    assert.deepEqual((await db.findAll('many', { even: true }, 4)).map((r) => r.doc.n), Array.from({ length: 15 }, (_, i) => 2 * i));
    assert.equal(await db.exportJsonl('many', path.join(d, 'many.jsonl'), { even: false }), 15);
    db.close();

    db = strata.open(d); // reopen: documents, graphs and RAM keys come back
    assert.equal(db.getSync('people', 0).age, 37);
    assert.equal(db.recallSync([1, 0, 0.1], { k: 1 })[0].text, 'memory 0');
    assert.equal(db.kv.getSync('hits'), '5');
    db.close();
    console.log(`node package: all checks passed (embedder: ${embedder})`);
  } finally {
    fs.rmSync(d, { recursive: true, force: true });
  }
})().catch((e) => { console.error(e); process.exit(1); });
