'use strict';
const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { RatingStore } = require('../src/dataset');
const { Engine } = require('../src/engine');
const { createServer } = require('../src/server');
const { mulberry32 } = require('../src/rng');

function demoEngine() {
  const rand = mulberry32(4);
  const store = new RatingStore();
  const genres = ['sci-fi space', 'romance love', 'crime noir'];
  for (let i = 0; i < 30; i++) store.addItem('m' + i, { title: 'Movie ' + i, tags: genres[i % 3] });
  for (let u = 0; u < 30; u++) {
    for (let i = 0; i < 30; i++) {
      if (rand() < 0.4) continue;
      const base = i % 3 === u % 3 ? 4.7 : 2.1;
      store.addRating('u' + u, 'm' + i, Math.round(Math.min(5, Math.max(1, base + rand() - 0.5))));
    }
  }
  return new Engine(store, { mf: { factors: 8, epochs: 30, seed: 2 } });
}

let server;
let base;
before(async () => {
  server = createServer(demoEngine());
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${server.address().port}`;
});
after(() => server.close());

test('health and stats', async () => {
  assert.deepEqual(await (await fetch(base + '/health')).json(), { status: 'ok' });
  const stats = await (await fetch(base + '/stats')).json();
  assert.equal(stats.users, 30);
  assert.ok(stats.ratings > 300);
});

test('recommend, predict and similar over HTTP', async () => {
  const rec = await (await fetch(base + '/recommend/u0?k=5&model=mf')).json();
  assert.equal(rec.recommendations.length, 5);
  assert.ok(rec.recommendations[0].title.startsWith('Movie'));
  const pred = await (await fetch(base + '/predict/u0/m1?model=usercf')).json();
  assert.ok(pred.predictedRating >= 1 && pred.predictedRating <= 5);
  const sim = await (await fetch(base + '/similar/m0?k=3&model=content')).json();
  assert.ok(sim.similar.length > 0);
});

test('posting a rating and an item updates the engine', async () => {
  const item = await fetch(base + '/items', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ itemId: 'new1', title: 'New Space Film', tags: 'sci-fi space' }),
  });
  assert.equal(item.status, 201);
  const rating = await fetch(base + '/ratings', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ userId: 'u0', itemId: 'new1', rating: 5 }),
  });
  assert.equal(rating.status, 201);
  const pred = await (await fetch(base + '/predict/u0/new1')).json();
  assert.equal(pred.predictedRating, 5);
});

test('bad model and unknown route are clean errors', async () => {
  const bad = await fetch(base + '/recommend/u0?model=nope');
  assert.equal(bad.status, 400);
  assert.match((await bad.json()).error, /unknown model/);
  assert.equal((await fetch(base + '/nope')).status, 404);
  const badRating = await fetch(base + '/ratings', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ userId: 'u0', itemId: 'm0', rating: 99 }),
  });
  assert.equal(badRating.status, 400);
});

test('evaluate endpoint reports model vs baseline', async () => {
  const result = await (await fetch(base + '/evaluate?model=mf&k=5')).json();
  assert.ok(result.rmse < result.baselineRmse);
  assert.ok(result.testRatings > 0);
});

test('engine save/load round-trips dataset and factors', () => {
  const engine = demoEngine();
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'recolab-')), 'model.json');
  engine.save(file);
  const loaded = Engine.load(file);
  assert.equal(loaded.store.count, engine.store.count);
  assert.deepEqual(loaded.recommend('u1', 5, 'mf'), engine.recommend('u1', 5, 'mf'));
  assert.throws(() => engine.model('nope'), /unknown model/);
});
