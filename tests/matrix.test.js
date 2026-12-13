'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { RatingStore } = require('../src/dataset');
const { MatrixFactorization } = require('../src/matrix');
const { Hybrid } = require('../src/hybrid');
const { UserCF } = require('../src/collab');
const { ContentBased } = require('../src/content');
const { evaluate, holdoutSplit, meanBaseline } = require('../src/evaluate');
const { mulberry32 } = require('../src/rng');

/**
 * Synthetic ground truth: 60 users, 40 items, 4 latent taste clusters.
 * Ratings = cluster match (5/2) + user generosity + noise, clamped 1..5.
 * A model that learns anything must beat the mean baseline on holdout.
 */
function syntheticStore(seed = 7) {
  const rand = mulberry32(seed);
  const store = new RatingStore();
  const genres = ['sci-fi space', 'romance love', 'crime noir', 'comedy slapstick'];
  for (let i = 0; i < 40; i++) {
    store.addItem('item' + i, { title: 'item' + i, tags: genres[i % 4] });
  }
  for (let u = 0; u < 60; u++) {
    const taste = u % 4;
    const generosity = rand() * 0.8 - 0.4;
    for (let i = 0; i < 40; i++) {
      if (rand() < 0.45) continue; // ~55% density
      const base = i % 4 === taste ? 4.6 : 2.2;
      const rating = Math.round(Math.min(5, Math.max(1, base + generosity + (rand() - 0.5))));
      store.addRating('user' + u, 'item' + i, rating);
    }
  }
  return store;
}

test('matrix factorization training reduces RMSE and is reproducible', () => {
  const store = syntheticStore();
  const a = new MatrixFactorization(store, { factors: 8, epochs: 40, seed: 1 }).train();
  const b = new MatrixFactorization(store, { factors: 8, epochs: 40, seed: 1 }).train();
  assert.ok(a.history.length >= 2);
  assert.ok(a.history[a.history.length - 1].rmse < a.history[0].rmse);
  assert.ok(a.history[a.history.length - 1].rmse < 0.8);
  assert.equal(a.predict('user0', 'item1'), b.predict('user0', 'item1'));
});

test('MF recommendations favour the user taste cluster', () => {
  const store = syntheticStore();
  // Remove a few in-cluster ratings so there is something to recommend.
  const sparse = new RatingStore();
  for (const [id, meta] of store.items) sparse.addItem(id, meta);
  for (const e of store.entries()) {
    if (e.userId === 'user0' && ['item0', 'item4', 'item8'].includes(e.itemId)) continue;
    sparse.addRating(e.userId, e.itemId, e.rating);
  }
  const mf = new MatrixFactorization(sparse, { factors: 8, epochs: 50, seed: 3 }).train();
  const top = mf.recommend('user0', 3).map((r) => r.itemId);
  assert.ok(top.every((id) => Number(id.slice(4)) % 4 === 0), `expected sci-fi cluster, got ${top}`);
});

test('MF serialises and restores identical predictions', () => {
  const store = syntheticStore();
  const mf = new MatrixFactorization(store, { factors: 6, epochs: 20, seed: 5 }).train();
  const restored = MatrixFactorization.fromJSON(store, JSON.parse(JSON.stringify(mf.toJSON())));
  assert.equal(restored.predict('user1', 'item2'), mf.predict('user1', 'item2'));
  assert.deepEqual(restored.recommend('user1', 5), mf.recommend('user1', 5));
});

test('holdout split is seeded, disjoint and complete', () => {
  const store = syntheticStore();
  const a = holdoutSplit(store, { seed: 9 });
  const b = holdoutSplit(store, { seed: 9 });
  assert.deepEqual(a.test, b.test);
  assert.equal(a.train.count + a.test.length, store.count);
  for (const t of a.test) assert.equal(a.train.rating(t.userId, t.itemId), undefined);
});

test('every model beats the mean baseline on holdout RMSE', () => {
  const store = syntheticStore();
  const baseline = evaluate(store, (train) => meanBaseline(train), { seed: 11 });
  const models = {
    usercf: (train) => new UserCF(train),
    content: (train) => new ContentBased(train),
    mf: (train) => new MatrixFactorization(train, { factors: 8, epochs: 50, seed: 2 }).train(),
  };
  for (const [name, make] of Object.entries(models)) {
    const result = evaluate(store, make, { seed: 11 });
    assert.ok(result.rmse < baseline.rmse, `${name} rmse ${result.rmse} !< baseline ${baseline.rmse}`);
    assert.ok(result['precision@10'] > 0, `${name} should rank some relevant items`);
  }
});

test('hybrid blends weights and sees content-only items', () => {
  const store = syntheticStore();
  store.addItem('brand-new', { title: 'brand-new', tags: 'sci-fi space opera' });
  const hybrid = new Hybrid(store, [
    { model: new UserCF(store), weight: 1 },
    { model: new ContentBased(store), weight: 3 },
  ]);
  assert.equal(hybrid.parts[1].weight, 0.75);
  const recs = hybrid.recommend('user0', 10).map((r) => r.itemId);
  assert.ok(recs.includes('brand-new'), 'content part should surface the unrated item');
  assert.throws(() => new Hybrid(store, []), /at least one/);
});
