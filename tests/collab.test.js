'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { RatingStore } = require('../src/dataset');
const { UserCF, ItemCF, pearson, cosine } = require('../src/collab');
const { ContentBased, tokenize } = require('../src/content');

/** Two taste clusters: sci-fi fans and romance fans. */
function clusterStore() {
  const s = new RatingStore();
  const scifi = ['dune', 'alien', 'blade', 'matrix'];
  const romance = ['notebook', 'titanic', 'amelie', 'casablanca'];
  for (const id of scifi) s.addItem(id, { title: id, tags: 'sci-fi space future' });
  for (const id of romance) s.addItem(id, { title: id, tags: 'romance love drama' });
  const rate = (u, items, r) => items.forEach((i, j) => s.addRating(u, i, r[j % r.length]));
  rate('alice', scifi.slice(0, 3), [5, 5, 4]);
  rate('alice', romance.slice(0, 3), [1, 2, 1]);
  rate('bob', scifi, [5, 4, 5, 5]);
  rate('bob', romance, [1, 1, 2, 1]);
  rate('carol', romance, [5, 5, 4, 5]);
  rate('carol', scifi, [1, 2, 1, 1]);
  rate('dave', romance.slice(0, 3), [5, 4, 5]);
  rate('dave', scifi.slice(0, 3), [2, 1, 2]);
  return s;
}

test('pearson and cosine basics', () => {
  assert.ok(Math.abs(pearson([[1, 2], [2, 4], [3, 6]]) - 1) < 1e-9);
  assert.ok(Math.abs(pearson([[1, 6], [2, 4], [3, 2]]) + 1) < 1e-9);
  assert.equal(pearson([[5, 5], [5, 5]]), 0); // zero variance
  assert.ok(Math.abs(cosine([[3, 4], [4, 3]]) - 24 / 25) < 1e-9);
});

test('user CF finds same-taste neighbours and predicts in-cluster', () => {
  const cf = new UserCF(clusterStore());
  const neighbours = cf.nearestNeighbors('alice');
  assert.equal(neighbours[0].userId, 'bob');
  assert.ok(cf.predict('alice', 'matrix') > 4);
  assert.ok(cf.predict('alice', 'casablanca') < 2.5);
  const recs = cf.recommend('alice', 2);
  assert.equal(recs[0].itemId, 'matrix');
});

test('item CF similar items stay inside the cluster', () => {
  const cf = new ItemCF(clusterStore());
  const similar = cf.similarItems('dune', 3).map((x) => x.itemId);
  assert.ok(similar.every((id) => ['alien', 'blade', 'matrix'].includes(id)));
  assert.ok(cf.predict('dave', 'casablanca') > 4);
  assert.equal(cf.recommend('dave', 1)[0].itemId, 'casablanca');
});

test('known ratings are returned verbatim; cold users get popularity', () => {
  const store = clusterStore();
  const cf = new UserCF(store);
  assert.equal(cf.predict('alice', 'dune'), 5);
  const cold = cf.recommend('nobody', 3);
  assert.equal(cold.length, 3);
  assert.ok(cold.every((r) => store.hasItem(r.itemId)));
  const coldPredict = cf.predict('nobody', 'dune');
  assert.ok(coldPredict >= 1 && coldPredict <= 5);
});

test('recommendations never include already-rated items', () => {
  const store = clusterStore();
  for (const model of [new UserCF(store), new ItemCF(store), new ContentBased(store)]) {
    for (const rec of model.recommend('alice', 10)) {
      assert.equal(store.rating('alice', rec.itemId), undefined);
    }
  }
});

test('content model recommends by vocabulary, not co-ratings', () => {
  const store = clusterStore();
  store.addItem('arrival', { title: 'arrival', tags: 'sci-fi space language future' });
  store.addItem('pride', { title: 'pride', tags: 'romance love period drama' });
  const content = new ContentBased(store);
  const aliceRecs = content.recommend('alice', 3).map((r) => r.itemId);
  assert.ok(['matrix', 'arrival'].includes(aliceRecs[0]), `alice top: ${aliceRecs}`);
  assert.ok(aliceRecs.indexOf('arrival') < aliceRecs.indexOf('pride') || !aliceRecs.includes('pride'));
  assert.equal(content.recommend('carol', 1)[0].itemId, 'pride');
  assert.equal(content.similarItems('dune', 1)[0].score > 0.5, true);
});

test('tokenizer drops stopwords and punctuation', () => {
  assert.deepEqual(tokenize('The Quick, brown-fox!'), ['quick', 'brown', 'fox']);
});
