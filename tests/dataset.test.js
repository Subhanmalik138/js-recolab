'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { RatingStore, parseRatings, parseItems, storeFromText } = require('../src/dataset');
const { mulberry32, shuffle } = require('../src/rng');

test('store tracks means, counts and overwrites', () => {
  const s = new RatingStore();
  s.addRating('u1', 'i1', 5).addRating('u1', 'i2', 3).addRating('u2', 'i1', 4);
  assert.equal(s.count, 3);
  assert.equal(s.globalMean, 4);
  assert.equal(s.userMean('u1'), 4);
  assert.equal(s.itemMean('i1'), 4.5);
  s.addRating('u1', 'i1', 1); // overwrite, not a new rating
  assert.equal(s.count, 3);
  assert.equal(s.rating('u1', 'i1'), 1);
  assert.equal(s.globalMean, 8 / 3);
});

test('numeric and string ids address the same entity', () => {
  const s = new RatingStore();
  s.addRating(7, 42, 4);
  assert.equal(s.rating('7', '42'), 4);
  assert.ok(s.hasUser(7) && s.hasItem('42'));
});

test('out-of-range ratings are rejected', () => {
  const s = new RatingStore();
  assert.throws(() => s.addRating('u', 'i', 6), /outside/);
  assert.throws(() => s.addRating('u', 'i', 'x'), /outside/);
});

test('popular() shrinks one-rating wonders toward the mean', () => {
  const s = new RatingStore();
  s.addRating('a', 'one-hit', 5);
  for (let i = 0; i < 20; i++) s.addRating('u' + i, 'beloved', i % 2 ? 5 : 4);
  for (let i = 0; i < 20; i++) s.addRating('u' + i, 'filler', 2);
  const top = s.popular(2);
  assert.equal(top[0].itemId, 'beloved');
  assert.ok(top[0].score > s.itemScore('one-hit'));
});

test('CSV ratings: header, MovieLens shape, quoted fields', () => {
  const rows = parseRatings('userId,movieId,rating,timestamp\n1,10,4.5,964982703\n"2","11",3,964982704\n');
  assert.deepEqual(rows, [
    { userId: '1', itemId: '10', rating: 4.5 },
    { userId: '2', itemId: '11', rating: 3 },
  ]);
  assert.deepEqual(parseRatings('u1,i1,5'), [{ userId: 'u1', itemId: 'i1', rating: 5 }]);
});

test('bad CSV rows throw with a line number', () => {
  assert.throws(() => parseRatings('userId,itemId,rating\nu1,i1,banana'), /line 2/);
  assert.throws(() => parseRatings('u1,i1'), /line 1/);
});

test('JSON ratings and items round-trip through the store', () => {
  const store = storeFromText(
    JSON.stringify([{ userId: 'u1', itemId: 'i1', rating: 5 }]),
    JSON.stringify([{ itemId: 'i1', title: 'Dune', tags: ['sci-fi', 'desert'] }])
  );
  assert.equal(store.items.get('i1').title, 'Dune');
  assert.match(store.items.get('i1').text, /sci-fi desert/);
  const restored = RatingStore.fromJSON(JSON.parse(JSON.stringify(store.toJSON())));
  assert.equal(restored.rating('u1', 'i1'), 5);
  assert.equal(restored.items.get('i1').title, 'Dune');
});

test('CSV items keep commas inside quoted titles', () => {
  const items = parseItems('itemId,title,tags\n1,"Paris, Texas",drama road\n');
  assert.equal(items[0].title, 'Paris, Texas');
  assert.equal(items[0].tags, 'drama road');
});

test('seeded rng and shuffle are reproducible', () => {
  const a = shuffle([1, 2, 3, 4, 5, 6, 7, 8], mulberry32(42));
  const b = shuffle([1, 2, 3, 4, 5, 6, 7, 8], mulberry32(42));
  assert.deepEqual(a, b);
  assert.deepEqual([...a].sort((x, y) => x - y), [1, 2, 3, 4, 5, 6, 7, 8]);
});
