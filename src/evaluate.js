'use strict';

const { RatingStore } = require('./dataset');
const { mulberry32, shuffle } = require('./rng');

/**
 * Offline evaluation with a seeded per-user holdout.
 *
 * Each user with at least `minRatings` ratings contributes a fraction of
 * them to the test set, so every evaluated user still exists in training
 * (a global split would mostly measure cold-start fallback). Reports
 * rating accuracy (RMSE/MAE) and ranking quality (precision@k, recall@k
 * against held-out items rated at or above `relevanceThreshold`).
 */
function holdoutSplit(store, { testRatio = 0.2, seed = 42, minRatings = 5 } = {}) {
  const rand = mulberry32(seed);
  const train = new RatingStore({ minRating: store.minRating, maxRating: store.maxRating });
  for (const [itemId, meta] of store.items) train.addItem(itemId, meta);
  const test = [];
  for (const userId of store.userIds()) {
    const entries = [...store.userRatings(userId).entries()]
      .map(([itemId, rating]) => ({ userId, itemId, rating }));
    shuffle(entries, rand);
    const holdCount = entries.length >= minRatings
      ? Math.max(1, Math.round(entries.length * testRatio))
      : 0;
    entries.forEach((entry, i) => {
      if (i < holdCount) test.push(entry);
      else train.addRating(entry.userId, entry.itemId, entry.rating);
    });
  }
  return { train, test };
}

/**
 * @param store full RatingStore
 * @param makeModel (trainStore) => model with predict/recommend
 */
function evaluate(store, makeModel, { k = 10, relevanceThreshold = 4, ...splitOptions } = {}) {
  const { train, test } = holdoutSplit(store, splitOptions);
  const model = makeModel(train);
  let squared = 0, absolute = 0;
  const relevantByUser = new Map();
  for (const { userId, itemId, rating } of test) {
    const predicted = model.predict(userId, itemId);
    squared += (predicted - rating) ** 2;
    absolute += Math.abs(predicted - rating);
    if (rating >= relevanceThreshold) {
      if (!relevantByUser.has(userId)) relevantByUser.set(userId, new Set());
      relevantByUser.get(userId).add(itemId);
    }
  }
  let precisionSum = 0, recallSum = 0, rankedUsers = 0;
  for (const [userId, relevant] of relevantByUser) {
    const recommended = model.recommend(userId, k).map((r) => r.itemId);
    const hits = recommended.filter((id) => relevant.has(id)).length;
    precisionSum += hits / k;
    recallSum += hits / relevant.size;
    rankedUsers++;
  }
  return {
    testRatings: test.length,
    trainRatings: train.count,
    rmse: test.length ? Math.sqrt(squared / test.length) : null,
    mae: test.length ? absolute / test.length : null,
    [`precision@${k}`]: rankedUsers ? precisionSum / rankedUsers : null,
    [`recall@${k}`]: rankedUsers ? recallSum / rankedUsers : null,
    rankedUsers,
  };
}

/** Mean-predictor baseline: the number every real model must beat. */
function meanBaseline(store) {
  return {
    predict: (userId, itemId) => {
      const known = store.rating(userId, itemId);
      if (known !== undefined) return known;
      return store.clamp((store.userMean(userId) + store.itemMean(itemId)) / 2);
    },
    recommend: (userId, k = 10) =>
      store.popular(k, new Set(store.userRatings(userId).keys())),
  };
}

module.exports = { holdoutSplit, evaluate, meanBaseline };
