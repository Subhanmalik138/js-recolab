'use strict';

/**
 * Neighbourhood collaborative filtering.
 *
 * Similarities are computed over co-rated entries only, with significance
 * weighting (sim × min(overlap, β)/β) so a pair sharing one item cannot
 * outrank a pair sharing fifty. Predictions fall back in a fixed order —
 * neighbourhood estimate → item mean → user mean → global mean — so every
 * model always returns a number, even for cold users and items.
 */

function pearson(pairs) {
  const n = pairs.length;
  if (n < 2) return 0;
  let sx = 0, sy = 0;
  for (const [x, y] of pairs) { sx += x; sy += y; }
  const mx = sx / n, my = sy / n;
  let num = 0, dx = 0, dy = 0;
  for (const [x, y] of pairs) {
    num += (x - mx) * (y - my);
    dx += (x - mx) ** 2;
    dy += (y - my) ** 2;
  }
  if (dx === 0 || dy === 0) return 0;
  return num / Math.sqrt(dx * dy);
}

function cosine(pairs) {
  let num = 0, dx = 0, dy = 0;
  for (const [x, y] of pairs) {
    num += x * y;
    dx += x * x;
    dy += y * y;
  }
  if (dx === 0 || dy === 0) return 0;
  return num / Math.sqrt(dx * dy);
}

/** Pairs of ratings two maps share: [[aRating, bRating], ...]. */
function coRated(a, b) {
  const [small, big] = a.size <= b.size ? [a, b] : [b, a];
  const flip = small !== a;
  const pairs = [];
  for (const [key, value] of small) {
    const other = big.get(key);
    if (other !== undefined) pairs.push(flip ? [other, value] : [value, other]);
  }
  return pairs;
}

class UserCF {
  constructor(store, { neighbors = 30, minOverlap = 2, significance = 10, similarity = 'pearson' } = {}) {
    this.store = store;
    this.neighbors = neighbors;
    this.minOverlap = minOverlap;
    this.significance = significance;
    this.similarity = similarity;
    this.cache = new Map();
  }

  similarityBetween(userA, userB) {
    const key = userA < userB ? `${userA}\0${userB}` : `${userB}\0${userA}`;
    if (this.cache.has(key)) return this.cache.get(key);
    const pairs = coRated(this.store.userRatings(userA), this.store.userRatings(userB));
    let sim = 0;
    if (pairs.length >= this.minOverlap) {
      sim = this.similarity === 'cosine' ? cosine(pairs) : pearson(pairs);
      sim *= Math.min(pairs.length, this.significance) / this.significance;
    }
    this.cache.set(key, sim);
    return sim;
  }

  /** Users who rated at least one item in common, best similarity first. */
  nearestNeighbors(userId, k = this.neighbors) {
    userId = String(userId);
    const candidates = new Set();
    for (const itemId of this.store.userRatings(userId).keys()) {
      for (const other of this.store.itemRatings(itemId).keys()) {
        if (other !== userId) candidates.add(other);
      }
    }
    return [...candidates]
      .map((id) => ({ userId: id, similarity: this.similarityBetween(userId, id) }))
      .filter((n) => n.similarity > 0)
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, k);
  }

  predict(userId, itemId) {
    userId = String(userId);
    itemId = String(itemId);
    const store = this.store;
    const known = store.rating(userId, itemId);
    if (known !== undefined) return known;
    if (!store.hasUser(userId) || store.userRatings(userId).size === 0) {
      return store.clamp(store.itemScore(itemId));
    }
    const userMean = store.userMean(userId);
    let num = 0, den = 0;
    for (const [other, rating] of store.itemRatings(itemId)) {
      if (other === userId) continue;
      const sim = this.similarityBetween(userId, other);
      if (sim <= 0) continue;
      num += sim * (rating - store.userMean(other));
      den += sim;
    }
    if (den === 0) return store.clamp(store.hasItem(itemId) && store.itemRatings(itemId).size
      ? store.itemMean(itemId) : userMean);
    return store.clamp(userMean + num / den);
  }

  recommend(userId, k = 10) {
    userId = String(userId);
    const rated = this.store.userRatings(userId);
    if (rated.size === 0) return this.store.popular(k);
    // Candidate generation: only items a positive neighbour rated.
    const candidates = new Set();
    for (const n of this.nearestNeighbors(userId)) {
      for (const itemId of this.store.userRatings(n.userId).keys()) {
        if (!rated.has(itemId)) candidates.add(itemId);
      }
    }
    if (candidates.size === 0) return this.store.popular(k, new Set(rated.keys()));
    return [...candidates]
      .map((itemId) => ({ itemId, score: this.predict(userId, itemId) }))
      .sort((a, b) => b.score - a.score || a.itemId.localeCompare(b.itemId))
      .slice(0, k);
  }
}

class ItemCF {
  constructor(store, { neighbors = 30, minOverlap = 2, significance = 10 } = {}) {
    this.store = store;
    this.neighbors = neighbors;
    this.minOverlap = minOverlap;
    this.significance = significance;
    this.cache = new Map();
  }

  /** Adjusted cosine: centre each rating on its user's mean first. */
  similarityBetween(itemA, itemB) {
    const key = itemA < itemB ? `${itemA}\0${itemB}` : `${itemB}\0${itemA}`;
    if (this.cache.has(key)) return this.cache.get(key);
    const a = this.store.itemRatings(itemA);
    const b = this.store.itemRatings(itemB);
    const pairs = [];
    for (const [userId, rating] of a) {
      const other = b.get(userId);
      if (other !== undefined) {
        const mean = this.store.userMean(userId);
        pairs.push([rating - mean, other - mean]);
      }
    }
    let sim = 0;
    if (pairs.length >= this.minOverlap) {
      sim = cosine(pairs) * (Math.min(pairs.length, this.significance) / this.significance);
    }
    this.cache.set(key, sim);
    return sim;
  }

  similarItems(itemId, k = 10) {
    itemId = String(itemId);
    const candidates = new Set();
    for (const userId of this.store.itemRatings(itemId).keys()) {
      for (const other of this.store.userRatings(userId).keys()) {
        if (other !== itemId) candidates.add(other);
      }
    }
    return [...candidates]
      .map((id) => ({ itemId: id, score: this.similarityBetween(itemId, id) }))
      .filter((n) => n.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, k);
  }

  predict(userId, itemId) {
    userId = String(userId);
    itemId = String(itemId);
    const store = this.store;
    const known = store.rating(userId, itemId);
    if (known !== undefined) return known;
    const rated = store.userRatings(userId);
    if (rated.size === 0) return store.clamp(store.itemScore(itemId));
    const neighbours = [...rated.entries()]
      .map(([other, rating]) => ({ rating, sim: this.similarityBetween(itemId, other) }))
      .filter((n) => n.sim > 0)
      .sort((a, b) => b.sim - a.sim)
      .slice(0, this.neighbors);
    if (neighbours.length === 0) {
      return store.clamp(store.itemRatings(itemId).size ? store.itemMean(itemId) : store.userMean(userId));
    }
    let num = 0, den = 0;
    for (const n of neighbours) { num += n.sim * n.rating; den += n.sim; }
    return store.clamp(num / den);
  }

  recommend(userId, k = 10) {
    userId = String(userId);
    const rated = this.store.userRatings(userId);
    if (rated.size === 0) return this.store.popular(k);
    const candidates = new Set();
    for (const itemId of rated.keys()) {
      for (const sim of this.similarItems(itemId, this.neighbors)) {
        if (!rated.has(sim.itemId)) candidates.add(sim.itemId);
      }
    }
    if (candidates.size === 0) return this.store.popular(k, new Set(rated.keys()));
    return [...candidates]
      .map((itemId) => ({ itemId, score: this.predict(userId, itemId) }))
      .sort((a, b) => b.score - a.score || a.itemId.localeCompare(b.itemId))
      .slice(0, k);
  }
}

module.exports = { UserCF, ItemCF, pearson, cosine, coRated };
