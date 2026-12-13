'use strict';

/**
 * Weighted hybrid: blends model predictions with normalised weights.
 *
 * Every RecoLab model predicts on the same rating scale (content scores
 * are rescaled in ContentBased.predict), so a plain weighted average is
 * meaningful. Recommendations score the union of each model's top
 * candidates with the blended predictor, which surfaces items that only
 * one model can see — e.g. a brand-new item with tags but no ratings,
 * which collaborative filtering is blind to.
 */
class Hybrid {
  constructor(store, parts) {
    if (!Array.isArray(parts) || parts.length === 0) {
      throw new Error('Hybrid needs at least one {model, weight} part');
    }
    const total = parts.reduce((s, p) => s + (p.weight ?? 1), 0);
    if (total <= 0) throw new Error('hybrid weights must sum to a positive number');
    this.store = store;
    this.parts = parts.map((p) => ({ model: p.model, weight: (p.weight ?? 1) / total }));
  }

  predict(userId, itemId) {
    const known = this.store.rating(userId, itemId);
    if (known !== undefined) return known;
    let sum = 0;
    for (const { model, weight } of this.parts) sum += weight * model.predict(userId, itemId);
    return this.store.clamp(sum);
  }

  recommend(userId, k = 10) {
    userId = String(userId);
    const rated = this.store.userRatings(userId);
    if (rated.size === 0) return this.store.popular(k);
    const candidates = new Set();
    for (const { model } of this.parts) {
      for (const rec of model.recommend(userId, Math.max(k * 3, 20))) candidates.add(rec.itemId);
    }
    return [...candidates]
      .filter((itemId) => !rated.has(itemId))
      .map((itemId) => ({ itemId, score: this.predict(userId, itemId) }))
      .sort((a, b) => b.score - a.score || a.itemId.localeCompare(b.itemId))
      .slice(0, k);
  }
}

module.exports = { Hybrid };
