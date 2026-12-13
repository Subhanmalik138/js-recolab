'use strict';

const { mulberry32, shuffle, gaussian } = require('./rng');

/**
 * Biased matrix factorization trained with plain SGD:
 *
 *   r̂(u,i) = μ + b_u + b_i + p_u · q_i
 *
 * Factors are seeded, so a given (data, seed, hyper-parameters) triple
 * always trains to the same model. Training reports train RMSE per epoch
 * and stops early once it stops improving, which keeps the CLI honest
 * about convergence instead of blindly running a fixed epoch count.
 */
class MatrixFactorization {
  constructor(store, {
    factors = 32,
    epochs = 60,
    learningRate = 0.01,
    regularization = 0.02,
    seed = 42,
    patience = 5,
  } = {}) {
    this.store = store;
    this.factors = factors;
    this.epochs = epochs;
    this.learningRate = learningRate;
    this.regularization = regularization;
    this.seed = seed;
    this.patience = patience;
    this.userFactors = new Map();
    this.itemFactors = new Map();
    this.userBias = new Map();
    this.itemBias = new Map();
    this.history = [];
    this.trained = false;
  }

  _init(rand) {
    const scale = 0.1 / Math.sqrt(this.factors);
    const make = () => Float64Array.from({ length: this.factors }, () => gaussian(rand) * scale);
    for (const userId of this.store.userIds()) {
      this.userFactors.set(userId, make());
      this.userBias.set(userId, 0);
    }
    for (const itemId of this.store.itemIds()) {
      this.itemFactors.set(itemId, make());
      this.itemBias.set(itemId, 0);
    }
  }

  _raw(userId, itemId) {
    const p = this.userFactors.get(userId);
    const q = this.itemFactors.get(itemId);
    let dot = 0;
    if (p && q) for (let f = 0; f < this.factors; f++) dot += p[f] * q[f];
    return this.store.globalMean
      + (this.userBias.get(userId) || 0)
      + (this.itemBias.get(itemId) || 0)
      + dot;
  }

  train() {
    const rand = mulberry32(this.seed);
    this._init(rand);
    const entries = this.store.entries();
    const { learningRate: lr, regularization: reg } = this;
    let best = Infinity;
    let stale = 0;
    for (let epoch = 0; epoch < this.epochs; epoch++) {
      shuffle(entries, rand);
      let squaredError = 0;
      for (const { userId, itemId, rating } of entries) {
        const p = this.userFactors.get(userId);
        const q = this.itemFactors.get(itemId);
        const error = rating - this._raw(userId, itemId);
        squaredError += error * error;
        this.userBias.set(userId, this.userBias.get(userId) + lr * (error - reg * this.userBias.get(userId)));
        this.itemBias.set(itemId, this.itemBias.get(itemId) + lr * (error - reg * this.itemBias.get(itemId)));
        for (let f = 0; f < this.factors; f++) {
          const pf = p[f];
          const qf = q[f];
          p[f] += lr * (error * qf - reg * pf);
          q[f] += lr * (error * pf - reg * qf);
        }
      }
      const rmse = Math.sqrt(squaredError / Math.max(entries.length, 1));
      this.history.push({ epoch: epoch + 1, rmse });
      if (rmse < best - 1e-6) { best = rmse; stale = 0; }
      else if (++stale >= this.patience) break;
    }
    this.trained = true;
    return this;
  }

  predict(userId, itemId) {
    userId = String(userId);
    itemId = String(itemId);
    const known = this.store.rating(userId, itemId);
    if (known !== undefined) return known;
    if (!this.trained) this.train();
    if (!this.userFactors.has(userId) && !this.itemFactors.has(itemId)) {
      return this.store.clamp(this.store.globalMean);
    }
    if (!this.userFactors.has(userId)) return this.store.clamp(this.store.itemScore(itemId));
    return this.store.clamp(this._raw(userId, itemId));
  }

  recommend(userId, k = 10) {
    userId = String(userId);
    if (!this.trained) this.train();
    const rated = this.store.userRatings(userId);
    if (rated.size === 0 || !this.userFactors.has(userId)) return this.store.popular(k);
    const out = [];
    for (const itemId of this.store.itemIds()) {
      if (rated.has(itemId) || this.store.itemRatings(itemId).size === 0) continue;
      out.push({ itemId, score: this.store.clamp(this._raw(userId, itemId)) });
    }
    return out
      .sort((a, b) => b.score - a.score || a.itemId.localeCompare(b.itemId))
      .slice(0, k);
  }

  /** Nearest items in latent space (cosine over factor vectors). */
  similarItems(itemId, k = 10) {
    itemId = String(itemId);
    if (!this.trained) this.train();
    const target = this.itemFactors.get(itemId);
    if (!target) return [];
    let targetNorm = 0;
    for (const v of target) targetNorm += v * v;
    targetNorm = Math.sqrt(targetNorm) || 1;
    const out = [];
    for (const [other, vector] of this.itemFactors) {
      if (other === itemId) continue;
      let dot = 0, norm = 0;
      for (let f = 0; f < this.factors; f++) {
        dot += target[f] * vector[f];
        norm += vector[f] * vector[f];
      }
      const score = dot / (targetNorm * (Math.sqrt(norm) || 1));
      if (score > 0) out.push({ itemId: other, score });
    }
    return out.sort((a, b) => b.score - a.score).slice(0, k);
  }

  toJSON() {
    if (!this.trained) this.train();
    const dump = (map) => Object.fromEntries([...map.entries()].map(([k, v]) => [k, [...v]]));
    return {
      factors: this.factors,
      seed: this.seed,
      userFactors: dump(this.userFactors),
      itemFactors: dump(this.itemFactors),
      userBias: Object.fromEntries(this.userBias),
      itemBias: Object.fromEntries(this.itemBias),
      history: this.history,
    };
  }

  static fromJSON(store, data) {
    const model = new MatrixFactorization(store, { factors: data.factors, seed: data.seed });
    const load = (obj) => new Map(Object.entries(obj).map(([k, v]) => [k, Float64Array.from(v)]));
    model.userFactors = load(data.userFactors);
    model.itemFactors = load(data.itemFactors);
    model.userBias = new Map(Object.entries(data.userBias));
    model.itemBias = new Map(Object.entries(data.itemBias));
    model.history = data.history || [];
    model.trained = true;
    return model;
  }
}

module.exports = { MatrixFactorization };
