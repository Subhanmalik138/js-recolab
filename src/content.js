'use strict';

/**
 * Content-based filtering over item text (title + tags/description).
 *
 * Items become TF-IDF vectors; a user's profile is the rating-centred
 * weighted sum of the vectors of items they rated, so items they loved
 * pull the profile toward their vocabulary and items they hated push it
 * away. Scoring is cosine similarity, rescaled onto the rating range so
 * the hybrid blender can mix it with collaborative predictions.
 */

const STOPWORDS = new Set(
  'a an the and or of to in on for with by is are was were be been it its this that as at from'.split(' ')
);

function tokenize(text) {
  return String(text || '')
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length > 1 && !STOPWORDS.has(t));
}

class ContentBased {
  constructor(store) {
    this.store = store;
    this.vectors = new Map(); // itemId -> Map(term -> tfidf), L2-normalised
    this.idf = new Map();
    this.build();
  }

  build() {
    const docs = new Map();
    for (const [itemId, meta] of this.store.items) {
      const tokens = tokenize(`${meta.title} ${meta.text}`);
      if (tokens.length) docs.set(itemId, tokens);
    }
    const df = new Map();
    for (const tokens of docs.values()) {
      for (const term of new Set(tokens)) df.set(term, (df.get(term) || 0) + 1);
    }
    const n = Math.max(docs.size, 1);
    for (const [term, count] of df) {
      this.idf.set(term, Math.log((1 + n) / (1 + count)) + 1);
    }
    for (const [itemId, tokens] of docs) {
      const tf = new Map();
      for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
      const vector = new Map();
      let norm = 0;
      for (const [term, count] of tf) {
        const weight = (1 + Math.log(count)) * this.idf.get(term);
        vector.set(term, weight);
        norm += weight * weight;
      }
      norm = Math.sqrt(norm) || 1;
      for (const [term, weight] of vector) vector.set(term, weight / norm);
      this.vectors.set(itemId, vector);
    }
    return this;
  }

  static cosineVectors(a, b) {
    if (!a || !b) return 0;
    const [small, big] = a.size <= b.size ? [a, b] : [b, a];
    let dot = 0;
    for (const [term, weight] of small) {
      const other = big.get(term);
      if (other !== undefined) dot += weight * other;
    }
    return dot; // both sides are unit-normalised where it matters
  }

  similarItems(itemId, k = 10) {
    itemId = String(itemId);
    const vector = this.vectors.get(itemId);
    if (!vector) return [];
    const out = [];
    for (const [other, otherVector] of this.vectors) {
      if (other === itemId) continue;
      const score = ContentBased.cosineVectors(vector, otherVector);
      if (score > 0) out.push({ itemId: other, score });
    }
    return out.sort((a, b) => b.score - a.score).slice(0, k);
  }

  /** Rating-centred profile vector for a user, L2-normalised. */
  userProfile(userId) {
    const rated = this.store.userRatings(userId);
    if (rated.size === 0) return null;
    const mean = this.store.userMean(userId);
    const profile = new Map();
    for (const [itemId, rating] of rated) {
      const vector = this.vectors.get(itemId);
      if (!vector) continue;
      const weight = rating - mean;
      for (const [term, w] of vector) profile.set(term, (profile.get(term) || 0) + weight * w);
    }
    let norm = 0;
    for (const w of profile.values()) norm += w * w;
    norm = Math.sqrt(norm);
    if (norm === 0) return null;
    for (const [term, w] of profile) profile.set(term, w / norm);
    return profile;
  }

  predict(userId, itemId) {
    userId = String(userId);
    itemId = String(itemId);
    const store = this.store;
    const known = store.rating(userId, itemId);
    if (known !== undefined) return known;
    const profile = this.userProfile(userId);
    const vector = this.vectors.get(itemId);
    if (!profile || !vector) return store.clamp(store.itemScore(itemId));
    const sim = ContentBased.cosineVectors(profile, vector); // in [-1, 1]
    const mid = (store.minRating + store.maxRating) / 2;
    const half = (store.maxRating - store.minRating) / 2;
    return store.clamp(mid + sim * half);
  }

  recommend(userId, k = 10) {
    userId = String(userId);
    const rated = this.store.userRatings(userId);
    const profile = this.userProfile(userId);
    if (!profile) return this.store.popular(k, new Set(rated.keys()));
    const out = [];
    for (const [itemId, vector] of this.vectors) {
      if (rated.has(itemId)) continue;
      out.push({ itemId, score: this.predict(userId, itemId), similarity: ContentBased.cosineVectors(profile, vector) });
    }
    return out
      .sort((a, b) => b.score - a.score || a.itemId.localeCompare(b.itemId))
      .slice(0, k)
      .map(({ itemId, score }) => ({ itemId, score }));
  }
}

module.exports = { ContentBased, tokenize };
