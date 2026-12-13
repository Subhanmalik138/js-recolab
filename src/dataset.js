'use strict';

/**
 * Rating store: the single source of truth every model reads from.
 *
 * Ratings are kept in two sparse indexes (by user and by item) so the
 * neighbourhood models only ever touch co-rated pairs instead of scanning
 * a dense user×item matrix. User/item ids are normalised to strings, so
 * CSV numbers and JSON strings address the same entity.
 */
class RatingStore {
  constructor({ minRating = 1, maxRating = 5 } = {}) {
    if (!(minRating < maxRating)) throw new Error('minRating must be < maxRating');
    this.minRating = minRating;
    this.maxRating = maxRating;
    this.byUser = new Map(); // userId -> Map(itemId -> rating)
    this.byItem = new Map(); // itemId -> Map(userId -> rating)
    this.items = new Map(); // itemId -> { title, text }
    this.count = 0;
    this.sum = 0;
  }

  clamp(rating) {
    return Math.min(this.maxRating, Math.max(this.minRating, rating));
  }

  addRating(userId, itemId, rating) {
    userId = String(userId);
    itemId = String(itemId);
    rating = Number(rating);
    if (!userId || !itemId) throw new Error('userId and itemId are required');
    if (!Number.isFinite(rating) || rating < this.minRating || rating > this.maxRating) {
      throw new Error(`rating ${rating} outside [${this.minRating}, ${this.maxRating}]`);
    }
    let userRatings = this.byUser.get(userId);
    if (!userRatings) this.byUser.set(userId, (userRatings = new Map()));
    let itemRatings = this.byItem.get(itemId);
    if (!itemRatings) this.byItem.set(itemId, (itemRatings = new Map()));
    const previous = userRatings.get(itemId);
    if (previous === undefined) this.count++;
    else this.sum -= previous;
    userRatings.set(itemId, rating);
    itemRatings.set(userId, rating);
    this.sum += rating;
    if (!this.items.has(itemId)) this.items.set(itemId, { title: itemId, text: '' });
    return this;
  }

  addItem(itemId, { title, text, tags } = {}) {
    itemId = String(itemId);
    const parts = [text || '', Array.isArray(tags) ? tags.join(' ') : tags || ''];
    this.items.set(itemId, {
      title: title ? String(title) : itemId,
      text: parts.filter(Boolean).join(' ').trim(),
    });
    if (!this.byItem.has(itemId)) this.byItem.set(itemId, new Map());
    return this;
  }

  get globalMean() {
    return this.count === 0 ? (this.minRating + this.maxRating) / 2 : this.sum / this.count;
  }

  userIds() { return [...this.byUser.keys()]; }
  itemIds() { return [...this.byItem.keys()]; }
  hasUser(userId) { return this.byUser.has(String(userId)); }
  hasItem(itemId) { return this.byItem.has(String(itemId)); }
  rating(userId, itemId) {
    const m = this.byUser.get(String(userId));
    return m ? m.get(String(itemId)) : undefined;
  }
  userRatings(userId) { return this.byUser.get(String(userId)) || new Map(); }
  itemRatings(itemId) { return this.byItem.get(String(itemId)) || new Map(); }

  userMean(userId) {
    const m = this.userRatings(userId);
    if (m.size === 0) return this.globalMean;
    let s = 0;
    for (const r of m.values()) s += r;
    return s / m.size;
  }

  itemMean(itemId) {
    const m = this.itemRatings(itemId);
    if (m.size === 0) return this.globalMean;
    let s = 0;
    for (const r of m.values()) s += r;
    return s / m.size;
  }

  /** Bayesian-average item score: shrinks low-count items toward the mean. */
  itemScore(itemId, priorWeight = 10) {
    const m = this.itemRatings(itemId);
    let s = 0;
    for (const r of m.values()) s += r;
    return (s + priorWeight * this.globalMean) / (m.size + priorWeight);
  }

  /** Most-loved items first — the cold-start fallback for unknown users. */
  popular(k = 10, exclude = new Set()) {
    return this.itemIds()
      .filter((id) => !exclude.has(id) && this.itemRatings(id).size > 0)
      .map((id) => ({ itemId: id, score: this.itemScore(id), ratings: this.itemRatings(id).size }))
      .sort((a, b) => b.score - a.score || b.ratings - a.ratings || a.itemId.localeCompare(b.itemId))
      .slice(0, k);
  }

  /** Flat [{userId, itemId, rating}] list, e.g. for SGD or holdout splits. */
  entries() {
    const out = [];
    for (const [userId, m] of this.byUser) {
      for (const [itemId, rating] of m) out.push({ userId, itemId, rating });
    }
    return out;
  }

  stats() {
    const users = this.byUser.size;
    const items = this.byItem.size;
    return {
      users,
      items,
      ratings: this.count,
      density: users && items ? this.count / (users * items) : 0,
      globalMean: this.globalMean,
      minRating: this.minRating,
      maxRating: this.maxRating,
    };
  }

  toJSON() {
    return {
      minRating: this.minRating,
      maxRating: this.maxRating,
      ratings: this.entries(),
      items: [...this.items.entries()].map(([itemId, meta]) => ({ itemId, ...meta })),
    };
  }

  static fromJSON(data) {
    const store = new RatingStore({ minRating: data.minRating, maxRating: data.maxRating });
    for (const item of data.items || []) store.addItem(item.itemId, item);
    for (const r of data.ratings || []) store.addRating(r.userId, r.itemId, r.rating);
    return store;
  }
}

/** Split one CSV line, honouring double-quoted fields with "" escapes. */
function splitCsvLine(line) {
  const fields = [];
  let field = '';
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') { field += '"'; i++; }
      else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { fields.push(field); field = ''; }
    else field += ch;
  }
  fields.push(field);
  return fields.map((f) => f.trim());
}

/**
 * Parse ratings from CSV (`userId,itemId,rating[,timestamp]`, header
 * optional — MovieLens-style `userId,movieId,rating,timestamp` works) or
 * from a JSON array of {userId, itemId, rating}. Returns the row list;
 * bad rows throw with their line number instead of being silently dropped.
 */
function parseRatings(text) {
  const trimmed = String(text).trim();
  if (!trimmed) return [];
  if (trimmed.startsWith('[')) {
    const rows = JSON.parse(trimmed);
    if (!Array.isArray(rows)) throw new Error('JSON ratings must be an array');
    return rows.map((r, i) => {
      const userId = r.userId ?? r.user_id ?? r.user;
      const itemId = r.itemId ?? r.item_id ?? r.movieId ?? r.item;
      if (userId === undefined || itemId === undefined || r.rating === undefined) {
        throw new Error(`JSON rating #${i} needs userId, itemId and rating`);
      }
      return { userId: String(userId), itemId: String(itemId), rating: Number(r.rating) };
    });
  }
  const lines = trimmed.split(/\r?\n/);
  const rows = [];
  let start = 0;
  const first = splitCsvLine(lines[0]).map((f) => f.toLowerCase());
  if (first.some((f) => f.includes('user') || f.includes('rating'))) start = 1;
  for (let i = start; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const fields = splitCsvLine(lines[i]);
    if (fields.length < 3) throw new Error(`line ${i + 1}: expected userId,itemId,rating`);
    const rating = Number(fields[2]);
    if (!Number.isFinite(rating)) throw new Error(`line ${i + 1}: rating "${fields[2]}" is not a number`);
    rows.push({ userId: fields[0], itemId: fields[1], rating });
  }
  return rows;
}

/** Parse item metadata from CSV (`itemId,title,tags`) or a JSON array. */
function parseItems(text) {
  const trimmed = String(text).trim();
  if (!trimmed) return [];
  if (trimmed.startsWith('[')) {
    return JSON.parse(trimmed).map((r) => ({
      itemId: String(r.itemId ?? r.id),
      title: r.title || r.name,
      text: r.text || r.description || '',
      tags: r.tags || r.genres || '',
    }));
  }
  const lines = trimmed.split(/\r?\n/);
  const rows = [];
  let start = 0;
  if (/item|movie|title/i.test(lines[0])) start = 1;
  for (let i = start; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const fields = splitCsvLine(lines[i]);
    rows.push({ itemId: fields[0], title: fields[1] || fields[0], tags: fields.slice(2).join(' ') });
  }
  return rows;
}

function storeFromText(ratingsText, itemsText, options) {
  const store = new RatingStore(options);
  if (itemsText) for (const item of parseItems(itemsText)) store.addItem(item.itemId, item);
  for (const r of parseRatings(ratingsText)) store.addRating(r.userId, r.itemId, r.rating);
  return store;
}

module.exports = { RatingStore, parseRatings, parseItems, splitCsvLine, storeFromText };
