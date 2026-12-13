'use strict';

const fs = require('node:fs');
const { RatingStore } = require('./dataset');
const { UserCF, ItemCF } = require('./collab');
const { ContentBased } = require('./content');
const { MatrixFactorization } = require('./matrix');
const { Hybrid } = require('./hybrid');

const MODEL_NAMES = ['usercf', 'itemcf', 'content', 'mf', 'hybrid'];

/**
 * One facade over every model, so the CLI, HTTP API and library users all
 * ask for models by name. Models are built lazily and cached; adding a
 * rating invalidates the cache because neighbourhoods and factors change.
 */
class Engine {
  constructor(store, options = {}) {
    this.store = store;
    this.options = options;
    this.cache = new Map();
    this.restoredMf = null;
  }

  model(name = 'hybrid') {
    name = String(name).toLowerCase();
    if (!MODEL_NAMES.includes(name)) {
      throw new Error(`unknown model "${name}" (expected ${MODEL_NAMES.join(', ')})`);
    }
    if (this.cache.has(name)) return this.cache.get(name);
    let model;
    switch (name) {
      case 'usercf': model = new UserCF(this.store, this.options.usercf); break;
      case 'itemcf': model = new ItemCF(this.store, this.options.itemcf); break;
      case 'content': model = new ContentBased(this.store); break;
      case 'mf':
        model = this.restoredMf
          || new MatrixFactorization(this.store, this.options.mf).train();
        break;
      case 'hybrid':
        model = new Hybrid(this.store, [
          { model: this.model('mf'), weight: 2 },
          { model: this.model('itemcf'), weight: 1 },
          { model: this.model('content'), weight: 1 },
        ]);
        break;
    }
    this.cache.set(name, model);
    return model;
  }

  addRating(userId, itemId, rating) {
    this.store.addRating(userId, itemId, rating);
    this.cache.clear();
    this.restoredMf = null;
    return this;
  }

  addItem(itemId, meta) {
    this.store.addItem(itemId, meta);
    this.cache.clear();
    return this;
  }

  predict(userId, itemId, model = 'hybrid') {
    return this.model(model).predict(userId, itemId);
  }

  recommend(userId, k = 10, model = 'hybrid') {
    return this.model(model).recommend(userId, k).map((rec) => ({
      ...rec,
      title: (this.store.items.get(rec.itemId) || {}).title || rec.itemId,
    }));
  }

  similarItems(itemId, k = 10, model = 'itemcf') {
    const m = this.model(model);
    if (typeof m.similarItems !== 'function') {
      throw new Error(`model "${model}" does not expose similarItems`);
    }
    return m.similarItems(itemId, k).map((rec) => ({
      ...rec,
      title: (this.store.items.get(rec.itemId) || {}).title || rec.itemId,
    }));
  }

  /** Persist dataset + trained factors as one JSON file. */
  save(filePath) {
    const payload = {
      version: 1,
      savedAt: new Date().toISOString(),
      store: this.store.toJSON(),
      mf: this.model('mf').toJSON(),
    };
    const tmp = `${filePath}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(payload));
    fs.renameSync(tmp, filePath); // atomic on the same filesystem
    return filePath;
  }

  static load(filePath, options = {}) {
    const payload = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    if (payload.version !== 1) throw new Error(`unsupported model file version ${payload.version}`);
    const store = RatingStore.fromJSON(payload.store);
    const engine = new Engine(store, options);
    if (payload.mf) engine.restoredMf = MatrixFactorization.fromJSON(store, payload.mf);
    return engine;
  }
}

module.exports = { Engine, MODEL_NAMES };
