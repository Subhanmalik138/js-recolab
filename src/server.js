'use strict';

const http = require('node:http');
const { evaluate, meanBaseline } = require('./evaluate');

/**
 * JSON HTTP API over an Engine. Zero dependencies, plain node:http.
 *
 *   GET  /health
 *   GET  /stats
 *   GET  /recommend/:userId?k=10&model=hybrid
 *   GET  /similar/:itemId?k=10&model=itemcf|content|mf
 *   GET  /predict/:userId/:itemId?model=mf
 *   POST /ratings            {userId, itemId, rating}
 *   POST /items              {itemId, title, tags}
 *   GET  /evaluate?model=mf&k=10
 */
function createServer(engine) {
  const send = (res, status, body) => {
    const text = JSON.stringify(body);
    res.writeHead(status, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(text) });
    res.end(text);
  };

  const readBody = (req) => new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > 1_000_000) reject(new Error('request body too large'));
      else chunks.push(chunk);
    });
    req.on('end', () => {
      try { resolve(chunks.length ? JSON.parse(Buffer.concat(chunks).toString()) : {}); }
      catch { reject(new Error('request body is not valid JSON')); }
    });
    req.on('error', reject);
  });

  const server = http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url, 'http://localhost');
      const parts = url.pathname.split('/').filter(Boolean).map(decodeURIComponent);
      const k = Math.min(100, Math.max(1, Number(url.searchParams.get('k')) || 10));
      const model = url.searchParams.get('model') || undefined;

      if (req.method === 'GET' && url.pathname === '/health') {
        return send(res, 200, { status: 'ok' });
      }
      if (req.method === 'GET' && url.pathname === '/stats') {
        return send(res, 200, engine.store.stats());
      }
      if (req.method === 'GET' && parts[0] === 'recommend' && parts[1]) {
        return send(res, 200, {
          userId: parts[1],
          model: model || 'hybrid',
          recommendations: engine.recommend(parts[1], k, model),
        });
      }
      if (req.method === 'GET' && parts[0] === 'similar' && parts[1]) {
        return send(res, 200, {
          itemId: parts[1],
          model: model || 'itemcf',
          similar: engine.similarItems(parts[1], k, model),
        });
      }
      if (req.method === 'GET' && parts[0] === 'predict' && parts[1] && parts[2]) {
        return send(res, 200, {
          userId: parts[1],
          itemId: parts[2],
          model: model || 'hybrid',
          predictedRating: engine.predict(parts[1], parts[2], model),
        });
      }
      if (req.method === 'GET' && url.pathname === '/evaluate') {
        const name = model || 'mf';
        const result = evaluate(engine.store, (train) => {
          const { Engine } = require('./engine');
          return new Engine(train, engine.options).model(name);
        }, { k });
        const baseline = evaluate(engine.store, (train) => meanBaseline(train), { k });
        return send(res, 200, { model: name, ...result, baselineRmse: baseline.rmse });
      }
      if (req.method === 'POST' && url.pathname === '/ratings') {
        const body = await readBody(req);
        engine.addRating(body.userId, body.itemId, body.rating);
        return send(res, 201, { ok: true, stats: engine.store.stats() });
      }
      if (req.method === 'POST' && url.pathname === '/items') {
        const body = await readBody(req);
        if (!body.itemId) throw new Error('itemId is required');
        engine.addItem(body.itemId, body);
        return send(res, 201, { ok: true, itemId: String(body.itemId) });
      }
      return send(res, 404, { error: `no route for ${req.method} ${url.pathname}` });
    } catch (err) {
      return send(res, 400, { error: err.message });
    }
  });
  return server;
}

module.exports = { createServer };
