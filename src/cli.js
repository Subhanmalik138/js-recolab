#!/usr/bin/env node
'use strict';

const fs = require('node:fs');
const { storeFromText } = require('./dataset');
const { Engine, MODEL_NAMES } = require('./engine');
const { evaluate, meanBaseline } = require('./evaluate');
const { createServer } = require('./server');
const { demoStore } = require('./demo');

const USAGE = `recolab — zero-dependency recommendation engine

Usage:
  recolab demo [--user user1] [--model hybrid] [--k 10]
  recolab recommend <userId> (--data ratings.csv [--items items.csv] | --model-file model.json) [--model ${MODEL_NAMES.join('|')}] [--k 10] [--json]
  recolab predict <userId> <itemId> (--data ... | --model-file ...) [--model mf] [--json]
  recolab similar <itemId> (--data ... | --model-file ...) [--model itemcf|content|mf] [--k 10] [--json]
  recolab evaluate (--data ... | --demo) [--model mf] [--k 10] [--json]
  recolab train --data ratings.csv [--items items.csv] --out model.json [--factors 32] [--epochs 60]
  recolab serve (--data ... | --model-file ... | --demo) [--port 3000]

Ratings CSV: userId,itemId,rating[,timestamp]   Items CSV: itemId,title,tags
JSON arrays with the same field names work too. Exit codes: 0 ok, 2 usage/input error.`;

function parseArgs(argv) {
  const positional = [];
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg.startsWith('--')) {
      const key = arg.slice(2);
      if (['json', 'demo', 'help'].includes(key)) flags[key] = true;
      else flags[key] = argv[++i];
    } else positional.push(arg);
  }
  return { positional, flags };
}

function loadEngine(flags) {
  const mfOptions = {};
  if (flags.factors) mfOptions.factors = Number(flags.factors);
  if (flags.epochs) mfOptions.epochs = Number(flags.epochs);
  if (flags.seed) mfOptions.seed = Number(flags.seed);
  const options = { mf: mfOptions };
  if (flags['model-file']) return Engine.load(flags['model-file'], options);
  if (flags.data) {
    const ratings = fs.readFileSync(flags.data, 'utf8');
    const items = flags.items ? fs.readFileSync(flags.items, 'utf8') : null;
    return new Engine(storeFromText(ratings, items), options);
  }
  if (flags.demo) return new Engine(demoStore(), options);
  throw new Error('provide --data ratings.csv, --model-file model.json, or --demo');
}

function printList(rows, flags, label) {
  if (flags.json) {
    console.log(JSON.stringify(rows, null, 2));
    return;
  }
  console.log(label);
  rows.forEach((row, i) => {
    console.log(`  ${String(i + 1).padStart(2)}. ${row.title || row.itemId}  (${row.score.toFixed(3)})`);
  });
}

function main(argv) {
  const { positional, flags } = parseArgs(argv);
  const [command, ...rest] = positional;
  const k = Math.max(1, Number(flags.k) || 10);

  switch (command) {
    case undefined:
    case 'help':
      console.log(USAGE);
      return 0;

    case 'demo': {
      const engine = new Engine(demoStore());
      const user = flags.user || 'user1';
      const model = flags.model || 'hybrid';
      const stats = engine.store.stats();
      console.log(`Demo catalogue: ${stats.users} users, ${stats.items} films, ${stats.ratings} ratings`);
      printList(engine.recommend(user, k, model), flags, `Top ${k} for ${user} (${model}):`);
      return 0;
    }

    case 'recommend': {
      if (!rest[0]) throw new Error('recommend needs a userId');
      const engine = loadEngine(flags);
      printList(engine.recommend(rest[0], k, flags.model), flags,
        `Top ${k} for ${rest[0]} (${flags.model || 'hybrid'}):`);
      return 0;
    }

    case 'predict': {
      if (!rest[0] || !rest[1]) throw new Error('predict needs userId and itemId');
      const engine = loadEngine(flags);
      const predictedRating = engine.predict(rest[0], rest[1], flags.model);
      if (flags.json) console.log(JSON.stringify({ userId: rest[0], itemId: rest[1], predictedRating }));
      else console.log(`${rest[0]} -> ${rest[1]}: ${predictedRating.toFixed(3)}`);
      return 0;
    }

    case 'similar': {
      if (!rest[0]) throw new Error('similar needs an itemId');
      const engine = loadEngine(flags);
      printList(engine.similarItems(rest[0], k, flags.model), flags,
        `Similar to ${rest[0]} (${flags.model || 'itemcf'}):`);
      return 0;
    }

    case 'evaluate': {
      const engine = loadEngine(flags);
      const names = flags.model ? [flags.model] : MODEL_NAMES;
      const rows = names.map((name) => ({
        model: name,
        ...evaluate(engine.store, (train) => new Engine(train, engine.options).model(name), { k }),
      }));
      const baseline = evaluate(engine.store, (train) => meanBaseline(train), { k });
      if (flags.json) {
        console.log(JSON.stringify({ models: rows, baseline }, null, 2));
      } else {
        console.log(`Holdout: ${rows[0].testRatings} test ratings, relevance >= 4, k=${k}`);
        console.log(`  ${'model'.padEnd(10)} ${'RMSE'.padStart(7)} ${'MAE'.padStart(7)} ${('P@' + k).padStart(7)} ${('R@' + k).padStart(7)}`);
        for (const row of rows) {
          console.log(`  ${row.model.padEnd(10)} ${row.rmse.toFixed(4).padStart(7)} ${row.mae.toFixed(4).padStart(7)} ${row['precision@' + k].toFixed(4).padStart(7)} ${row['recall@' + k].toFixed(4).padStart(7)}`);
        }
        console.log(`  ${'mean-base'.padEnd(10)} ${baseline.rmse.toFixed(4).padStart(7)} ${baseline.mae.toFixed(4).padStart(7)}`);
      }
      return 0;
    }

    case 'train': {
      if (!flags.out) throw new Error('train needs --out model.json');
      const engine = loadEngine(flags);
      const mf = engine.model('mf');
      engine.save(flags.out);
      const last = mf.history[mf.history.length - 1];
      console.log(`Trained ${mf.factors} factors in ${mf.history.length} epochs (train RMSE ${last.rmse.toFixed(4)}), saved to ${flags.out}`);
      return 0;
    }

    case 'serve': {
      const engine = loadEngine(flags);
      const port = Number(flags.port) || 3000;
      const server = createServer(engine);
      server.listen(port, () => {
        const stats = engine.store.stats();
        console.log(`recolab serving ${stats.ratings} ratings (${stats.users} users, ${stats.items} items) on http://localhost:${port}`);
      });
      return 0;
    }

    default:
      console.error(`unknown command "${command}"\n\n${USAGE}`);
      return 2;
  }
}

if (require.main === module) {
  try {
    process.exitCode = main(process.argv.slice(2));
  } catch (err) {
    console.error(`error: ${err.message}`);
    process.exitCode = 2;
  }
}

module.exports = { main, parseArgs };
