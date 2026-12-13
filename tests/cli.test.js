'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const CLI = path.join(__dirname, '..', 'src', 'cli.js');
const EXAMPLES = path.join(__dirname, '..', 'examples');
const run = (args) => execFileSync(process.execPath, [CLI, ...args], { encoding: 'utf8' });

test('demo command prints recommendations', () => {
  const out = run(['demo', '--user', 'user1', '--k', '3']);
  assert.match(out, /Demo catalogue: 40 users, 24 films/);
  assert.match(out, /Top 3 for user1 \(hybrid\)/);
});

test('recommend from example CSVs as JSON', () => {
  const out = run([
    'recommend', 'alice',
    '--data', path.join(EXAMPLES, 'ratings.csv'),
    '--items', path.join(EXAMPLES, 'items.csv'),
    '--model', 'content', '--k', '3', '--json',
  ]);
  const recs = JSON.parse(out);
  assert.equal(recs.length, 3);
  assert.ok(recs[0].score >= recs[1].score);
  assert.ok(!['dune', 'alien', 'arrival'].includes(recs[0].itemId));
});

test('evaluate prints every model plus the baseline', () => {
  const out = run(['evaluate', '--demo', '--k', '5']);
  for (const name of ['usercf', 'itemcf', 'content', 'mf', 'hybrid', 'mean-base']) {
    assert.match(out, new RegExp(name));
  }
});

test('train then recommend from the saved model file', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'recolab-cli-'));
  const modelFile = path.join(dir, 'model.json');
  const trained = run([
    'train',
    '--data', path.join(EXAMPLES, 'ratings.csv'),
    '--items', path.join(EXAMPLES, 'items.csv'),
    '--out', modelFile, '--factors', '8', '--epochs', '30',
  ]);
  assert.match(trained, /Trained 8 factors/);
  const out = run(['recommend', 'erin', '--model-file', modelFile, '--model', 'mf', '--k', '2', '--json']);
  assert.equal(JSON.parse(out).length, 2);
});

test('input errors exit with code 2', () => {
  assert.throws(
    () => run(['recommend', 'alice']),
    (err) => err.status === 2 && /--data/.test(err.stderr.toString())
  );
  assert.throws(() => run(['bogus']), (err) => err.status === 2);
});
