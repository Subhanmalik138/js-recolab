# RecoLab

A zero-dependency recommendation engine for Node.js. Five models behind one
interface — user-based and item-based collaborative filtering, biased matrix
factorization trained with SGD, content-based TF-IDF filtering, and a weighted
hybrid — plus seeded offline evaluation, a CLI, model persistence, and a JSON
HTTP API. No npm install step: clone it and run it.

```bash
node src/cli.js demo                      # recommendations from the built-in catalogue
node src/cli.js evaluate --demo           # every model vs the mean baseline
node src/cli.js serve --demo --port 3000  # HTTP API
```

## Why

Most recommender tutorials stop at "compute cosine similarity". RecoLab is
the whole loop a real system needs: ingest ratings (MovieLens-style CSV or
JSON), train, persist the model, serve predictions, and — the part tutorials
skip — prove with a holdout evaluation that each model actually beats
predicting the mean.

## Models

| Model | Idea | Cold items | Cold users |
|---|---|---|---|
| `usercf` | Pearson similarity over co-rated items, significance-weighted | item score | popularity |
| `itemcf` | Adjusted-cosine item similarity, weighted-sum prediction | item mean | popularity |
| `content` | TF-IDF item vectors, rating-centred user profile | **works from tags alone** | popularity |
| `mf` | `μ + b_u + b_i + p_u·q_i`, SGD with L2 + early stopping | bias-only estimate | popularity |
| `hybrid` | Weighted blend (2·mf + itemcf + content), candidate union | via content part | popularity |

Every model predicts on the rating scale and always returns a number:
neighbourhood estimate → item mean → user mean → global mean. Popularity is a
Bayesian average, so a single 5-star rating cannot outrank a broadly loved
item.

## Design decisions

- **Sparse indexes, never a dense matrix.** Ratings live in by-user and
  by-item maps; similarity work only touches co-rated pairs, and candidate
  generation only visits items a positive neighbour rated.
- **Significance weighting.** Similarity is scaled by `min(overlap, β)/β`, so
  two users who agree on one film don't outrank two who agree on fifty.
- **Everything stochastic is seeded.** Factor initialisation, SGD shuffling,
  holdout splits and the demo catalogue all run off a mulberry32 PRNG, so a
  training run or an evaluation is exactly reproducible.
- **Per-user holdout.** Each user contributes 20% of their ratings to the
  test set, so evaluation measures personalisation rather than cold-start
  fallback. Ranking quality is precision@k / recall@k against held-out
  items rated ≥ 4.
- **Content scores are rescaled onto the rating range** before blending,
  which is what makes a plain weighted hybrid meaningful.

## CLI

```bash
# Your own data (CSV or JSON; header optional)
node src/cli.js recommend alice --data examples/ratings.csv --items examples/items.csv --model hybrid --k 5
node src/cli.js predict alice dune --data examples/ratings.csv --model mf
node src/cli.js similar dune --data examples/ratings.csv --items examples/items.csv --model content

# Train once, serve from the saved model
node src/cli.js train --data ratings.csv --items items.csv --out model.json --factors 32 --epochs 60
node src/cli.js recommend alice --model-file model.json
node src/cli.js serve --model-file model.json --port 3000
```

Ratings CSV is `userId,itemId,rating[,timestamp]` (MovieLens exports work
as-is); items CSV is `itemId,title,tags`. Add `--json` to any read command.
Exit code 2 means a usage or input error, with the reason on stderr.

## HTTP API

```bash
curl localhost:3000/recommend/user1?k=5\&model=hybrid
curl localhost:3000/predict/user1/dune
curl localhost:3000/similar/dune?model=content
curl localhost:3000/evaluate?model=mf
curl -X POST localhost:3000/ratings -d '{"userId":"user1","itemId":"dune","rating":5}'
curl -X POST localhost:3000/items   -d '{"itemId":"heat","title":"Heat","tags":"crime heist"}'
```

## Library use

```js
const { storeFromText, Engine } = require('./src');

const store = storeFromText(ratingsCsv, itemsCsv);
const engine = new Engine(store, { mf: { factors: 32, epochs: 60, seed: 42 } });

engine.recommend('alice', 10, 'hybrid');   // [{itemId, title, score}, ...]
engine.predict('alice', 'dune', 'mf');     // 4.62
engine.similarItems('dune', 5, 'itemcf');
engine.save('model.json');                // dataset + trained factors, atomic write
const restored = Engine.load('model.json');
```

## Evaluation (built-in demo catalogue)

40 users, 24 films, 606 ratings, 125 held out:

```
  model         RMSE     MAE     P@5     R@5
  usercf      0.8546  0.6717  0.2320  0.8400
  itemcf      0.6571  0.4749  0.2560  0.9400
  content     0.9888  0.8351  0.2400  0.8800
  mf          0.7604  0.5973  0.2320  0.8600
  hybrid      0.7269  0.6003  0.2480  0.9000
  mean-base   1.2114  1.0458
```

## Project structure

```
src/
  dataset.js   RatingStore: sparse indexes, CSV/JSON parsing, popularity
  collab.js    UserCF (Pearson) and ItemCF (adjusted cosine)
  content.js   TF-IDF vectors and rating-centred user profiles
  matrix.js    Biased matrix factorization (SGD, early stopping)
  hybrid.js    Weighted blending over candidate union
  evaluate.js  Seeded per-user holdout, RMSE/MAE, precision@k/recall@k
  engine.js    Model facade, lazy caching, save/load persistence
  server.js    JSON HTTP API (node:http, no dependencies)
  cli.js       demo / recommend / predict / similar / evaluate / train / serve
  demo.js      Deterministic demo catalogue
tests/         33 node:test tests, incl. live HTTP and CLI smoke tests
examples/      Small ratings/items CSVs to try the CLI on
```

## Tests

```bash
npm test   # node --test tests/*.test.js — 33 tests, no dependencies
```

The suite covers parsing edge cases, cluster recovery for every model,
seeded reproducibility, serialisation round-trips, holdout evaluation
against the mean baseline, the HTTP API end to end, and CLI exit codes.

## Tech stack

Node.js ≥ 18, standard library only (`node:http`, `node:fs`, `node:test`).
MIT licensed.
