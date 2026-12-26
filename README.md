# Recommendation Ranking Lab

By Aventure Cloud.

> **Fictional, offline simulation.** Every item, user, and relevance grade
> here is invented. Latency numbers come from an explicit cost model, not
> from measuring a real system. It is **not production software** and
> nothing is deployed.

## Recruiter summary

A recommender that scores the whole catalog with an expensive model is too
slow; one that only shows popular items is useless. This lab implements the
standard two-stage answer: cheap candidate generation over the catalog
(seen and blocked items excluded first), then multi-signal re-ranking of
the shortlist only — relevance, quality, popularity, freshness decay, and
price fit, with a greedy diversity penalty so one category cannot flood the
list. Quality is measured with NDCG@k; cost is modelled per stage so the
candidate-limit trade-off is visible.

Proof from a real local run: **20 tests pass**, the demo exits 0, and the
evaluation gate prints `EVALUATION GATE: PASS`. The demo ranks 5 items from
an 8-item fictional catalog at NDCG@5 = 0.963 against labelled grades, with
seen/blocked items excluded and simulated latency 0.316 ms under the stated
cost model.

## Architecture

```
catalog ──> STAGE 1 candidate generation (cheap scan, all items)
              - exclude seen items and blocked categories first
              - score = 0.6 relevance + 0.4 popularity
              - keep top `candidate_limit`
        ──> STAGE 2 multi-signal ranking (shortlist only)
              - relevance / quality / log-popularity / freshness decay
                / price fit, weights validated + normalised
              - per-item score breakdown that sums to the total
              - greedy diversity re-rank (category repeat penalty)
        ──> ranked list + cold-start flag + simulated latency

ndcg_at_k() / precision_recall_at_k()  <- graded relevance evaluation
```

## Evaluation

- **NDCG@k** with graded relevance (0–3), so putting a grade-3 item first
  beats putting a grade-1 item first — plain precision cannot see that.
- Precision/recall@k reported alongside for the binary view.
- **Latency is a model**: 0.002 ms per catalog item in stage 1 plus
  0.05 ms per candidate in stage 2 (assumptions stated in code). It shows
  why the candidate cap exists; it is not a benchmark.

## Failure modes handled

- Seen items or blocked categories resurfacing → excluded in stage 1,
  before any ranking signal can promote them.
- Popular-but-irrelevant items winning → relevance carries the largest
  weight and popularity is log-scaled.
- One category flooding results → diversity penalty on repeats.
- Cold-start user (no interests) → explicit fallback to popularity/quality,
  flagged in the output instead of pretending to be personalised.
- Invalid weights (negative or all-zero) → rejected; weights normalised so
  scale cannot silently change behaviour.
- Non-deterministic ordering → deterministic tie-breaking by item id.

## How to run

Offline, Python standard library only, no network, no deployment:

```bash
python3 -m pytest -q                 # 20 tests
python3 scripts/demo.py              # fictional ranking scenario
python3 scripts/evaluation_gate.py   # prints EVALUATION GATE: PASS
```

Requires Python 3.11+ and pytest for the tests. The lab code itself has
zero third-party dependencies.

## Honest limits

- Relevance is tag overlap against a hand-written profile — no learned
  embeddings, collaborative filtering, or training data.
- No online metrics (clicks, dwell, conversion), A/B testing, or feedback
  loop; offline NDCG on 8 items proves the mechanics, not product quality.
- Latency is an assumed cost model, not measured serving performance.
- No feature store, index, or serving infrastructure.

## Built vs planned

| Item | Status |
| --- | --- |
| Two-stage candidate generation + multi-signal ranking | Built |
| Diversity re-ranking, cold-start fallback, score breakdowns | Built |
| NDCG@k / precision / recall evaluation, latency cost model | Built |
| 20 tests (allowed / reject / absent / bypass) | Built |
| Learned models, feature store, online experimentation | Planned, not built |
