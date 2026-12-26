"""Recommendation ranking: fictional, offline simulation.

By Aventure Cloud.

Simulates a two-stage recommender: cheap candidate generation over the whole
catalog, then an expensive multi-signal re-ranking of the shortlist only.
Latency numbers come from an explicit cost model (labelled simulated), not
from measuring a real system. Quality is measured with NDCG@k against
labelled relevance grades.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# Simulated per-item costs. These are assumptions for the model, not timings.
STAGE1_MS_PER_ITEM = 0.002
STAGE2_MS_PER_CANDIDATE = 0.05


@dataclass(frozen=True)
class Item:
    item_id: str
    category: str
    tags: frozenset
    popularity: float      # 0..1
    quality: float         # 0..1
    age_days: float        # freshness input
    price_tier: int        # 1 cheap .. 3 premium


@dataclass(frozen=True)
class UserProfile:
    interests: dict = field(default_factory=dict)   # tag -> weight 0..1
    seen: frozenset = frozenset()
    blocked_categories: frozenset = frozenset()
    preferred_price_tier: int = 2


@dataclass(frozen=True)
class RankWeights:
    relevance: float = 0.45
    quality: float = 0.20
    popularity: float = 0.15
    freshness: float = 0.10
    price_fit: float = 0.10

    def normalised(self) -> dict:
        raw = {"relevance": self.relevance, "quality": self.quality,
               "popularity": self.popularity, "freshness": self.freshness,
               "price_fit": self.price_fit}
        if any(v < 0 for v in raw.values()) or sum(raw.values()) <= 0:
            raise ValueError("weights must be non-negative and not all zero")
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}


def _relevance(item: Item, user: UserProfile) -> float:
    if not user.interests:
        return 0.0
    matched = sum(user.interests.get(t, 0.0) for t in item.tags)
    return min(matched / max(sum(user.interests.values()), 1e-9), 1.0)


def generate_candidates(catalog: list, user: UserProfile, limit: int = 50) -> list:
    """Stage 1: cheap scan. Excludes seen/blocked before any ranking."""
    if limit < 1:
        raise ValueError("candidate limit must be >= 1")
    pool = [i for i in catalog
            if i.item_id not in user.seen and i.category not in user.blocked_categories]
    pool.sort(key=lambda i: (-(0.6 * _relevance(i, user) + 0.4 * i.popularity),
                             i.item_id))
    return pool[:limit]


def score_breakdown(item: Item, user: UserProfile, weights: RankWeights) -> dict:
    """Stage-2 signals. Components sum to the total score."""
    w = weights.normalised()
    signals = {
        "relevance": _relevance(item, user),
        "quality": item.quality,
        "popularity": math.log1p(item.popularity * 9) / math.log(10),
        "freshness": math.exp(-item.age_days / 30.0),
        "price_fit": 1.0 - abs(item.price_tier - user.preferred_price_tier) / 2.0,
    }
    parts = {k: w[k] * signals[k] for k in signals}
    parts["total"] = sum(parts.values())
    return parts


def rank(catalog: list, user: UserProfile, *, top_k: int = 10,
         candidate_limit: int = 50, weights: RankWeights = RankWeights(),
         diversity_penalty: float = 0.05) -> dict:
    """Full pipeline with greedy diversity re-ranking and simulated latency."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    candidates = generate_candidates(catalog, user, candidate_limit)
    scored = [(item, score_breakdown(item, user, weights)) for item in candidates]
    selected, chosen_categories = [], []
    remaining = list(scored)
    while remaining and len(selected) < top_k:
        def adjusted(pair):
            item, parts = pair
            repeats = chosen_categories.count(item.category)
            return parts["total"] - diversity_penalty * repeats
        best = max(remaining, key=lambda p: (adjusted(p), p[0].item_id))
        remaining.remove(best)
        selected.append({"item_id": best[0].item_id, "category": best[0].category,
                         "score": round(best[1]["total"], 4),
                         "breakdown": {k: round(v, 4) for k, v in best[1].items()}})
        chosen_categories.append(best[0].category)
    latency_ms = (len(catalog) * STAGE1_MS_PER_ITEM
                  + len(candidates) * STAGE2_MS_PER_CANDIDATE)
    return {"results": selected,
            "cold_start": not user.interests,
            "catalog_size": len(catalog),
            "candidates_scored": len(candidates),
            "simulated_latency_ms": round(latency_ms, 3)}


def ndcg_at_k(ranked_ids: list, relevance: dict, k: int) -> float:
    """NDCG@k with graded relevance (0 = irrelevant)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    def dcg(ids):
        return sum((2 ** relevance.get(i, 0) - 1) / math.log2(rank + 2)
                   for rank, i in enumerate(ids[:k]))
    ideal = sorted(relevance, key=lambda i: -relevance[i])
    ideal_dcg = dcg(ideal)
    return dcg(ranked_ids) / ideal_dcg if ideal_dcg > 0 else 0.0


def precision_recall_at_k(ranked_ids: list, relevant, k: int) -> dict:
    relevant = set(relevant)
    top = ranked_ids[:k]
    hits = len([i for i in top if i in relevant])
    return {"precision_at_k": hits / max(len(top), 1),
            "recall_at_k": hits / len(relevant) if relevant else 0.0}


def _demo_catalog() -> list:
    rows = [
        ("item-01", "books", {"python", "ai"}, 0.80, 0.95, 5, 2),
        ("item-02", "books", {"python"}, 0.60, 0.85, 40, 1),
        ("item-03", "courses", {"ai", "agents"}, 0.90, 0.92, 2, 3),
        ("item-04", "courses", {"cooking"}, 0.95, 0.90, 1, 2),
        ("item-05", "books", {"ai", "agents"}, 0.40, 0.98, 10, 2),
        ("item-06", "gear", {"python"}, 0.30, 0.60, 90, 3),
        ("item-07", "courses", {"python", "agents"}, 0.70, 0.88, 3, 2),
        ("item-08", "books", {"history"}, 0.85, 0.93, 20, 1),
    ]
    return [Item(i, c, frozenset(t), p, q, a, tier) for i, c, t, p, q, a, tier in rows]


def run_demo() -> dict:
    catalog = _demo_catalog()
    user = UserProfile(interests={"python": 1.0, "ai": 0.9, "agents": 0.8},
                       seen=frozenset({"item-02"}),
                       blocked_categories=frozenset({"gear"}))
    out = rank(catalog, user, top_k=5, candidate_limit=6)
    ids = [r["item_id"] for r in out["results"]]
    grades = {"item-01": 3, "item-03": 3, "item-05": 2, "item-07": 2,
              "item-04": 0, "item-08": 0}
    return {"scenario": "fictional two-stage recommendation ranking",
            "ranked": ids,
            "seen_item_returned": "item-02" in ids,
            "blocked_category_returned": "item-06" in ids,
            "ndcg_at_5": round(ndcg_at_k(ids, grades, 5), 4),
            "candidates_scored": out["candidates_scored"],
            "simulated_latency_ms": out["simulated_latency_ms"],
            "cold_start": out["cold_start"]}


def run_evaluation() -> list:
    catalog = _demo_catalog()
    user = UserProfile(interests={"python": 1.0, "ai": 0.9},
                       seen=frozenset({"item-02"}),
                       blocked_categories=frozenset({"gear"}))
    ids = [r["item_id"] for r in rank(catalog, user, top_k=5)["results"]]
    checks = [
        ("seen items excluded in stage 1", "item-02" not in ids),
        ("blocked category excluded in stage 1", "item-06" not in ids),
        ("relevant item ranked first", ids[0] in {"item-01", "item-03", "item-05", "item-07"}),
        ("ndcg of perfect ranking is 1.0",
         abs(ndcg_at_k(["a", "b"], {"a": 3, "b": 1}, 2) - 1.0) < 1e-9),
        ("cold-start user still gets results",
         len(rank(catalog, UserProfile(), top_k=3)["results"]) == 3),
    ]
    return checks
