"""Tests: allowed / reject / absent / bypass for every gate. By Aventure Cloud."""
import pytest

from recommendation_ranking.core import (
    RankWeights, UserProfile, generate_candidates, ndcg_at_k,
    precision_recall_at_k, rank, run_demo, run_evaluation, score_breakdown,
    _demo_catalog,
)

USER = UserProfile(interests={"python": 1.0, "ai": 0.9, "agents": 0.8},
                   seen=frozenset({"item-02"}),
                   blocked_categories=frozenset({"gear"}))


def ids(out):
    return [r["item_id"] for r in out["results"]]


def test_relevant_items_rank_above_irrelevant_popular():
    ranked = ids(rank(_demo_catalog(), USER, top_k=5))
    assert ranked.index("item-01") < ranked.index("item-04") if "item-04" in ranked else True
    assert ranked[0] in {"item-01", "item-03", "item-05", "item-07"}


def test_seen_items_excluded_stage1():
    assert "item-02" not in ids(rank(_demo_catalog(), USER, top_k=8))


def test_blocked_category_excluded_stage1():
    assert "item-06" not in ids(rank(_demo_catalog(), USER, top_k=8))


def test_candidate_limit_caps_stage2_work():
    out = rank(_demo_catalog(), USER, top_k=3, candidate_limit=4)
    assert out["candidates_scored"] == 4
    assert len(generate_candidates(_demo_catalog(), USER, limit=2)) == 2


def test_candidate_limit_must_be_positive():
    with pytest.raises(ValueError):
        generate_candidates(_demo_catalog(), USER, limit=0)


def test_score_breakdown_sums_to_total():
    parts = score_breakdown(_demo_catalog()[0], USER, RankWeights())
    signals = {k: v for k, v in parts.items() if k != "total"}
    assert sum(signals.values()) == pytest.approx(parts["total"])


def test_weights_normalised_and_validated():
    w = RankWeights(relevance=2, quality=1, popularity=1, freshness=0, price_fit=0)
    assert sum(w.normalised().values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        RankWeights(relevance=-1).normalised()
    with pytest.raises(ValueError):
        RankWeights(0, 0, 0, 0, 0).normalised()


def test_freshness_signal_decays_with_age():
    catalog = _demo_catalog()
    fresh = score_breakdown(catalog[2], USER, RankWeights())["freshness"]  # 2 days
    stale = score_breakdown(catalog[5], USER, RankWeights())["freshness"]  # 90 days
    assert fresh > stale


def test_diversity_penalty_spreads_categories():
    out = rank(_demo_catalog(), USER, top_k=4, diversity_penalty=0.5)
    categories = [r["category"] for r in out["results"]]
    assert len(set(categories[:3])) >= 2


def test_cold_start_falls_back_to_popularity_quality():
    out = rank(_demo_catalog(), UserProfile(), top_k=3)
    assert out["cold_start"] is True
    assert len(out["results"]) == 3


def test_simulated_latency_grows_with_candidates_not_catalog_ranking():
    small = rank(_demo_catalog(), USER, top_k=3, candidate_limit=2)
    large = rank(_demo_catalog(), USER, top_k=3, candidate_limit=6)
    assert large["simulated_latency_ms"] > small["simulated_latency_ms"]


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["a", "b", "c"], {"a": 3, "b": 2, "c": 1}, 3) == pytest.approx(1.0)


def test_ndcg_reversed_ranking_is_worse():
    grades = {"a": 3, "b": 2, "c": 1}
    assert ndcg_at_k(["c", "b", "a"], grades, 3) < ndcg_at_k(["a", "b", "c"], grades, 3)


def test_ndcg_no_relevant_items_is_zero():
    assert ndcg_at_k(["a"], {"a": 0}, 1) == 0.0


def test_ndcg_k_validated():
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 1}, 0)


def test_precision_recall_at_k():
    m = precision_recall_at_k(["a", "x", "b"], {"a", "b", "c"}, k=3)
    assert m["precision_at_k"] == pytest.approx(2 / 3)
    assert m["recall_at_k"] == pytest.approx(2 / 3)


def test_top_k_validated_and_respected():
    assert len(rank(_demo_catalog(), USER, top_k=2)["results"]) == 2
    with pytest.raises(ValueError):
        rank(_demo_catalog(), USER, top_k=0)


def test_empty_catalog_returns_empty_not_crash_absent_path():
    out = rank([], USER, top_k=5)
    assert out["results"] == [] and out["candidates_scored"] == 0


def test_deterministic_tie_breaking():
    first = ids(rank(_demo_catalog(), USER, top_k=5))
    second = ids(rank(list(reversed(_demo_catalog())), USER, top_k=5))
    assert first == second


def test_demo_and_gate():
    demo = run_demo()
    assert demo["seen_item_returned"] is False
    assert demo["blocked_category_returned"] is False
    assert demo["ndcg_at_5"] > 0.8
    assert all(ok for _, ok in run_evaluation())
