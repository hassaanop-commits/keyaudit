import random

import pytest

from keyaudit import Item, audit, rescore
from keyaudit.core import LETTERS


def simulate(n_items=400, n_models=15, n_flip=20, seed=0, k=10):
    rng = random.Random(seed)
    truth = {f"q{i}": rng.choice(LETTERS[:k]) for i in range(n_items)}
    difficulty = {i: rng.random() for i in truth}
    abilities = [0.25 + 0.7 * m / (n_models - 1) for m in range(n_models)]
    preds = {}
    for m, a in enumerate(abilities):
        p = {}
        for i, t in truth.items():
            p_right = max(0.05, min(0.98, a - 0.3 * (difficulty[i] - 0.5)))
            if rng.random() < p_right:
                p[i] = t
            else:
                p[i] = rng.choice([c for c in LETTERS[:k] if c != t])
        preds[f"m{m:02d}"] = p
    flipped = rng.sample(sorted(truth), n_flip)
    items = []
    for i, t in truth.items():
        key = rng.choice([c for c in LETTERS[:k] if c != t]) if i in flipped else t
        items.append(Item(id=i, key=key, n_options=k))
    return items, preds, truth, set(flipped)


def test_detects_flipped_keys_and_proposes_truth():
    items, preds, truth, flipped = simulate()
    res = audit(items, preds, frontier=5)
    suspects = {r.id for r in res.items if r.status == "suspect"}
    assert len(flipped & suspects) >= 15
    assert len(suspects - flipped) <= 2
    for r in res.items:
        if r.id in flipped & suspects:
            assert r.best == truth[r.id]


def test_em_accuracy_tracks_true_accuracy():
    items, preds, truth, _ = simulate(seed=3)
    res = audit(items, preds)
    for m, p in preds.items():
        true_acc = sum(p[i] == truth[i] for i in truth) / len(truth)
        assert abs(res.model_accuracy[m] - true_acc) < 0.04


def test_ranked_puts_flipped_first():
    items, preds, _, flipped = simulate(seed=5)
    res = audit(items, preds, frontier=5)
    top = [r.id for r in res.ranked()[: len(flipped)]]
    assert len(set(top) & flipped) >= len(flipped) - 2


def test_clean_benchmark_has_few_flags():
    items, preds, _, _ = simulate(n_flip=0, seed=9)
    res = audit(items, preds, frontier=5)
    assert sum(r.status == "suspect" for r in res.items) <= 2


def test_unparsed_and_out_of_range_predictions_are_not_votes():
    items = [Item("a", "A", 4)]
    preds = {f"m{i}": {"a": p} for i, p in enumerate(["A", None, "", "Z", "E", "B"])}
    res = audit(items, preds, min_votes=1)
    r = res.by_id["a"]
    assert r.n_votes == 2
    assert r.n_unparsed == 4
    assert r.votes == {"A": 1, "B": 1}


def test_low_coverage_and_single_option_items():
    items = [Item("a", "A", 4), Item("b", "A", 1)]
    preds = {"m1": {"a": "B", "b": "A"}, "m2": {"a": "B", "b": "A"}}
    res = audit(items, preds)
    assert res.by_id["a"].status == "low_coverage"
    assert res.by_id["b"].status == "low_coverage"
    assert res.by_id["b"].p_key_wrong == 0


def test_invalid_key_raises():
    with pytest.raises(ValueError):
        audit([Item("a", "E", 4)], {"m": {"a": "A"}})
    with pytest.raises(ValueError):
        audit([Item("a", "A", 4)], {"m": {"a": "A"}}, temperature=0)
    with pytest.raises(ValueError):
        audit([Item("a", "A", 4)], {})


def test_frontier_must_agree_for_suspect():
    # weak models all pick B, the two strong models pick the key: not a suspect
    items, preds, truth, _ = simulate(n_flip=0, seed=1, n_models=12)
    items.append(Item("x", "A", 10))
    ranked = sorted(preds, key=lambda m: int(m[1:]))
    for m in ranked[:-2]:
        preds[m]["x"] = "B"
    for m in ranked[-2:]:
        preds[m]["x"] = "A"
    res = audit(items, preds, frontier=2)
    assert res.by_id["x"].status != "suspect"


def test_rescore_counts_unparsed_as_wrong_and_applies_proposed_keys():
    items, preds, truth, flipped = simulate(seed=2)
    res = audit(items, preds, frontier=5)
    rows = {r["model"]: r for r in rescore(items, preds, res)}
    best = max(rows, key=lambda m: rows[m]["acc_proposed_keys"])
    assert rows[best]["acc_proposed_keys"] > rows[best]["acc_published"]
    assert {r["rank_published"] for r in rows.values()} == set(range(1, len(rows) + 1))
