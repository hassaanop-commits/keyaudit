"""Latent-truth model for auditing multiple-choice answer keys.

Each item has a published key and a set of model predictions. The true answer
is treated as a latent variable. Every model gets one accuracy parameter
(a "one-coin" Dawid-Skene annotator); its wrong answers are spread uniformly
over the other options. The published key gets a prior: it is right with
probability 1 - eps, otherwise the true answer is one of the other options.

EM alternates between the posterior over each item's true answer and the
model accuracies / key error rate implied by those posteriors. Because LLMs
share training data and make correlated mistakes, model evidence is tempered
by ``temperature`` (0 < t <= 1): each model counts as ``t`` of an
independent vote.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass
class Item:
    id: str
    key: str
    n_options: int
    question: str = ""
    options: list[str] | None = None
    category: str = ""


@dataclass
class ItemResult:
    id: str
    key: str
    n_options: int
    n_votes: int
    n_unparsed: int
    posterior: dict[str, float]
    p_key_wrong: float
    margin: float
    best: str
    best_posterior: float
    votes: dict[str, int]
    key_discrimination: float | None
    best_discrimination: float | None
    status: str
    category: str = ""
    frontier_votes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category,
            "key": self.key,
            "status": self.status,
            "p_key_wrong": round(self.p_key_wrong, 4),
            "log_odds": None if math.isinf(self.margin) else round(self.margin, 2),
            "proposed": self.best if self.best != self.key else None,
            "proposed_posterior": round(self.best_posterior, 4),
            "votes": dict(sorted(self.votes.items(), key=lambda kv: -kv[1])),
            "n_votes": self.n_votes,
            "n_unparsed": self.n_unparsed,
            "frontier_votes": self.frontier_votes,
            "key_discrimination": _r(self.key_discrimination),
            "proposed_discrimination": _r(self.best_discrimination),
        }


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 3)


@dataclass
class AuditResult:
    items: list[ItemResult]
    model_accuracy: dict[str, float]
    model_accuracy_vs_key: dict[str, float]
    key_error_rate: float
    temperature: float
    iterations: int
    by_id: dict[str, ItemResult] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.by_id = {r.id: r for r in self.items}

    def ranked(self) -> list[ItemResult]:
        return sorted(self.items, key=lambda r: (-r.margin, r.id))

    def flagged(self, status: str | None = None) -> list[ItemResult]:
        out = [r for r in self.ranked() if r.status != "ok"]
        if status:
            out = [r for r in out if r.status == status]
        return out


def _clip(p: float, lo: float = 1e-4, hi: float = 1 - 1e-4) -> float:
    return min(hi, max(lo, p))


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def audit(
    items: list[Item],
    predictions: dict[str, dict[str, str | None]],
    temperature: float = 0.3,
    iterations: int = 30,
    suspect_threshold: float = 0.5,
    contested_threshold: float = 0.5,
    min_votes: int = 5,
    frontier: int = 10,
    frontier_agreement: float = 0.8,
) -> AuditResult:
    """Audit answer keys.

    ``predictions`` maps model name -> {item id -> predicted letter or None}.
    ``frontier`` is the number of most accurate models (by EM accuracy) whose
    agreement (share of their parsed votes, at least ``frontier_agreement``)
    must back a proposed key before an item is marked ``rekey``.
    """
    if not 0 < temperature <= 1:
        raise ValueError("temperature must be in (0, 1]")
    models = sorted(predictions)
    if not models:
        raise ValueError("no predictions")
    for it in items:
        if LETTERS.find(it.key) < 0 or LETTERS.index(it.key) >= max(1, it.n_options):
            raise ValueError(f"item {it.id}: key {it.key!r} outside {it.n_options} options")
    index = {it.id: it for it in items}

    # votes[i] = list of (model index, letter); unparsed counted separately
    votes: dict[str, list[tuple[int, str]]] = {it.id: [] for it in items}
    unparsed: dict[str, int] = {it.id: 0 for it in items}
    for mi, m in enumerate(models):
        for iid, pred in predictions[m].items():
            if iid not in index:
                continue
            if pred is None or pred == "":
                unparsed[iid] += 1
                continue
            pred = str(pred).strip().upper()
            k = index[iid].n_options
            if len(pred) != 1 or LETTERS.find(pred) < 0 or LETTERS.index(pred) >= k:
                unparsed[iid] += 1
                continue
            votes[iid].append((mi, pred))

    # initial accuracies against the published key
    correct = [0] * len(models)
    total = [0] * len(models)
    for it in items:
        for mi, letter in votes[it.id]:
            total[mi] += 1
            correct[mi] += letter == it.key
    acc_vs_key = [(c + 1) / (n + 2) for c, n in zip(correct, total)]
    acc = list(acc_vs_key)
    eps = 0.02
    t = temperature

    post: dict[str, dict[str, float]] = {}
    margins: dict[str, float] = {}
    it_count = 0
    for it_count in range(1, iterations + 1):
        # E-step
        logs_right = [math.log(_clip(a)) for a in acc]
        new_post: dict[str, dict[str, float]] = {}
        for it in items:
            k = it.n_options
            letters = LETTERS[:k]
            if k < 2:
                new_post[it.id] = {it.key: 1.0}
                margins[it.id] = float("-inf")
                continue
            score = {}
            bonus = {c: 0.0 for c in letters}
            for mi, letter in votes[it.id]:
                a = _clip(acc[mi])
                # log p(vote | truth=letter) - log p(vote | truth!=letter)
                bonus[letter] += logs_right[mi] - math.log((1 - a) / (k - 1))
            for c in letters:
                prior = math.log(1 - eps) if c == it.key else math.log(eps / (k - 1))
                score[c] = prior + t * bonus[c]
            mx = max(score.values())
            z = sum(math.exp(s - mx) for s in score.values())
            new_post[it.id] = {c: math.exp(s - mx) / z for c, s in score.items()}
            alt = max((s for c, s in score.items() if c != it.key), default=score[it.key])
            margins[it.id] = alt - score[it.key]
        # M-step
        exp_correct = [0.0] * len(models)
        for it in items:
            q = new_post[it.id]
            for mi, letter in votes[it.id]:
                exp_correct[mi] += q[letter]
        new_acc = [(e + 1) / (n + 2) for e, n in zip(exp_correct, total)]
        new_eps = sum(1 - new_post[it.id][it.key] for it in items) / max(1, len(items))
        new_eps = min(0.5, max(1e-4, new_eps))
        delta = max([abs(x - y) for x, y in zip(new_acc, acc)] + [abs(new_eps - eps)])
        acc, eps, post = new_acc, new_eps, new_post
        if delta < 1e-6:
            break

    # option-level discrimination: correlation across models between choosing
    # an option and the model's accuracy on the other items (rest score).
    rest_base_c = [0.0] * len(models)
    for it in items:
        q = post[it.id]
        for mi, letter in votes[it.id]:
            rest_base_c[mi] += q[letter]

    ranked_models = sorted(range(len(models)), key=lambda i: (-acc[i], models[i]))
    front = set(ranked_models[: max(1, min(frontier, len(models)))])

    results = []
    for it in items:
        q = post[it.id]
        vs = votes[it.id]
        counts: dict[str, int] = {}
        for _, letter in vs:
            counts[letter] = counts.get(letter, 0) + 1
        best = max(q, key=lambda c: (q[c], c == it.key))
        p_wrong = 1 - q[it.key]

        def disc(option: str) -> float | None:
            xs, ys = [], []
            for mi, letter in vs:
                n = total[mi] - 1
                if n <= 0:
                    continue
                ys.append((rest_base_c[mi] - q[letter]) / n)
                xs.append(1.0 if letter == option else 0.0)
            return _pearson(xs, ys)

        kd = disc(it.key)
        bd = disc(best) if best != it.key else kd
        fv = [letter for mi, letter in vs if mi in front]
        f_best = sum(letter == best for letter in fv)
        f_key = sum(letter == it.key for letter in fv)
        need = max(2, math.ceil(frontier_agreement * len(fv) - 1e-9))
        frontier_backs = best != it.key and len(fv) >= 2 and f_best >= need
        if len(vs) < min_votes or it.n_options < 2:
            status = "low_coverage"
        elif p_wrong >= suspect_threshold and frontier_backs:
            status = "suspect"
        elif best != it.key and (p_wrong >= contested_threshold and f_best * 2 > len(fv)):
            status = "contested"
        else:
            status = "ok"
        results.append(
            ItemResult(
                id=it.id,
                key=it.key,
                n_options=it.n_options,
                n_votes=len(vs),
                n_unparsed=unparsed[it.id],
                posterior=q,
                p_key_wrong=p_wrong,
                margin=margins[it.id],
                best=best,
                best_posterior=q[best],
                votes=counts,
                key_discrimination=kd,
                best_discrimination=bd,
                status=status,
                category=it.category,
                frontier_votes={"proposed": f_best, "key": f_key, "parsed": len(fv)},
            )
        )

    return AuditResult(
        items=results,
        model_accuracy={m: acc[i] for i, m in enumerate(models)},
        model_accuracy_vs_key={m: acc_vs_key[i] for i, m in enumerate(models)},
        key_error_rate=eps,
        temperature=temperature,
        iterations=it_count,
    )


def rescore(
    items: list[Item],
    predictions: dict[str, dict[str, str | None]],
    result: AuditResult,
    statuses: tuple[str, ...] = ("suspect",),
) -> list[dict]:
    """Accuracy of each model under the published key, with flagged items
    removed, and with proposed keys applied. Unparsed predictions count as
    wrong, as most harnesses score them."""
    flagged = {r.id: r for r in result.items if r.status in statuses}
    rows = []
    for m in sorted(predictions):
        p = predictions[m]
        n = c_orig = c_rekey = n_drop = c_drop = 0
        for it in items:
            if it.id not in p:
                continue
            pred = p[it.id]
            pred = None if pred is None else str(pred).strip().upper()
            n += 1
            c_orig += pred == it.key
            r = flagged.get(it.id)
            c_rekey += pred == (r.best if r else it.key)
            if r is None:
                n_drop += 1
                c_drop += pred == it.key
        if n == 0:
            continue
        rows.append(
            {
                "model": m,
                "n": n,
                "acc_published": c_orig / n,
                "acc_without_flagged": c_drop / n_drop if n_drop else 0.0,
                "acc_proposed_keys": c_rekey / n,
            }
        )
    for col in ("acc_published", "acc_proposed_keys"):
        order = sorted(rows, key=lambda r: (-r[col], r["model"]))
        for rank, r in enumerate(order, 1):
            r["rank_" + col.split("_", 1)[1]] = rank
    return rows
