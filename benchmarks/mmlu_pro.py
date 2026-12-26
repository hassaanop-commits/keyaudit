"""Reproduce the MMLU-Pro numbers in the README.

    git clone --depth 1 https://github.com/TIGER-AI-Lab/MMLU-Pro
    mkdir runs && for z in MMLU-Pro/eval_results/*.zip; do d=runs/$(basename "$z" .zip); \
        mkdir -p "$d" && unzip -q -o "$z" -d "$d"; done
    python benchmarks/mmlu_pro.py runs

Uses the v1 dataset copy (Llama-2-7b-hf run) as the published key, pools all
47 runs that share its question ids (Meta-Llama-3-70B-Instruct was run on an
earlier copy with different ids and is skipped), and checks the audit against
the keys TIGER-Lab later changed in the copies used by newer runs.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from keyaudit import audit, rescore  # noqa: E402
from keyaudit.core import LETTERS  # noqa: E402
from keyaudit.io import _mmlu_pro_records, import_mmlu_pro  # noqa: E402

REFERENCE = "Llama-2-7b-hf_5shots"
SKIP = ("Meta-Llama-3-70B-Instruct_5shots",)
REVISED_COPIES = ("gpt-4o-2024-08-06_5shots", "gemini-3.1-pro_5-shots")


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main(root: str) -> None:
    runs = sorted(p for p in Path(root).iterdir() if p.name.startswith("model_outputs_"))
    runs = [p for p in runs if not any(s in p.name for s in SKIP)]
    ref = [p for p in runs if REFERENCE in p.name]
    runs = ref + [p for p in runs if p not in ref]
    items, preds, stats = import_mmlu_pro(runs)
    by_id = {it.id: it for it in items}

    # keys TIGER-Lab changed to another existing option in later copies
    official: dict[str, str] = {}
    for p in runs:
        if not any(c in p.name for c in REVISED_COPIES):
            continue
        for r in _mmlu_pro_records(p):
            it = by_id.get(str(r["question_id"]))
            if it is None:
                continue
            new = norm(r["options"][r["answer_index"]])
            opts = [norm(o) for o in it.options]
            if new != opts[LETTERS.index(it.key)] and new in opts:
                official.setdefault(it.id, LETTERS[opts.index(new)])

    res = audit(items, preds)
    st = Counter(r.status for r in res.items)
    sus = [r for r in res.ranked() if r.status == "suspect"]
    out = {
        "models": stats["models"],
        "items": len(items),
        "realigned_predictions": stats["realigned"],
        "status_counts": dict(st),
        "official_rekeys": len(official),
        "official_flagged_suspect": sum(r.id in official for r in sus),
        "official_proposed_matches": sum(r.best == official.get(r.id) for r in sus),
        "official_flagged_contested": sum(
            res.by_id[i].status == "contested" for i in official
        ),
        "official_in_top_k_suspect": {k: sum(r.id in official for r in sus[:k]) for k in (25, 100, 653)},
    }

    # official rekeys by frontier agreement against the key
    strata = Counter()
    hits = Counter()
    for r in res.items:
        fv = r.frontier_votes
        if not fv.get("parsed") or r.best == r.key:
            continue
        n = fv["proposed"]
        b = "10" if n == 10 else "8-9" if n >= 8 else "6-7" if n >= 6 else None
        if b:
            strata[b] += 1
            hits[b] += r.id in official
    out["frontier_strata"] = {b: {"items": strata[b], "official_rekeys": hits[b]} for b in ("10", "8-9", "6-7")}

    # share of each frontier model's misses that fall on suspect items
    sus_ids = {r.id for r in sus}
    front = sorted(res.model_accuracy, key=lambda m: -res.model_accuracy_vs_key[m])[:3]
    share = {}
    for m in front:
        miss = [i for i, p in preds[m].items() if p != by_id[i].key]
        share[m] = {"misses": len(miss), "on_suspect": sum(i in sus_ids for i in miss)}
    out["frontier_misses_on_suspect"] = share
    rows = rescore(items, preds, res)
    out["models_changing_rank"] = sum(r["rank_published"] != r["rank_proposed_keys"] for r in rows)
    out["max_rank_shift"] = max(abs(r["rank_published"] - r["rank_proposed_keys"]) for r in rows)
    out["suspect_by_category"] = dict(Counter(by_id[r.id].category for r in sus).most_common())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
