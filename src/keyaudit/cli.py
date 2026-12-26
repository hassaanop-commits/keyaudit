"""Command-line interface for keyaudit."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import __version__
from .core import LETTERS, AuditResult, Item, audit, rescore
from .io import import_mmlu_pro, load_items, load_predictions, write_items, write_predictions


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--items", required=True, help="items file (JSONL/JSON/CSV with id, key)")
    p.add_argument("--preds", required=True, help="predictions (long model,id,pred or wide id,<model>...)")
    p.add_argument("--temperature", type=float, default=0.3,
                   help="weight of each model as a fraction of an independent vote (default 0.3)")
    p.add_argument("--frontier", type=int, default=10,
                   help="number of most accurate models whose agreement is required (default 10)")
    p.add_argument("--agreement", type=float, default=0.8,
                   help="share of frontier votes that must back the proposed key (default 0.8)")
    p.add_argument("--min-votes", type=int, default=5, help="fewer parsed votes -> low_coverage")


def _run(args) -> tuple[list[Item], dict, AuditResult]:
    items = load_items(args.items)
    preds = load_predictions(args.preds)
    res = audit(
        items,
        preds,
        temperature=args.temperature,
        frontier=args.frontier,
        frontier_agreement=args.agreement,
        min_votes=args.min_votes,
    )
    return items, preds, res


def _fmt_votes(votes: dict[str, int], key: str, n: int = 3) -> str:
    parts = []
    for letter, c in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[:n]:
        parts.append(f"{letter}{'*' if letter == key else ''}:{c}")
    return " ".join(parts)


def _summary(res: AuditResult, items: list[Item], preds: dict) -> list[str]:
    st = Counter(r.status for r in res.items)
    front = sorted(res.model_accuracy, key=lambda m: (-res.model_accuracy[m], m))[:10]
    lines = [
        f"items: {len(items)}   models: {len(preds)}   frontier: "
        + ", ".join(front[: min(len(front), 5)]) + (" ..." if len(front) > 5 else ""),
        f"suspect: {st['suspect']}   contested: {st['contested']}   "
        f"low_coverage: {st['low_coverage']}   ok: {st['ok']}",
    ]
    return lines


def cmd_audit(args) -> int:
    items, preds, res = _run(args)
    out = sys.stdout
    for line in _summary(res, items, preds):
        print(line, file=out)
    flagged = res.flagged()
    if args.status:
        flagged = [r for r in flagged if r.status == args.status]
    by_id = {it.id: it for it in items}
    if flagged and args.top:
        print("", file=out)
        print(f"{'id':>8}  {'status':9} {'key':>3} -> {'prop':4} {'p_wrong':>7}  {'frontier':>8}  votes (* = key)", file=out)
        for r in flagged[: args.top]:
            fv = r.frontier_votes
            fr = f"{fv.get('proposed', 0)}/{fv.get('parsed', 0)}"
            cat = f"  [{by_id[r.id].category}]" if by_id[r.id].category else ""
            print(
                f"{r.id:>8}  {r.status:9} {r.key:>3} -> {r.best if r.best != r.key else '-':4} "
                f"{r.p_key_wrong:7.3f}  {fr:>8}  {_fmt_votes(r.votes, r.key)}{cat}",
                file=out,
            )
    if args.truth:
        truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
        hit = [r for r in res.items if r.id in truth and r.status == "suspect"]
        cont = [r for r in res.items if r.id in truth and r.status == "contested"]
        restored = sum(r.best == truth[r.id] for r in hit)
        print("", file=out)
        print(
            f"known errors: {len(truth)}   flagged suspect: {len(hit)}   "
            f"proposed key matches: {restored}   contested: {len(cont)}",
            file=out,
        )
    if args.json:
        payload = {
            "version": __version__,
            "settings": {
                "temperature": res.temperature,
                "frontier": args.frontier,
                "agreement": args.agreement,
            },
            "model_accuracy_em": {m: round(a, 4) for m, a in sorted(res.model_accuracy.items())},
            "model_accuracy_published_key": {
                m: round(a, 4) for m, a in sorted(res.model_accuracy_vs_key.items())
            },
            "counts": dict(Counter(r.status for r in res.items)),
            "items": [r.to_dict() for r in res.ranked() if r.status != "ok"],
        }
        Path(args.json).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "category", "status", "key", "proposed", "p_key_wrong",
                        "frontier_proposed", "frontier_key", "frontier_parsed", "votes", "question",
                        "key_text", "proposed_text"])
            for r in flagged:
                it = by_id[r.id]
                opt = it.options or []
                ki, bi = LETTERS.index(r.key), LETTERS.index(r.best)
                w.writerow([
                    r.id, it.category, r.status, r.key, r.best if r.best != r.key else "",
                    round(r.p_key_wrong, 4), r.frontier_votes.get("proposed"),
                    r.frontier_votes.get("key"), r.frontier_votes.get("parsed"),
                    _fmt_votes(r.votes, r.key, 10), it.question,
                    opt[ki] if ki < len(opt) else "", opt[bi] if bi < len(opt) and r.best != r.key else "",
                ])
    if args.fail_on is not None and sum(r.status == "suspect" for r in res.items) > args.fail_on:
        return 1
    return 0


def cmd_rescore(args) -> int:
    items, preds, res = _run(args)
    statuses = ("suspect", "contested") if args.include_contested else ("suspect",)
    rows = rescore(items, preds, res, statuses=statuses)
    n_flag = sum(r.status in statuses for r in res.items)
    print(f"flagged items removed or re-keyed: {n_flag} ({', '.join(statuses)})")
    print(f"{'model':40} {'published':>9} {'w/o flagged':>11} {'proposed':>8}  rank")
    rows.sort(key=lambda r: r["rank_published"])
    for r in rows[: args.top] if args.top else rows:
        move = r["rank_published"] - r["rank_proposed_keys"]
        mv = f"{r['rank_published']:>2} -> {r['rank_proposed_keys']:>2}" + (f" ({move:+d})" if move else "")
        print(f"{r['model'][:40]:40} {r['acc_published']*100:8.2f}% {r['acc_without_flagged']*100:10.2f}% "
              f"{r['acc_proposed_keys']*100:7.2f}%  {mv}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


def cmd_import(args) -> int:
    items, preds, stats = import_mmlu_pro(args.paths, reference=args.reference)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_items(items, out / "items.jsonl")
    write_predictions(preds, out / "predictions.jsonl")
    print(f"reference copy: {stats['reference']}   models: {stats['models']}   items: {len(items)}")
    print(f"predictions realigned by option text: {stats['realigned']}   unmatched: {stats['dropped']}")
    print(f"wrote {out / 'items.jsonl'} and {out / 'predictions.jsonl'}")
    return 0


def cmd_inject(args) -> int:
    items = load_items(args.items)
    rng = random.Random(args.seed)
    eligible = [it for it in items if it.n_options >= 2]
    k = args.count if args.count is not None else round(args.rate * len(eligible))
    chosen = rng.sample(eligible, min(k, len(eligible)))
    truth = {}
    for it in chosen:
        truth[it.id] = it.key
        it.key = rng.choice([c for c in LETTERS[: it.n_options] if c != it.key])
    write_items(items, args.out)
    Path(args.truth).write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(f"flipped {len(truth)} keys -> {args.out}; original keys -> {args.truth}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="keyaudit",
        description="Find wrong answer keys in multiple-choice benchmarks from model predictions.",
    )
    p.add_argument("--version", action="version", version=f"keyaudit {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="rank items whose key the strongest models contradict")
    _add_model_args(a)
    a.add_argument("--top", type=int, default=20, help="rows to print (0 = none)")
    a.add_argument("--status", choices=["suspect", "contested", "low_coverage"], help="print only this status")
    a.add_argument("--json", help="write full report as JSON")
    a.add_argument("--csv", help="write a review queue as CSV")
    a.add_argument("--truth", help="JSON {id: true key} of known errors (e.g. from `inject`) to score recall")
    a.add_argument("--fail-on", type=int, help="exit 1 if more than N items are suspect (for CI)")
    a.set_defaults(func=cmd_audit)

    r = sub.add_parser("rescore", help="model accuracy and ranks with flagged items removed or re-keyed")
    _add_model_args(r)
    r.add_argument("--include-contested", action="store_true")
    r.add_argument("--top", type=int, default=0)
    r.add_argument("--json")
    r.set_defaults(func=cmd_rescore)

    i = sub.add_parser("import-mmlu-pro", help="convert MMLU-Pro model_outputs files to items + predictions")
    i.add_argument("paths", nargs="+", help="model_outputs_*.json files or directories")
    i.add_argument("--reference", help="model whose dataset copy defines the items (default: first)")
    i.add_argument("--out", required=True)
    i.set_defaults(func=cmd_import)

    j = sub.add_parser("inject", help="flip a random subset of keys to measure detection")
    j.add_argument("--items", required=True)
    g = j.add_mutually_exclusive_group()
    g.add_argument("--rate", type=float, default=0.01)
    g.add_argument("--count", type=int)
    j.add_argument("--seed", type=int, default=0)
    j.add_argument("--out", required=True)
    j.add_argument("--truth", required=True)
    j.set_defaults(func=cmd_inject)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as e:
        print(f"keyaudit: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
