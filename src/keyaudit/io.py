"""Readers and writers for items, predictions and MMLU-Pro result files."""

from __future__ import annotations

import csv
import io
import json
import os
import re
from pathlib import Path

from .core import LETTERS, Item


def _open_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".csv":
        return list(csv.DictReader(io.StringIO(text, newline="")))
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def _letter(value, n_options: int | None = None) -> str | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return LETTERS[value] if 0 <= value < len(LETTERS) else None
    s = str(value).strip()
    if not s or s.lower() in {"none", "null", "nan"}:
        return None
    s = s.strip("()[]. ").upper()
    if len(s) == 1 and s in LETTERS:
        if n_options is not None and LETTERS.index(s) >= n_options:
            return None
        return s
    return None


def load_items(path: str | Path) -> list[Item]:
    items = []
    for row in _open_rows(path):
        iid = str(row.get("id", row.get("question_id", ""))).strip()
        if not iid:
            raise ValueError(f"{path}: item without id: {row}")
        options = row.get("options")
        if isinstance(options, str):
            options = json.loads(options) if options.strip().startswith("[") else None
        n = row.get("n_options")
        n = int(n) if n not in (None, "") else (len(options) if options else None)
        key = _letter(row.get("key", row.get("answer")))
        if key is None:
            raise ValueError(f"{path}: item {iid} has no usable key")
        if n is None:
            n = max(4, LETTERS.index(key) + 1)
        items.append(
            Item(
                id=iid,
                key=key,
                n_options=n,
                question=str(row.get("question", "")),
                options=options,
                category=str(row.get("category", "")),
            )
        )
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate item ids")
    return items


def load_predictions(path: str | Path) -> dict[str, dict[str, str | None]]:
    """Long format rows {model, id, pred} (JSONL or CSV), or a wide CSV whose
    first column is ``id`` and whose other columns are models."""
    rows = _open_rows(path)
    out: dict[str, dict[str, str | None]] = {}
    if not rows:
        return out
    first = rows[0]
    if "model" in first and ("pred" in first or "prediction" in first):
        for r in rows:
            iid = str(r.get("id", r.get("question_id"))).strip()
            out.setdefault(str(r["model"]), {})[iid] = _letter(r.get("pred", r.get("prediction")))
        return out
    if "id" in first:
        for r in rows:
            iid = str(r["id"]).strip()
            for col, val in r.items():
                if col == "id":
                    continue
                out.setdefault(col, {})[iid] = _letter(val)
        return out
    raise ValueError(f"{path}: expected columns model,id,pred or a wide id,<model>... table")


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _mmlu_pro_records(path: Path) -> list[dict]:
    files = [path] if path.is_file() else sorted(
        p for p in path.rglob("*.json") if "__MACOSX" not in p.parts and p.is_file()
    )
    recs = []
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(data, list):
            recs.extend(r for r in data if isinstance(r, dict) and "question_id" in r)
    return recs


def model_name_from_path(path: Path) -> str:
    name = path.name
    for suffix in (".zip", ".json"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name.replace("model_outputs_", "")


def import_mmlu_pro(paths: list[str | Path], reference: str | None = None):
    """Read MMLU-Pro ``model_outputs_*.json`` files (or directories of
    per-category results). Items come from the reference model's copy of the
    dataset (default: the first path). Predictions from other copies are
    aligned to the reference options by option text, so files produced on
    different dataset revisions can be pooled.

    Returns (items, predictions, stats).
    """
    runs: dict[str, list[dict]] = {}
    for p in paths:
        p = Path(p)
        recs = _mmlu_pro_records(p)
        if recs:
            runs[model_name_from_path(p)] = recs
    if not runs:
        raise ValueError("no MMLU-Pro records found")
    ref_name = reference or next(iter(runs))
    if ref_name not in runs:
        raise ValueError(f"reference {ref_name!r} not among {sorted(runs)}")
    ref = {str(r["question_id"]): r for r in runs[ref_name]}
    items = []
    for iid, r in ref.items():
        items.append(
            Item(
                id=iid,
                key=_letter(r["answer"]) or LETTERS[int(r["answer_index"])],
                n_options=len(r["options"]),
                question=r.get("question", ""),
                options=list(r["options"]),
                category=r.get("category", ""),
            )
        )
    ref_opts = {iid: [_norm(o) for o in r["options"]] for iid, r in ref.items()}
    preds: dict[str, dict[str, str | None]] = {}
    stats = {"reference": ref_name, "models": len(runs), "realigned": 0, "dropped": 0}
    for name, recs in runs.items():
        out = {}
        for r in recs:
            iid = str(r["question_id"])
            if iid not in ref:
                stats["dropped"] += 1
                continue
            letter = _letter(r.get("pred"), len(r["options"]))
            if letter is None:
                out[iid] = None
                continue
            idx = LETTERS.index(letter)
            text = _norm(r["options"][idx])
            ro = ref_opts[iid]
            if idx < len(ro) and ro[idx] == text:
                out[iid] = letter
            elif text in ro:
                out[iid] = LETTERS[ro.index(text)]
                stats["realigned"] += 1
            else:
                out[iid] = None  # option no longer exists in the reference copy
                stats["dropped"] += 1
        preds[name] = out
    return items, preds, stats


def write_items(items: list[Item], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            row = {"id": it.id, "key": it.key, "n_options": it.n_options}
            if it.category:
                row["category"] = it.category
            if it.question:
                row["question"] = it.question
            if it.options:
                row["options"] = it.options
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_predictions(preds: dict[str, dict[str, str | None]], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for m in sorted(preds):
            for iid, p in preds[m].items():
                f.write(json.dumps({"model": m, "id": iid, "pred": p}) + "\n")


def ensure_dir(path: str | Path) -> None:
    os.makedirs(path, exist_ok=True)
