import json
from pathlib import Path

from keyaudit.cli import main
from keyaudit.io import import_mmlu_pro, load_items, load_predictions

EX = Path(__file__).resolve().parents[1] / "examples"


def test_load_example_files():
    items = load_items(EX / "items.jsonl")
    preds = load_predictions(EX / "predictions.csv")
    assert len(items) == 30
    assert len(preds) == 12
    assert all(len(p) == 30 for p in preds.values())


def test_long_and_wide_formats_agree(tmp_path):
    wide = tmp_path / "w.csv"
    wide.write_text("id,m1,m2\nq1,A,\nq2,(b),none\n", encoding="utf-8")
    long = tmp_path / "l.jsonl"
    long.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"model": "m1", "id": "q1", "pred": "A"},
                {"model": "m2", "id": "q1", "pred": None},
                {"model": "m1", "id": "q2", "pred": "B"},
                {"model": "m2", "id": "q2", "pred": "null"},
            ]
        ),
        encoding="utf-8",
    )
    assert load_predictions(wide) == load_predictions(long)


def test_jsonl_with_unicode_line_separator(tmp_path):
    p = tmp_path / "items.jsonl"
    p.write_text(json.dumps({"id": "1", "key": "B", "question": "a\u2028b", "n_options": 4},
                            ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_items(p)[0].question == "a\u2028b"


def _mmlu_record(qid, options, answer, pred):
    return {"question_id": qid, "question": "q", "options": options,
            "answer": answer, "answer_index": "ABCDEFGHIJ".index(answer),
            "pred": pred, "category": "math", "src": "x", "cot_content": ""}


def test_import_mmlu_pro_realigns_by_option_text(tmp_path):
    ref = tmp_path / "model_outputs_ref_5shots.json"
    ref.write_text(json.dumps([_mmlu_record(1, ["1", "2", "3", "4"], "B", "B")]))
    # a later dataset copy reordered the options and fixed nothing else
    new = tmp_path / "model_outputs_new_5shots.json"
    new.write_text(json.dumps([_mmlu_record(1, ["4", "3", "2", "1"], "C", "A")]))
    gone = tmp_path / "model_outputs_gone_5shots.json"
    gone.write_text(json.dumps([_mmlu_record(1, ["1", "2", "3", "9"], "B", "D")]))
    items, preds, stats = import_mmlu_pro([ref, new, gone])
    assert items[0].key == "B" and items[0].n_options == 4
    assert preds["new_5shots"]["1"] == "D"  # "4" is option D in the reference copy
    assert preds["gone_5shots"]["1"] is None  # option "9" does not exist there
    assert stats["realigned"] == 1


def test_cli_audit_example(tmp_path, capsys):
    out = tmp_path / "r.json"
    q = tmp_path / "q.csv"
    code = main(["audit", "--items", str(EX / "items.jsonl"), "--preds", str(EX / "predictions.csv"),
                 "--frontier", "5", "--json", str(out), "--csv", str(q)])
    assert code == 0
    text = capsys.readouterr().out
    assert "suspect: 8" in text
    rep = json.loads(out.read_text())
    ids = {r["id"]: r for r in rep["items"]}
    assert ids["6224"]["proposed"] == "D"
    assert ids["9547"]["proposed"] == "G"
    import csv

    assert len(list(csv.DictReader(q.open(encoding="utf-8")))) == 8


def test_cli_fail_on_and_rescore(capsys):
    args = ["--items", str(EX / "items.jsonl"), "--preds", str(EX / "predictions.csv"), "--frontier", "5"]
    assert main(["audit", *args, "--fail-on", "3", "--top", "0"]) == 1
    assert main(["rescore", *args]) == 0
    assert "gemini-3.1-pro" in capsys.readouterr().out


def test_cli_inject_and_truth(tmp_path, capsys):
    inj = tmp_path / "i.jsonl"
    truth = tmp_path / "t.json"
    assert main(["inject", "--items", str(EX / "items.jsonl"), "--count", "3", "--seed", "1",
                 "--out", str(inj), "--truth", str(truth)]) == 0
    assert len(json.loads(truth.read_text())) == 3
    assert main(["audit", "--items", str(inj), "--preds", str(EX / "predictions.csv"),
                 "--frontier", "5", "--top", "0", "--truth", str(truth)]) == 0
    assert "known errors: 3" in capsys.readouterr().out


def test_cli_bad_input_exit_code(tmp_path, capsys):
    bad = tmp_path / "items.jsonl"
    bad.write_text('{"id": "1"}\n')
    assert main(["audit", "--items", str(bad), "--preds", str(EX / "predictions.csv")]) == 2
