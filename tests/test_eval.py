import json
from pathlib import Path

import pytest

from eval.data import fixed_splits, load_examples, load_split
from eval.metrics import retrieval_score
from eval.prompt import MAX_NEW_TOKENS, build_input_ids
from eval.stats import main as report, mcnemar, read_run
from scripts import run_full_cache
from scripts.run_eval import compatible_run_metadata, evaluate


def example(index):
    return {"_id": str(index), "context": "Paragraph 1: España", "input": "An abstract.",
            "answers": ["Paragraph 1"]}


def dump_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def test_unicode_loader_and_fixed_manifest(tmp_path):
    raw = tmp_path / "data.jsonl"
    dump_rows(raw, [example(i) for i in range(200)])
    rows = load_examples(raw)
    assert rows[0] == example(0)
    split = fixed_splits(rows)
    assert fixed_splits(rows[::-1]) == split
    assert len(split["tune"]) == 20 and len(split["test"]) == 180
    assert set(split["tune"]).isdisjoint(split["test"])
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(split))
    assert [r["_id"] for r in load_split(path, rows, "tune")] == split["tune"]
    split["test"][0] = split["tune"][0]
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="manifest"):
        load_split(path, rows, "test")


def test_checked_in_split_ids_are_reproducible():
    path = Path(__file__).resolve().parents[1] / "data/splits.json"
    manifest = json.loads(path.read_text())
    ids = manifest["tune"] + manifest["test"]
    assert fixed_splits([{"_id": eid} for eid in ids]) == manifest


@pytest.mark.parametrize("rows", [
    [example(0), example(0)], [dict(example(0), answers=[])],
    [dict(example(0), answers=["Paragraph 31"])], [dict(example(0), context="")],
])
def test_reject_invalid_examples(tmp_path, rows):
    path = tmp_path / "data.jsonl"
    dump_rows(path, rows)
    with pytest.raises(ValueError):
        load_examples(path)


def test_prompt_matches_b_and_preserves_text():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages, kwargs

    row = example(0)
    row["context"] *= 2000
    messages, options = build_input_ids(Tokenizer(), row)
    assert messages == [{"role": "user", "content": run_full_cache.PROMPT.format(**row)}]
    assert options == dict(add_generation_prompt=True, return_tensors="pt", truncation=False)
    assert MAX_NEW_TOKENS == 32


@pytest.mark.parametrize("prediction,expected", [
    ("Paragraph 7", 1), ("7 or 17", 0.5), ("Paragraph 17", 0), ("", 0),
    ("7, 7 and 8", 2 / 3), ("07", 0), ("答案 7", 1),
])
def test_official_score(prediction, expected):
    assert retrieval_score(prediction, "Paragraph 7") == expected


def test_mcnemar_is_paired_and_handles_ties():
    left = {str(i): i < 6 for i in range(9)}
    right = {str(i): False for i in reversed(range(9))}
    assert mcnemar(left, right) == (6, 0, 0.03125)
    assert mcnemar(right, left) == (0, 6, 0.03125)
    assert mcnemar(left, left) == (0, 0, 1)
    with pytest.raises(ValueError, match="identical"):
        mcnemar(left, {"z": True})


def test_runner_resumes_interrupted_inference(tmp_path):
    rows = [example(1), example(2)]
    dest = tmp_path / "run.jsonl"
    meta = {"method": "a_only", "selected_ids": ["1", "2"]}
    calls = []

    def predictor(row):
        calls.append(row["_id"])
        if calls == ["1", "2"]:
            raise RuntimeError("simulated failure")
        return {"pred": "Paragraph 1" if row["_id"] == "1" else "Paragraph 1 or 3"}

    with pytest.raises(RuntimeError, match="simulated"):
        evaluate(dest, rows, meta, predictor)
    evaluate(dest, rows, meta, predictor)
    evaluate(dest, rows, meta, predictor)
    assert calls == ["1", "2", "2"]
    results = [json.loads(line) for line in dest.read_text().splitlines()]
    assert [(r["id"], r["score"], r["correct"]) for r in results] == [
        ("1", 1, True), ("2", 0.5, False),
    ]
    with pytest.raises(ValueError, match="metadata"):
        evaluate(dest, rows, dict(meta, method="snapkv"), predictor)


def test_stats_reports_all_three_pairs(tmp_path, capsys):
    split = fixed_splits([example(i) for i in range(200)])
    manifest = tmp_path / "splits.json"
    manifest.write_text(json.dumps(split))
    files = []
    for method in ("full", "snapkv", "a_only", "b_only", "a_plus_b"):
        path = tmp_path / (method + ".jsonl")
        rows = []
        for i, eid in enumerate(split["tune"]):
            correct = i < 6 and method == "a_plus_b"
            rows.append(dict(id=eid, method=method, budget=512, correct=correct, score=float(correct)))
        dump_rows(path, reversed(rows) if method == "snapkv" else rows)
        files.append(str(path))
    report(["--splits", str(manifest), "--split", "tune", *files])
    text = capsys.readouterr().out
    assert "a_plus_b\t512\t6/20\t30.00%" in text
    assert "snapkv\ta_only\t0\t0\t1" in text
    assert "b_only\ta_plus_b\t0\t6\t0.03125" in text
    assert "a_only\ta_plus_b\t0\t6\t0.03125" in text
    dump_rows(path, rows[:-1])
    with pytest.raises(ValueError, match="cover every"):
        read_run(path, split["tune"])
    dump_rows(path, rows + [rows[-1]])
    with pytest.raises(ValueError, match="Duplicate"):
        read_run(path, split["tune"])


@pytest.mark.parametrize("native,previous", [
    (False, "05f3a36aa15eed5e2b144ad535ea7d1327146c9ae9fa63a2dfe35257638855e5"),
    (True, "6bcdff99844c10b70918346d670b89e4f6a942d1b8b0b93b157a388ea28c823a"),
])
def test_resume_reviewed_runner_revisions(native, previous, tmp_path):
    runner = str(Path("scripts/run_eval.py"))
    planner = str(Path("kvcomp/planner.py"))
    old = {"selected_ids": ["1"], "source_sha256": {runner: previous, planner: "original"}}
    if native:
        old["model_weight_scheme"] = "e4m3"
    current = dict(old, source_sha256={runner: "new", planner: "original"})
    out = tmp_path / "run.jsonl"
    evaluate(out, [example(1)], old, lambda row: {"pred": "Paragraph 1"})
    saved = out.read_bytes()
    evaluate(out, [example(1)], current, lambda row: pytest.fail("existing row re-evaluated"))
    assert out.read_bytes() == saved
    assert json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8")) == old
    assert not compatible_run_metadata(old, dict(current, selected_ids=["2"]))
    assert not compatible_run_metadata(old, dict(current, source_sha256={runner: "new", planner: "changed"}))
