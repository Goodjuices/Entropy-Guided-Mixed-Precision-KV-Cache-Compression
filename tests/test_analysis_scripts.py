"""Tests for the report-analysis scripts (no torch needed)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from failure_modes import load_runs, summarize  # noqa: E402
from head_analysis import gold_char_span, rank_avg, spearman  # noqa: E402
from report_stats import holm, mcnemar, wilson  # noqa: E402


# ---------- report_stats ----------
def test_mcnemar_matches_known_values():
    assert mcnemar(13, 4) == pytest.approx(0.049041748046875)
    assert mcnemar(7, 26) == pytest.approx(0.0013187271542847157)
    assert mcnemar(0, 0) == 1.0


def test_holm():
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.5])   # 4*0.01, max(3*0.03, ...), 2*0.04 -> 0.09, 0.5


def test_wilson_contains_estimate():
    lo, hi = wilson(56, 180)
    assert lo < 56 / 180 < hi
    assert lo == pytest.approx(0.2483, abs=1e-3) and hi == pytest.approx(0.3820, abs=1e-3)


# ---------- failure_modes ----------
def _write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(p)


def test_failure_modes_counts(tmp_path):
    full = [{"id": "a", "pred": "Paragraph 3", "answer": ["Paragraph 3"], "correct": True},
            {"id": "b", "pred": "Paragraph 1", "answer": ["Paragraph 15"], "correct": False},
            {"id": "c", "pred": "Paragraph 7", "answer": ["Paragraph 25"], "correct": False}]
    comp = [{"id": "a", "method": "snapkv", "budget": 512, "pred": "Paragraph 1", "answer": ["Paragraph 3"], "correct": False},
            {"id": "b", "method": "snapkv", "budget": 512, "pred": "Paragraph 1", "answer": ["Paragraph 15"], "correct": False},
            {"id": "c", "method": "snapkv", "budget": 512, "pred": "Paragraph 25", "answer": ["Paragraph 25"], "correct": True}]
    f = load_runs([_write(tmp_path, "full.jsonl", full)], default_label="full")[("full", None)]
    runs = load_runs([_write(tmp_path, "c.jsonl", comp)])
    s, tot, cor = summarize(runs[("snapkv", 512)], f)
    assert (s["correct"], s["wrong"], s["wrong_p1"]) == (1, 2, 2)
    assert (s["agree"], s["agree_both_wrong"], s["agree_both_wrong_p1"]) == (1, 1, 1)
    assert (s["full_correct_kept"], s["full_wrong_recovered"]) == (0, 1)
    assert cor[(21, 30)] == 1 and tot[(1, 10)] == 1


def test_load_runs_rejects_duplicates(tmp_path):
    rows = [{"id": "a", "method": "m", "budget": 1, "pred": "Paragraph 1"}] * 2
    with pytest.raises(ValueError):
        load_runs([_write(tmp_path, "d.jsonl", rows)])


# ---------- head_analysis ----------
def test_gold_char_span():
    text = ("Here are 30 paragraphs.\n\nParagraph 1: alpha.\n\nParagraph 10: beta.\n\n"
            "Paragraph 11: gamma.\n\nThe following is an abstract.\n\nx\n\n"
            'Answer like "Paragraph 1", "Paragraph 2".')
    s, e = gold_char_span(text, 10)
    assert text[s:e].strip() == "Paragraph 10: beta."
    s, e = gold_char_span(text, 1)
    assert text[s:e].strip() == "Paragraph 1: alpha."        # not confused with "Paragraph 10: "
    s, e = gold_char_span(text, 11)
    assert text[s:e].strip() == "Paragraph 11: gamma."       # last paragraph ends at the abstract
    with pytest.raises(ValueError):
        gold_char_span(text, 5)


def test_spearman():
    assert rank_avg([10, 20, 20, 5]).tolist() == [2.0, 3.5, 3.5, 1.0]
    assert spearman([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)



def test_abstract_char_span():
    from head_analysis import abstract_char_span
    instr = "Please enter the number of the paragraph."
    text = ("Paragraph 1: a.\n\nThe following is an abstract.\n\nThe abstract text.\n\n"
            + instr + "\n\nThe answer is: ")
    s, e = abstract_char_span(text, instr)
    assert text[s:e].strip() == "The abstract text."


def test_summarize_runs_on_synthetic_rows(capsys):
    from head_analysis import summarize
    rng = __import__("numpy").random.default_rng(0)
    rows = []
    for ex in range(3):
        for layer in range(6):
            for head in range(2):
                r = dict(example=f"e{ex}", layer=layer, head=head, entropy=float(rng.uniform(3, 8)))
                for reg in ("gold", "abstract"):
                    r[f"{reg}_lift"] = float(rng.uniform(0, 3))
                for c in ("snapkv", "a_only_0.5"):
                    r[f"budget_{c}"] = float(rng.uniform(100, 900))
                    r[f"cand_kept_{c}"] = 0.04
                    r[f"gold_kept_{c}"] = float(rng.uniform(0, 0.1))
                    r[f"abstract_kept_{c}"] = float(rng.uniform(0, 1))
                rows.append(r)
    summarize(rows, ["snapkv", "a_only_0.5"])
    out = capsys.readouterr().out
    assert "Hypothesis check" in out and "low-entropy" in out
    