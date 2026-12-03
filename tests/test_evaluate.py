"""Tests for WER / CER evaluation."""
from msasr.evaluate import EvaluationReport, normalise_text


def test_normalise_lowercases_and_collapses_whitespace():
    assert normalise_text("  Hello   WORLD  ") == "hello world"


def test_evaluate_perfect_match_is_zero():
    r = EvaluationReport()
    r.add("u1", "the quick brown fox", "the quick brown fox", "the quick brown fox")
    row = r.rows[0]
    assert row["wer_raw"] == 0.0
    assert row["wer_refined"] == 0.0
    assert row["cer_raw"] == 0.0
    assert row["cer_refined"] == 0.0
    assert row["wer_raw_vs_refined"] == 0.0
    assert row["cer_raw_vs_refined"] == 0.0


def test_raw_vs_refined_metrics_work_without_reference():
    r = EvaluationReport()
    r.add("u1", "", "hello world", "hello there world")
    row = r.rows[0]
    # raw is the "truth" in this view, refined the "hypothesis".
    # raw has 2 words; refined inserts "there" → WER = 1/2.
    assert row["wer_raw_vs_refined"] == 1 / 2
    assert row["cer_raw_vs_refined"] > 0
    assert row["wer_rr_insertions"] == 1


def test_evaluate_registers_errors():
    r = EvaluationReport()
    r.add("u1", "the quick brown fox jumps",
          "the quick brown box jumps",     # 1 substitution
          "the quick brown fox jumps")
    row = r.rows[0]
    assert row["wer_raw"] > row["wer_refined"]
    assert row["wer_raw_substitutions"] == 1


def test_summary_aggregates():
    r = EvaluationReport()
    r.add("a", "one two three", "one two three", "one two three")
    r.add("b", "four five six", "four five six", "four five six")
    s = r.summary()
    assert s["count"] == 2
    assert s["mean_wer_raw"] == 0.0
    assert "wer_relative_reduction" in s


def test_csv_roundtrip(tmp_path):
    r = EvaluationReport()
    r.add("x", "hello there", "hello there", "hello there")
    out = tmp_path / "r.csv"
    r.to_csv(out)
    text = out.read_text(encoding="utf-8")
    assert "wer_raw" in text
    assert "wer_refined" in text