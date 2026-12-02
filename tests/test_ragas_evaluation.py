import asyncio
import json
from types import SimpleNamespace

from app.scripts.evaluate_ragas import METRICS, load_cases, summarize, save_report, terminal_rows, repair_scores


def test_combination_keeps_models_separate_and_uses_paired_cases(tmp_path):
    from app.scripts.combine_ragas_reports import combine
    from app.scripts.evaluate_ragas import METHODS
    paths = []
    for model, ids in [("qwen", ["a", "b"]), ("kimi", ["b"])]:
        rows = [{"id": case, "method": m, "scores": dict.fromkeys(METRICS, 1.0),
                 "errors": {"generation": "Quota"} if model == "qwen" and case == "b" else {}}
                for case in ids for m in METHODS]
        report = {"metadata": {"model": model, "judge_model": model, "selected_cases": 2},
                  "rows": rows}
        path = tmp_path / f"{model}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(path)
    result = combine(paths)
    assert result["status"] == "complete"
    assert len(result["rows"]) == 8
    assert result["model_groups"]["qwen / qwen"]["case_ids"] == ["a"]
    assert result["model_groups"]["kimi / kimi"]["case_ids"] == ["b"]
    assert all(r["answer_model"] == "kimi" for r in result["rows"] if r["id"] == "b")


def test_missing_scores_are_not_zero_or_silently_counted():
    rows = [
        {"method": "dense", "scores": {"mrr_at_k": 1, "faithfulness": 0.8}, "errors": {}},
        {"method": "dense", "scores": {"mrr_at_k": 0}, "errors": {"generation": "Timeout"}},
    ]
    summary = summarize(rows)["dense"]
    assert summary["mrr_at_k"]["mean"] == 0.5
    assert summary["faithfulness"] == {"mean": 0.8, "valid": 1, "missing": 1}
    assert summary["failed_rows"] == 1


def test_dataset_filters_non_policy_cases_and_keeps_references(tmp_path):
    path = tmp_path / "cases.jsonl"
    rows = [
        {"id": "a", "answerability": "answerable", "reference_answer": "ref", "relevant_chunk_ids": ["x"]},
        {"id": "b", "answerability": "needs_tool"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cases, excluded = load_cases(path)
    assert cases == rows[:1]
    assert excluded == [{"id": "b", "reason": "needs_tool"}]


def test_partial_report_remains_readable(tmp_path):
    report = {"status": "blocked", "metadata": {"dataset": "dev", "selected_cases": 2},
              "excluded": [], "rows": []}
    path = tmp_path / "report.json"
    save_report(report, path)
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "blocked"
    assert "blocked" in path.with_suffix(".md").read_text(encoding="utf-8")


def test_resume_does_not_skip_interrupted_scoring_or_drop_failures():
    complete = {"scores": {key: 1.0 for key in METRICS}, "errors": {}}
    partial = {"scores": {"mrr_at_k": 1.0, "faithfulness": 0.7}, "errors": {}}
    failed = {"scores": {"mrr_at_k": 0}, "errors": {"generation": "TimeoutError"}}
    assert terminal_rows([complete, partial, failed]) == [complete, failed]


def test_repair_only_failed_metric_and_preserves_error_history(tmp_path):
    class Judge:
        name = "faithfulness"

        async def single_turn_ascore(self, sample, timeout):
            assert sample.response == "original answer"
            return 0.8

    row = {"id": "a", "method": "dense", "user_input": "q", "reference": "r",
           "response": "original answer", "retrieved_contexts": ["actual context"],
           "scores": {"mrr_at_k": 1.0}, "errors": {"faithfulness": "LLMDidNotFinishException"}}
    report = {"status": "complete_with_errors", "metadata": {"dataset": "dev", "selected_cases": 1},
              "excluded": [], "rows": [row]}
    asyncio.run(repair_scores(report, [Judge()], SimpleNamespace, tmp_path / "report.json"))
    assert row["scores"] == {"mrr_at_k": 1.0, "faithfulness": 0.8}
    assert not row["errors"]
    assert row["repair_attempts"][0]["previous_error"] == "LLMDidNotFinishException"
