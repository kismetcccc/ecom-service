"""Combine provenance-preserving continuation reports, with model-stratified scores."""
import argparse
import copy
import json
from pathlib import Path

from app.scripts.evaluate_ragas import METHODS, METRICS, summarize, terminal_rows


def combine(paths):
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    base = reports[0]["metadata"]
    rows = {}
    for path, report in zip(paths, reports):
        for key in ("dataset_sha256", "corpus_sha256", "embedding_model", "top_k",
                    "candidate_k", "rrf_k", "rerank_model", "thresholds", "prompt"):
            if report["metadata"].get(key) != base.get(key):
                raise ValueError(f"Incompatible reports: {key}")
        for original in terminal_rows(report["rows"]):
            row = copy.deepcopy(original)
            row["answer_model"] = report["metadata"]["model"]
            row["judge_model"] = report["metadata"]["judge_model"]
            row["source_report"] = str(path)
            key = (row["id"], row["method"])
            if key not in rows or (rows[key]["errors"] and not row["errors"]):
                rows[key] = row
    selected = list(rows.values())
    expected = base["selected_cases"] * len(METHODS)
    complete = len(selected) == expected and all(not r["errors"] for r in selected)
    groups = {}
    for pair in sorted({(r["answer_model"], r["judge_model"]) for r in selected}):
        group = [r for r in selected if (r["answer_model"], r["judge_model"]) == pair]
        # Use only questions with all four successful methods under the same model.
        ids = [{r["id"] for r in group if r["method"] == m and not r["errors"]} for m in METHODS]
        common = set.intersection(*ids)
        groups[" / ".join(pair)] = {
            "paired_cases": len(common), "case_ids": sorted(common),
            "summary": summarize([r for r in group if r["id"] in common])}
    return {"status": "complete" if complete else "partial", "expected_rows": expected,
            "sources": [str(p) for p in paths], "rows": selected, "model_groups": groups,
            "unpaired_case_ids": sorted({r["id"] for r in selected}
                                        - {i for g in groups.values() for i in g["case_ids"]}),
            "retrieval_summary": {m: {k: v for k, v in s.items() if k in METRICS[:3]}
                                  for m, s in summarize(selected).items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = combine(args.reports)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Ragas 接续评测对照报告", "",
             f"状态：{result['status']}；已保存 {len(result['rows'])}/{result['expected_rows']} 条方案记录。",
             "Qwen 已成功的结果保留；失败及未运行方案由 Kimi 补测。逐条记录保留模型与来源。",
             "**不同模型的评分不合并求平均。下表仅使用同一模型完成全部四组的共同题目。**",
             "开发集为合成政策题，54 条来自 18 个题族，不能作为独立盲测或生产准确率。",
             "两模型覆盖题目不同，不能据此比较 Qwen 与 Kimi 的优劣。", ""]
    if result["unpaired_case_ids"]:
        lines.extend(["未进入同模型四组评分对照的问题（混合模型或尚未完整评分）："
                      + "、".join(result["unpaired_case_ids"]) + "。原始逐条结果仍保留。", ""])
    lines.extend(["## 全集检索指标", "",
                  "仅按相关片段 ID 计算；语料、Embedding、检索参数保持一致，不涉及回答模型评分。",
                  "", "| 方案 | Recall@3 | MRR@3 | nDCG@3 |",
                  "|---|---:|---:|---:|"])
    for method, values in result["retrieval_summary"].items():
        cells = ["—" if values[k]["mean"] is None else
                 f"{values[k]['mean']:.4f} (n={values[k]['valid']})" for k in METRICS[:3]]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines.append("")
    for name, group in result["model_groups"].items():
        lines.extend([f"## {name}", "", f"四组配对问题数：{group['paired_cases']}。",
                      "", "| 方案 | Recall@3 | MRR@3 | nDCG@3 | 忠实度 | 上下文召回 | 回答相关性 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for method, values in group["summary"].items():
            cells = ["—" if values[k]["mean"] is None else f"{values[k]['mean']:.4f}" for k in METRICS]
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["来源报告：", ""] + [f"- [{p.name}]({p.name})" for p in args.reports])
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
