# Ragas 开发集对照评测

入口：`python -m app.scripts.evaluate_ragas`。这是只读的检索与回答组件评测，
不调用业务写工具，不修改知识路由、Wiki 指针或用户记忆，不代表完整 Agent 成功率。

## 安装

在已安装项目 requirements.txt 的环境中运行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\python.exe -m pip check
```

Ragas 固定为 0.4.3；LangChain community 固定为 0.4.1，以避免 0.4.2 删除
VertexAI 模块后 Ragas 导入失败。使用该版本仍支持的 legacy metric API，
升级至 Ragas 1.x 前需迁移。可选评测依赖不放入在线服务的 requirements.txt。

## 数据与口径

默认使用 `app/evaluation/data/knowledge_v1/qa_dev.jsonl`：
78 条开发题中，54 条 answerable 政策题参与本次评测，15 条 unanswerable、
6 条 clarify、3 条 needs_tool 在报告中明确列为排除项。
三种改写共享语义场景，不应当成独立统计样本或据此宣称显著性。
这些标签是基于演示资料编写的合成数据，未经过独立人工复核。

旧 `retrieval_cases.json` 的 24 题没有 reference_answer，因此不直接用于
需要参考答案的 Ragas Context Recall。新报告不能与旧 24 题报告作跨数据集提升比较。

每题复用一次向量编码和同一已发布语料快照，比较 Dense、BM25、RRF、
Cross-encoder 四种方案。每组取 Top-3，使用相同模型、提示词和 temperature=0
生成回答。参考答案仅交给裁判，绝不交给回答模型。

* 原指标：Recall@3、MRR@3、nDCG@3，复用项目 retrieval_scores。
* 新指标：Faithfulness、LLMContextRecall、ResponseRelevancy（JSON 名为 answer_relevancy）。
* Ragas 上下文召回与片段 ID Recall 是不同指标，不能互换。
* 检索失败记 0；生成/裁判失败记缺失，报告同时显示有效数与失败行。
* 保存实际上下文、实际回答、数据/语料哈希、模型名、评分版本与配置。
* 保存生成时间与整题共享检索时间；共享时间含各检索阶段，不能当单方案延迟。
* chat usage 是 LangChain 回调可采集的返回用量，不含 Embedding 用量，不推算金额。
* 同一模型生成与裁判存在偏差，需要人工抽查；不报告笼统“综合准确率”。

## 真实运行

`--live` 明确允许向当前配置的模型服务发送问题、参考答案、召回片段和回答，
会产生 Embedding、回答生成及模型裁判费用。只使用演示政策开发数据。
运行前确认 Qdrant 与对应索引可用、Embedding 配置匹配、本地 reranker 已缓存。

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:RAG_RERANK_LOCAL_FILES_ONLY = 'true'
# 首先冒烟，输出文件不可已存在
.\.venv\Scripts\python.exe -m app.scripts.evaluate_ragas --live --limit 1 --output reports/ragas-smoke-new.json
# 全部 54 条可回答开发题 × 4 组
.\.venv\Scripts\python.exe -m app.scripts.evaluate_ragas --live --output reports/ragas-dev-new.json
```

默认聊天调用启动间隔至少 3.1 秒并串行评分；前次请求耗时已达到间隔时不额外等待，
`--interval` 可调整。
`--model` 与 `--judge-model` 可指定模型，端点与凭据沿用项目配置。
Qwen3.8 的思考参数沿用项目策略，单次生成上限 2048 tokens。

每完成一组立即原子保存 JSON，并生成同名 Markdown 对照表。
中断留下的是部分报告，不能当完整结果。使用同一路径加 `--resume` 可以续跑：
校验数据哈希、模型、提示词与检索参数，只跳过有完整评分或明确错误的已完成记录，
中断时未完成的记录会重新执行。错误记录不会自动重试或被静默替换。
恢复时还会检查已发布语料哈希；语料变化则停止，避免混合版本。
主评测结束后，如裁判因输出长度不足失败，可用同一路径执行
`--live --repair-scores --judge-max-tokens 4096`，只补测失败指标，
不重新生成答案、不替换检索结果；JSON 保留原始错误及补测历史。
补测须沿用相同裁判模型与 Ragas 版本，报告注明补测后的有效数。
若整题四组均发生检索或生成故障，停止后续调用并记录阻塞原因。

更换模型后接续旧报告，使用新输出路径与
`--skip-successful-from reports/旧报告.json`。仅跳过六项指标完整且无错误的记录，
其余方案重新生成并评分；旧报告保留，补测报告注明来源与模型。
不能将不同回答模型或裁判模型的成绩视为统一模型的消融实验。
Kimi K3 使用关闭思考、固定温度 0，并将 Ragas 多采样拆成独立请求，
避免该端点不支持默认温度及多返回参数。建议裁判上限 4096 tokens。

生成保留模型来源的接续汇总：

```powershell
.\.venv\Scripts\python.exe -m app.scripts.combine_ragas_reports reports/ragas-dev-20261020.json reports/ragas-kimi-continuation-20261020.json --output reports/ragas-comparison-20261020.json
```

汇总优先保留原成功记录，用补测成功记录替换原失败项。
每个模型的对照表只包含该模型完成四种检索方案的共同题目；
因两种模型覆盖题目不同，不可跨表比较模型优劣。

## 离线测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_ragas_evaluation.py tests/test_hybrid_rag.py -k "not real_cross_encoder"
```

指标解释参考：https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
