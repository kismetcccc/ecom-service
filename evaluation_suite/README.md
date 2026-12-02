# 项目自动化评测

从仓库根目录执行。首次运行前安装项目及测试依赖，并确保 Python 虚拟环境和 Node.js 可用。真实评测还需要 Docker Desktop、Docker Compose 2.30 或更新版本、本机已有的服务镜像，以及能调用聊天和向量接口的项目配置。

```powershell
# 两类评测一次运行
.\.venv\Scripts\python.exe -m evaluation_suite.run --mode all

# 按模块复测真实 API
.\.venv\Scripts\python.exe -m evaluation_suite.run --mode live --only memory --only rag

# 只跑工程回归
.\.venv\Scripts\python.exe -m evaluation_suite.run --mode offline
```

真实评测默认从项目的 `.env` 读取模型配置。可用 `--provider-env` 指定其他文件。脚本把模型、向量接口及相关预算设置传给临时容器，使用项目内置商品与政策样本，以及评测生成的新账号、模拟订单和记忆事实。每次都创建独立的 PostgreSQL、RabbitMQ 和 Qdrant 数据卷，运行结束后回收。按项目配置的请求额度串行运行，真实 API 请求可能产生费用。

## 用例目录

| 路径 | 内容 |
|---|---|
| `cases/chat.json` | 商品查询、退货运费、配送政策、投诉与人工转接。用例定义期望的正文、意图、质检或引用来源 |
| `cases/memory.json` | 可重复使用的合成长期称呼与购物偏好。用例用不同的会话名验证跨会话召回 |
| `cases/regression.json` | 工程回归入口和旧版手动脚本的排除清单 |
| `scenarios.py` | 认证、购买幂等、订单归属、退款预览与确认、记忆授权及清除等有状态用例 |
| `test_runner.py` | 评测工具自身的测试，包括配置白名单、流式终态、相关性和失败退出 |

## 覆盖和时间指标

- 工程回归运行现有 pytest 与 Node 测试，覆盖 API、会话并发、单与多 Agent、工具权限、上下文摘要、RAG/Wiki、记忆生命周期及网页行为。运行副本使用独立 SQLite 与占位模型配置。
- 真实评测通过 HTTP 验证鉴权、购物、订单与退款，并检查聊天流的受理与最终事件。真实知识评测调用配置的向量接口构建 Qdrant 样本索引，再分别核对 MCP 检索前三条与最终正文引用。此处使用混合检索融合排序，CrossEncoder 重排的回归由离线测试覆盖。
- 首次反馈从客户端发出请求计到收到 `accepted`。完整答复计到收到 `final`。服务端耗时与模型 HTTP 调用次数按请求编号关联。
- 短期记忆记录真实提取时间、实际 token 用量、尝试次数和新增事实数。长期记忆记录 outbox 发布、worker 提取与写入、数据库落库和告知用户后的可见时间。轮询间隔为 0.5 秒。跨会话召回分别检查事实在新会话是否可见、模型是否把事实答出来。

默认在 `reports/` 生成带时间戳的 JSON，`--output` 可指定路径。报告包含每个断言、模块通过率、P50/P95 和实际样本数。以最邻近秩计算分位数，零样本指标为空。任一运行阶段或业务断言失败时退出码为 1，其他阶段仍会执行。需要更大的订单延迟样本时，可运行项目的隔离订单基准。

```powershell
.\.venv\Scripts\python.exe -m app.scripts.benchmark_order_read --isolated-docker --rounds 30
```
