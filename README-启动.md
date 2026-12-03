# 本地启动说明

更新日期：2026-10-11。适用于 Windows PowerShell。

## 推荐：本机 Docker 一键启动

1. 打开 **Docker Desktop**，等待引擎运行。
2. 保留根目录的 `.env` 和 `.env.middleware`。如果还没有中间件密码文件，可复制 `deploy/middleware.env.example` 并填写两个独立密码。首次迁移前停止旧的聊天后端、MCP 和其他 SQLite 写入进程。
3. 双击根目录 **`start-local.cmd`**。首次会下载 Python 镜像并安装依赖，耗时较长；后续使用构建缓存。
4. 启动检查成功后自动打开 **http://127.0.0.1:18000/**。新安装请先注册，迁移后可使用原账号登录。
5. 结束使用时双击 **`stop-local.cmd`**，停止 Web/API、MCP 和任务进程。PostgreSQL、RabbitMQ 和 Qdrant 继续运行。

FastAPI 应用直接提供 Web 页面和 HTTP API。MCP、Qdrant、PostgreSQL、RabbitMQ、outbox 发布器和记忆 worker 分别运行在自己的容器中。首次启动由迁移容器建表。对于全新的数据目录，迁移容器写入内置商品，并按 `SEED_DEMO_ORDERS` 设置初始化演示订单。若目录中已有 SQLite 数据，迁移容器先检查来源是否齐全，再备份并导入。需要保留旧数据时，应在首次启动前完整放入旧的 `app/sessions`。

- 数据：业务表和已注册账号的 Web 会话由 PostgreSQL 持久化。原 SQLite 库和会话文件保留，迁移快照位于 `app/sessions/.migration-backups/`。现有密钥、RAG 索引和 Wiki 继续通过 `app/sessions` 挂载，Qdrant 复用原有命名卷。
- 配置：容器读取 `.env`，覆盖 MCP 地址与 Qdrant 地址以适配容器网络，并开启多 Agent/MCP。迁移时使用原有认证、订单、记忆和授权库路径。旧商品库默认取认证库同目录的 `ecom.db`，其他位置可用 `LEGACY_PRODUCT_DATABASE_PATH` 指定。自定义文件需挂载到容器可访问的位置。
- 更新：修改代码或 `.env` 后重新双击启动脚本，会重新构建并更新容器。不要删除数据卷来解决启动问题。
- 重启电脑后：Docker Desktop 启动时，未手动停止的容器可按重启策略恢复；也可再次双击脚本。

查看状态及日志（项目根目录执行）：

```powershell
$stack = @('--env-file', '.env', '--env-file', '.env.middleware', '-f', 'compose.middleware.yml', '-f', 'compose.qdrant.yml', '-f', 'compose.local.yml')
docker compose @stack ps -a
docker compose @stack logs --tail 100 migrate rabbitmq-init app mcp publisher worker
docker compose @stack stop
```

应用的健康检查验证后端就绪和 MCP 工具目录。模型、订单和 RAG 以实际查询结果为准。

### 聊天延迟和自动回归

网页发送 `POST /v1/chat` 时声明 `Accept: application/x-ndjson`。服务完成鉴权、输入校验和并发准入后先发送 `accepted`，随后按实际执行情况发送业务处理、质检、记忆、摘要或保存阶段。会话保存成功才发送含正式正文的 `final`。流内故障由 `error` 终止。普通 JSON 客户端沿用原响应格式。浏览器断开后，已开始的会话操作仍持有锁直至结束。

多 Agent 对明确的订单状态、金额和编号查询调用当前账户的 `query_order`，使用经过校验的字段直接构造答复。追问沿用上一轮工具调用绑定的唯一订单号，再检查当前记录。多笔候选会请用户补充编号，涉及政策、物流判断、个人偏好或操作指令的请求走原业务流程。

纯订单读取跳过短期记忆模型提取，照常保存本轮工具证据和会话。有长期记忆授权时，原有 PostgreSQL 检查点和 RabbitMQ worker 流程继续工作。纯读取会话的自动摘要阈值由 `HISTORY_THRESHOLD` 增加 `min(HISTORY_THRESHOLD, 32)` 条消息，按默认值从 10 条增至 20 条。超过阈值后仍可能调用摘要模型，压缩时保留本轮用户问题与工具结果，供下一轮核验。

| 配置 | 默认值 | 作用 |
|---|---:|---|
| `RESPONSE_METADATA_TIMEOUT_SECONDS` | 6 秒 | 单 Agent 只向模型请求意图、置信度、转人工标记及追问。SDK 超时后保留原正文并使用保守分类 |
| `STM_EXTRACTION_BUDGET_SECONDS` | 6 秒 | 前台短期记忆提取及格式重试共享预算，每次调用取剩余预算与全局超时的较小值。迟到结果丢弃，会话继续保存 |
| `RAG_RERANK_PRELOAD` | 本机 Docker 的 MCP 默认为 true | 启动时从已有本地缓存预热重排模型，将加载时间移到服务就绪前。缓存缺失时依现有配置降级或报告不可用 |

Web/API 在启动就绪前导入所配置的 Agent 和 MCP 客户端。首个用户请求仍会创建自己的会话并校验工具权限。

从请求发出到客户端读到 `accepted` 为首次反馈时间，到读到 `final` 为完整答复时间。可以按同一个 `request_id` 查应用日志。`chat_admission` 记录用户锁等待和会话准备时间，`chat_turn` 记录同步回合内各阶段耗时和实际发出的模型 HTTP 请求数。流式响应头的处理时间只覆盖发出响应头之前的工作。

按上文启动过本机 Docker 环境后，在项目根目录运行以下命令。脚本复用本地镜像并创建隔离项目，测量 30 个新会话，每个会话依次查状态与金额、追问编号、重查金额。脚本按各场景的订单证据、正文和延迟门槛返回退出码。默认首次反馈 P95 门槛为 250 毫秒，最终答复 P95 门槛为 2,000 毫秒，可用 `--accepted-p95-ms` 和 `--final-p95-ms` 调整。

```powershell
.\.venv\Scripts\python.exe -m app.scripts.benchmark_order_read --isolated-docker --rounds 30
```

### PostgreSQL 与 RabbitMQ 本地开发环境

这套 Compose 可独立运行，用于 PostgreSQL 迁移演练和 RabbitMQ 记忆任务开发。首次启动前，将 `deploy/middleware.env.example` 复制为项目根目录的 `.env.middleware` 并填入两个不同的密码。已有 `.env.middleware` 时直接使用。密码文件已由 Git 忽略。

```powershell
$middleware = @('--env-file', '.env.middleware', '-f', 'compose.middleware.yml')
docker compose @middleware up -d --wait postgres rabbitmq
if ($LASTEXITCODE -ne 0) { throw "PostgreSQL 或 RabbitMQ 启动失败" }
docker compose @middleware run --rm --no-deps rabbitmq-init
if ($LASTEXITCODE -ne 0) { throw "RabbitMQ 拓扑初始化失败" }
docker compose @middleware ps
# 停止容器并保留数据
docker compose @middleware stop
```

| 服务 | 本机默认地址 | 用户及实例 |
|---|---|---|
| PostgreSQL | `127.0.0.1:15432` | 用户 `ecom`，数据库 `ecom` |
| RabbitMQ AMQP | `127.0.0.1:5672` | 用户 `ecom`，虚拟主机 `ecom` |
| RabbitMQ 管理页面 | `http://127.0.0.1:15672/` | 使用 RabbitMQ 的账号和密码 |

宿主机上的迁移工具和 worker 可以分别使用 `postgresql+psycopg://ecom:<password>@127.0.0.1:15432/ecom` 和 `amqp://ecom:<password>@127.0.0.1:5672/ecom`。连接串中的密码需做 URL 编码。加入同一 Compose 网络的容器使用服务名 `postgres:5432` 和 `rabbitmq:5672`。

RabbitMQ 就绪后，`rabbitmq-init` 导入并核对交换机、三个队列、绑定和死信策略。完整启动时，发布器和 worker 会等待迁移和拓扑初始化都成功退出。发布器从 PostgreSQL outbox 投递至 `memory.checkpoints`，收到发布确认后记录投递状态。worker 在数据库事务内保存记忆和完成状态，再确认消费。可重试失败通过 `retry` 延迟约 30 秒，耗尽四次处理尝试后进入死信队列。

对宿主机发布的端口都绑定回环地址。密码变量在初始化空数据卷时生效，已有实例要使用服务自身的密码修改命令。Alembic 会在每次完整启动时检查版本，已完成的 SQLite 导入按数据库内的记录跳过。应用容器使用 PostgreSQL，下面的手动启动默认使用 SQLite。完成迁移后，日常操作请使用 Docker 入口，避免在两套存储中分别写入。

本机 Compose 启动一个 Web/API 实例和独立后台服务。模型限流在 PostgreSQL 中协调。Web/API 多副本仍需验证跨副本会话写入，生产环境的数据库及消息队列高可用需要独立部署。

2026-10-11 本机验收：镜像构建成功，应用健康检查通过，网页返回 HTTP 200；容器内真实 MCP 订单、物流查询成功，RAG 返回 3 条结果，模型最小请求返回有效文本。此检查不是所有业务流程的全面回归。首次下载官方 Python 镜像曾网络超时，重试成功；遇到相同问题可先执行 `docker pull python:3.12-slim` 再重新双击启动脚本。

以下是手动启动应用的方式。

**启动顺序：Qdrant（配置需要时）→ MCP 工具服务 → 聊天后端 → 浏览器。**
MCP 与聊天后端是两个独立服务，两个终端都要保持运行。前端由聊天后端提供，无需另开前端服务。

## 1. 首次准备（已有环境可跳过）

```powershell
cd D:\project_sum\agent_project\ecom-service-agent-main

# 仅在虚拟环境不存在时创建，需要已安装 Python 3.12
if (-not (Test-Path .venv\Scripts\python.exe)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 仅复制缺失的配置，保留已有密钥和数据配置
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在 `.env` 中确认模型密钥、接口地址和模型名称已配置；使用 MCP 多 Agent 时确认以下配置：

```dotenv
MCP_ENABLED=true
MCP_SERVER_URL=http://127.0.0.1:9123/mcp
MULTI_AGENT_ENABLED=true
MULTI_AGENT_REVIEW_MODE=enforce
MULTI_AGENT_REVIEW_FAST_MODE=true
```

`MULTI_AGENT_REVIEW_FAST_MODE` 对已适配的百炼 DeepSeek 模型关闭质检深度思考，仍执行审核。其他配置保留现有值。所有命令使用项目 `.venv`，避免误用 Anaconda 的 `base` 环境。

## 2. 启动向量服务（仅 RAG_BACKEND=qdrant 时）

先打开 Docker Desktop，等待引擎启动，再执行：

```powershell
cd D:\project_sum\agent_project\ecom-service-agent-main
docker compose -f compose.qdrant.yml up -d
docker compose -f compose.qdrant.yml ps
```

Qdrant 在后台运行，默认端口 `6333`。使用其他后端时跳过本步。日常启动不需要重建索引或初始化数据库；首次部署知识库请参考主 README 的“数据与知识库”。

## 3. 终端 A：启动 MCP

```powershell
cd D:\project_sum\agent_project\ecom-service-agent-main
.\.venv\Scripts\python.exe mcp_server/server.py
```

看到服务监听 `127.0.0.1:9123` 后，保持这个终端运行。MCP 提供订单、物流、知识检索等工具。

## 4. 终端 B：启动聊天后端

新开一个 PowerShell 终端：

```powershell
cd D:\project_sum\agent_project\ecom-service-agent-main
.\.venv\Scripts\python.exe -m uvicorn app.server.api:app --host 127.0.0.1 --port 8000
```

看到 `Application startup complete` 后，保持这个终端运行。后端负责网页、登录、Agent 调度和模型调用。`python main.py` 是命令行聊天入口，不代替网页后端。

## 5. 浏览器使用

1. 打开 <http://127.0.0.1:8000/>。
2. 注册或登录，再连接会话。演示订单 `ORD-20240115-001` 属于 `user-a`；已有该账号请直接登录，其他账号不能查询它。
3. 先发送“查看我的所有订单”，确认工具查询成功。
4. 再发送“订单 ORD-20240115-001 的物流一直不动”，验证履约诊断。

订单状态以数据库当前记录为准；之前提交过退款的演示订单可能已处于退款处理中。

## 6. 快速检查与常见问题

可在第三个终端执行：

```powershell
# 只检查 MCP 端口是否能连接，不代表业务工具调用成功
Test-NetConnection 127.0.0.1 -Port 9123

# 只检查聊天后端就绪，不代表模型、MCP、RAG 都正常
Invoke-RestMethod http://127.0.0.1:8000/health/ready
```

| 现象 | 检查方法 |
|---|---|
| 网页打不开 | 检查终端 B 是否启动，访问地址是否为 8000 端口 |
| `query_order` 返回 `UNAVAILABLE` | 检查终端 A 的报错；若 MCP 刚重启，再重启终端 B 以重新建立连接 |
| 工具显示 `UNAUTHORIZED` / `NOT_FOUND` | 确认登录账号及订单归属，不要通过切换到其他身份绕过校验 |
| 政策检索失败 | 查看 `search_knowledge` 的错误码；使用 Qdrant 时检查 Docker 和索引是否可用 |
| 模型或质检超时 | 查看终端 B 中对应 `request_id` 的日志；服务启动不代表模型接口一定可用 |
| 端口已被占用 | 检查是否已经启动了相同服务，不要重复启动第二份 |

## 7. 修改代码后的重启顺序

1. 在终端 B 按 `Ctrl+C` 停止聊天后端。
2. 修改了 MCP、工具、共享配置或 `.env` 时，在终端 A 按 `Ctrl+C`，重新执行第 3 步。
3. 等 MCP 启动完成后，重新执行第 4 步。
4. 刷新浏览器；前端内容没更新时按 `Ctrl+F5`。

上述命令未启用自动重载，保存 Python 文件不会自动更新运行中的服务。日常关停先停聊天后端，再停 MCP；Qdrant 按需要用 `docker compose -f compose.qdrant.yml stop` 停止，保留数据卷。
