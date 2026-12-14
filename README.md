# 企业知识库助手

面向互联网公司内部知识库的 Agentic RAG 服务。员工可以查询工程规范、制度流程、运维手册和业务口径，回答会附上检索来源。

## 核心能力

- Agent 每次使用 `knowledge_search(query, strategy, modality)` 检索一个子问题，按证据覆盖情况迭代检索，并引用当前轮证据。
- Milvus 向量召回与 Elasticsearch 关键词召回经 RRF 融合和重排后返回。
- 支持文档级 ACL、组织维度过滤，以及 PDF、Office、Markdown 和图片入库。
- PostgreSQL 持久化会话和审计。Langfuse、Ragas 与版本化评测集记录检索和回答表现。

## 架构

```text
React Frontend
      |
FastAPI + LangGraph Agent
      |-- knowledge_search --> ACL + Milvus + Elasticsearch + Reranker
      |-- Memory          --> PostgreSQL Checkpointer / Store
      |-- Observability   --> Langfuse
      `-- Evaluation      --> Eval PostgreSQL + RQ Worker
```

## 技术栈

| 层级 | 技术 |
| --- | --- |
| 前端 | React 18、Vite、Lucide、React Markdown |
| API 与 Agent | FastAPI、Pydantic、LangGraph、LangChain |
| 模型 | DeepSeek、Qwen3-VL、DashScope Embedding / Rerank |
| 检索 | Milvus、Elasticsearch、RRF、父子上下文扩展 |
| 数据与任务 | PostgreSQL、Redis、RQ、SQLAlchemy |
| 文档处理 | MinerU、Chonkie、PyMuPDF、Pypdf、python-calamine |
| 可观测与评测 | Langfuse、Ragas、规则评分、独立模型裁判 |
| 测试 | Pytest、Playwright |

## 快速开始

### 1. 准备环境

- Python 3.10+
- Conda 环境 `langchain-agent`
- Node.js 20+
- Docker Desktop

```powershell
conda activate langchain-agent
pip install -e .

cd frontend
npm install
cd ..

if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在 `.env` 中至少配置模型、Embedding 和 Rerank 所需的 API Key。完整配置项及默认值见 [.env.example](.env.example)。

### 2. 启动基础设施

```powershell
docker compose up -d postgres postgres-eval redis milvus elasticsearch
```

首次运行时初始化主库和评测库。

```powershell
Get-Content .\sql\postgresql\declaration_qa_postgresql_all.sql -Raw |
  docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U agentbase -d agentbase

Get-Content .\sql\postgresql\declaration_qa_postgresql_all.sql -Raw |
  docker compose exec -T postgres-eval psql -v ON_ERROR_STOP=1 -U agentbase -d agentbase_eval
```

### 3. 启动应用

```powershell
.\restart-app.bat
```

启动后可访问这些本地服务。

| 服务 | 地址 |
| --- | --- |
| 前端 | <http://127.0.0.1:5173> |
| API / Swagger | <http://127.0.0.1:8010/docs> |
| 健康检查 | <http://127.0.0.1:8010/api/declaration-qa/health> |
| Langfuse（如已独立部署） | <http://127.0.0.1:3000> |

也可以单独启动组件。

```powershell
.\restart-app.bat api
.\restart-app.bat frontend
.\restart-app.bat worker
.\restart-app.bat eval-worker
.\restart-app.bat mineru
```

## 关键配置

开发环境可以使用内存检索和内联队列；生产环境应使用以下配置：

```env
GOV_SERVICE_AGENT_ENV=production
GOV_SERVICE_AGENT_ALLOW_IN_MEMORY_FALLBACKS=false

GOV_SERVICE_AGENT_VECTOR_BACKEND=milvus
GOV_SERVICE_AGENT_KEYWORD_BACKEND=elasticsearch
GOV_SERVICE_AGENT_INDEX_QUEUE_BACKEND=rq

GOV_SERVICE_AGENT_EVALUATION_ENABLED=true
GOV_SERVICE_AGENT_EVAL_DATABASE_URL=postgresql+psycopg://eval_user:password@eval-db/enterprise_kb_agent_eval
GOV_SERVICE_AGENT_EVAL_QUEUE_BACKEND=rq
GOV_SERVICE_AGENT_EVAL_PII_SALT=replace-with-a-long-random-secret
GOV_SERVICE_AGENT_EVAL_JUDGE_ENABLED=true
# 留空时复用 Agent 模型；本地当前可显式配置为 gpt-5.6-sol
GOV_SERVICE_AGENT_EVAL_JUDGE_MODEL=gpt-5.6-sol
GOV_SERVICE_AGENT_EVAL_JUDGE_API_KEY=

GOV_SERVICE_AGENT_ONLINE_EVAL_ENABLED=true
GOV_SERVICE_AGENT_ONLINE_EVAL_INTERVAL_MINUTES=15
GOV_SERVICE_AGENT_ONLINE_EVAL_SAMPLE_RATE=0.05
GOV_SERVICE_AGENT_ONLINE_EVAL_SAMPLE_LIMIT=50
GOV_SERVICE_AGENT_ONLINE_EVAL_LOOKBACK_HOURS=24
GOV_SERVICE_AGENT_ONLINE_EVAL_FAITHFULNESS_THRESHOLD=0.90

GOV_SERVICE_AGENT_LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=http://localhost:3000
```

生产模式会在启动时检查数据库、Redis、检索后端、模型、鉴权、评测库和队列配置，缺失时直接拒绝启动。

## 知识库

`knowledge_search` 每次只接收一个 `query`；`strategy` 默认 `hybrid`，`modality` 默认 `auto`。
复合问题由 Agent 发起多个独立 Tool Call，相互独立的调用可在同一次模型响应中提出；有依赖的查询在获得前次结果后继续。
每轮最多执行 6 次检索，超限调用返回独立错误结果。并发数由 `GOV_SERVICE_AGENT_MAX_RETRIEVAL_WORKERS` 控制（默认 4）。
每个调用保留自己的 `call_id`、参数、结果和证据归属，执行器不再合并不同调用。
图片与 OCR 分支按各自子问题判断；同轮中输入、权限过滤和检索参数相同的底层任务可复用结果。
旧的 `queries` 数组不再作为工具入参接受，历史调用记录仍可展示和参与评测。

前端“文件库”支持单文件、批量文件和文本入库。默认使用 Chonkie 结构分块，也支持父子分块和层级分块。

重建全部知识索引：

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8010/api/declaration-qa/knowledge/reindex
```

MinerU 用于复杂 PDF 和 Office 文档解析，是可选组件；未启用时会按配置回退到本地解析器。

### 文档变更、去重与失败恢复

文件上传、文本入库和版本更新共用任务流水线：

```text
上传 / 提交版本
  → 队列 → 内容哈希、元数据和处理配置比对
  → 无变化：返回已有文档，记录跳过状态
  → 有变化：解析 / 分块 → Embedding → 数据库、向量索引、全文索引同步
  → 全部写入成功后记录完成；失败按配置重试，耗尽后等待人工处理
```

- 重复文件在解析和 Embedding 之前去重。文本入库使用稳定文档 ID；同一来源版本的相同更新也复用同一版本 ID。权限元数据、分块配置或 Embedding 配置变化不会被误判为无变化。
- “版本管理”可以填写完整新内容，也可以上传替换文件。文件更新接口为 `POST /knowledge/documents/{document_id}/versions/upload`，使用 multipart 的 `file`，可选 `title`、`policy_version`、`change_note`。新版本继承原文档版本组和 ACL，以草稿入库；内容无变化时返回已有版本。RQ 模式应以任务完成后的 `payload.document_id`、`version_no` 和 `skipped` 为准。
- 发布、下线、灰度调整与回滚同样返回 `job_id`，通过任务同步 PostgreSQL、Milvus 和 Elasticsearch。前端等待任务完成后显示结果，避免数据库状态已变更而检索索引仍保留旧状态。
- `GET /index-jobs/{job_id}` 返回处理阶段、内容哈希、跳过结果及 `payload.retry` 中的尝试次数和失败原因。`POST /index-jobs/{job_id}/retry` 可重新处理已结束的任务；排队或执行中的任务不能重复投递。前端支持重试失败任务和继续查看后台任务进度。
- RQ 默认最多自动重试 3 次，间隔为 10、30、90 秒，可用 `GOV_SERVICE_AGENT_INDEX_JOB_MAX_RETRIES` 和 `GOV_SERVICE_AGENT_INDEX_JOB_RETRY_INTERVAL_SECONDS` 调整。内联开发模式使用相同重试上限，立即重试。最终失败保留在任务表；RQ 的失败任务保留 7 天供排查。
- 去重记录只在所有索引写入成功后生效。处理同一文档或版本组的任务会串行执行，失败版本不会因残留哈希被跳过；新版本处理失败时，上一版本仍可使用。

当前增量判断以整篇文档为单位：没有变化时跳过整条处理链路，有变化时完整索引该版本。外部 Confluence、Git、数据库变更订阅尚未接入。

### 知识库访问控制

文档入库时可以在 `metadata` 中声明组织维度和访问范围。

```json
{
  "space": "稳定性保障",
  "department": "tech/infra/sre",
  "doc_type": "runbook",
  "owner": "tech/infra/sre",
  "tags": ["支付", "值班"],
  "acl_tokens": ["group:oncall-payments", "dept:tech/infra/sre"]
}
```

`acl_tokens` 支持 `all`（全员）、`dept:<部门路径>`、`group:<用户组>` 和 `user:<user_id>`，未声明时默认全员可见。
部门按路径逐级展开：授权给 `dept:tech` 的文档对 `tech/infra/sre` 的成员可见，反之不成立。

在 `.env` 中开启文档权限并配置人员目录。

```env
GOV_SERVICE_AGENT_ACL_ENABLED=true
GOV_SERVICE_AGENT_ACL_DIRECTORY_FILE=materials/curated/enterprise_kb/internet-company-v1/directory.json
```

- 启用 ACL 后 HTTP 问答与会话接口要求已认证的用户 ID。用签名 JWT，或由可信内部服务使用 API Key 和 `X-User-Id`。
- 用户所属的部门和组来自 JWT 的 `departments`、`groups` 声明及人员目录，按并集授权。
- 过滤条件在召回前下推到 Milvus（JSON 路径表达式）和 Elasticsearch（keyword 字段），检索缓存按访问主体隔离。
- 请求体 `metadata_filter` 中的 `acl_tokens` 一律忽略；开启后也不接受请求方指定 `status` / `doc_status`。
- 开启前必须先重建一次索引（`POST /knowledge/reindex`），让已入库片段带上 ACL token；未重建的旧片段在向量通道中不可见。
- 文档级过滤的覆盖范围为问答召回。管理与附件接口的访问权限由各自的鉴权配置管理。

### 企业知识库示例语料

`materials/curated/enterprise_kb/internet-company-v1/` 是一套按典型互联网公司内部知识库构造的合成语料
（23 篇，覆盖工程规范、稳定性、安全合规、数据口径、人事、财务、产品和 IT 支持，内容为虚构），
附带人员目录 `directory.json`。`materials/evaluation/enterprise-kb-v1-curation.json` 是对应的 59 道题：
47 道单文档题、4 道跨文档题、8 道越权题（无权限用户提问，受限文档不得出现在检索结果中）。

服务启动后导入语料并生成绑定文档 ID 的评测数据集。

```powershell
python scripts/import_enterprise_kb.py --base-url http://127.0.0.1:8010
python -m enterprise_kb_agent.application.evals.import_dataset materials/evaluation/enterprise-kb-v1.json
```

导入脚本在启用鉴权时可通过 `--api-key` 接收内部服务凭据。

## 评测

评测由两部分组成：

- PostgreSQL 保存数据集、用例、运行结果、评分、候选失败样本和发布门禁
- Langfuse 保存 Agent Trace，并接收 `eval.*` 和 `eval.case_passed` 分数

企业知识库问答使用 `enterprise-kb-v1.json`，由示例语料导入脚本生成。
此前评测中保存的业务确认步骤会标记为 `unsupported_turn`。

生产环境需启动独立评测 Worker：

```powershell
python -m enterprise_kb_agent.application.evals.worker
```

固定检索指标会在同一次运行中同时输出 `retrieval_recall_at_5`、
`retrieval_recall_at_10` 和 `retrieval_mrr_at_10`。启动运行时传入
`"run_retrieval_ablation": true`，会冻结Agent实际生成的检索Query，额外输出
`bm25`、`vector`、`rrf`、`rrf_rerank` 四组消融结果。

线上Trace采样必须使用独立调度进程，避免多个API Worker重复启动定时任务：

```powershell
python -m enterprise_kb_agent.application.evals.scheduler
```

调度器按稳定哈希抽样生产审计Trace，并无条件保留差评、工具错误、失败和高延迟样本；
Judge的忠实性等分数写回对应Langfuse Trace，抽样结果自动进入脱敏候选池。
裁判未单独配置 API 地址和凭据时会复用现有 LLM 配置；裁判模型与 Agent 模型相同时，
评测结果会记录 `self_evaluation=true`，便于区分同模型自评和独立模型评测。
候选仍需人工补充 `doc_id/chunk_id` 金标后才能提升为黄金用例。

### Badcase 知识治理

失败样本池现在支持按 `retrieval_miss`、`knowledge_missing`、`intent_mismatch`、
`slot_error`、`hallucination`、`tool_error`、`agent_loop` 和 `stale_policy` 归因。
知识类问题可以在评测中心创建知识修订草稿。草稿通过人工审核后，还必须把对应 Badcase
提升到草稿回归集，并在审核时间之后完成一次用例通过、数据集门禁也通过的评测运行，
才能发布为新的知识文档并进入索引队列。意图、槽位和 Prompt 类问题同样沉淀为回归用例
和人工修订任务，需通过评测门禁后再上线。

新增接口：

```text
POST /evaluation/candidates/{candidate_id}/knowledge-draft
POST /evaluation/candidates/{candidate_id}/knowledge-draft/review
POST /evaluation/candidates/{candidate_id}/knowledge-draft/publish
```

已执行过 `014_agentic_rag_online_evaluation.sql` 的数据库，需要重新执行该幂等迁移，为候选
表增加归因、知识草稿、线上评分和 `fingerprint` 字段。非空指纹会对仍处于
`new/triaged/labeled` 状态的重复候选执行更新合并，避免调度器反复生成同一条 Badcase。

GitHub Actions 中配置 `EVAL_BASE_URL`、数据集 ID、基线 Run ID 和 `EVAL_INTERNAL_API_KEY` 后，即可启用 PR 与夜间发布门禁。

## 常用 API

所有接口以 `/api/declaration-qa` 开头，完整参数见 Swagger。

| 功能 | 接口 |
| --- | --- |
| 流式问答 | `POST /chat/stream` |
| 会话 | `GET /sessions` |
| Agent Run | `GET /agent-runs/{run_id}` |
| 文档上传 | `POST /knowledge/documents`、`POST /knowledge/upload` |
| 文档版本 | `POST /knowledge/documents/{id}/versions` |
| 上传更新文件 | `POST /knowledge/documents/{id}/versions/upload` |
| 索引任务 / 重试 | `GET /index-jobs/{id}`、`POST /index-jobs/{id}/retry` |
| 评测数据集 | `GET/POST /evaluation/datasets` |
| 启动评测 | `POST /evaluation/datasets/{id}/runs` |
| 失败样本池 | `GET /evaluation/candidates` |
| 用户反馈 | `POST /feedback` |

## 项目结构

```text
frontend/                         React 前端
materials/                        知识材料与评测数据集
sql/postgresql/                   PostgreSQL 建库和迁移脚本
src/enterprise_kb_agent/api/           FastAPI 接口
src/enterprise_kb_agent/application/   Agent 工作流、工具和评测执行器
src/enterprise_kb_agent/rag/           检索、解析、切分和模型适配
src/enterprise_kb_agent/memory/        会话与长期记忆
src/enterprise_kb_agent/observability/ Langfuse 与性能观测
src/enterprise_kb_agent/storage/       PostgreSQL 仓储
tests/                            自动化测试
```

Python 包名为 `enterprise_kb_agent`，发行包为 `enterprise-kb-agent`。部署使用 `GOV_SERVICE_AGENT_*` 环境变量、`declaration_qa` 数据库 schema 和 `/api/declaration-qa` HTTP 前缀。

## 开发验证

```powershell
conda run -n langchain-agent python -m pytest -q

cd frontend
npm run build
```

提交前至少确认：

- `git diff --check` 无格式错误
- 后端相关测试通过
- 前端构建和浏览器交互正常
- 数据库迁移可重复执行
- 健康检查中的 `registered_tools` 只包含 `knowledge_search`

## License

当前仓库未声明开源许可证。对外发布或分发前，请补充许可证和第三方依赖合规说明。
