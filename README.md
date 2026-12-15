# 企业知识库助手

面向互联网公司内部知识库的 Agentic RAG 服务。员工可以查询工程规范、制度流程、运维手册和业务口径，回答会附上检索来源。

## 核心能力

- Agent 每次使用 `knowledge_search(query, strategy, modality)` 检索一个子问题，按证据覆盖情况迭代检索，并引用当前轮证据。
- Milvus 向量召回与 Elasticsearch 关键词召回经 RRF 融合和重排后返回。
- 通过 Confluence 原生 Webhook 与轮询、钉钉在线文档/知识库轮询、通用 Webhook、PostgreSQL CDC 行事件和分页变更接口同步知识，支持文档级 ACL 与组织维度过滤。
- PostgreSQL 持久化会话和审计。Langfuse、Ragas 与版本化评测集记录检索和回答表现。

## 架构

```text
React Frontend
      |
FastAPI + LangGraph Agent
      |-- knowledge_search --> ACL + Milvus + Elasticsearch + Reranker
      |-- Knowledge sync  --> PostgreSQL outbox --> RocketMQ --> Index worker
      |-- Memory          --> PostgreSQL Checkpointer / Store
      |-- Observability   --> Langfuse
      `-- Evaluation      --> PostgreSQL outbox --> RocketMQ --> Evaluation worker
```

## 技术栈

| 层级 | 技术 |
| --- | --- |
| 前端 | React 18、Vite、Lucide、React Markdown |
| API 与 Agent | FastAPI、Pydantic、LangGraph、LangChain |
| 模型 | DeepSeek、Qwen3-VL、DashScope Embedding / Rerank |
| 检索 | Milvus、Elasticsearch、RRF、父子上下文扩展 |
| 数据与任务 | PostgreSQL、Redis、RocketMQ（索引和评测独立队列）、SQLAlchemy |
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
docker compose up -d postgres postgres-eval redis milvus elasticsearch mq-proxy mq-init
```

本地 Compose 的 `mq-init` 等待 Broker 注册后创建索引的 `knowledge-sync` Topic / `knowledge-indexer` 消费组，以及评测的 `evaluation-runs` Topic / `evaluation-worker` 消费组。修改 Topic 或组名时须在 Broker 同步创建相应资源。代理向宿主机上的 Worker 通告 `127.0.0.1:32681`。跨主机部署时，同时调整代理通告地址、端口映射与客户端地址，确保 Worker 能直接连接返回的地址。

已有主库按顺序执行尚未应用的迁移。只在启用 Confluence 原生 Webhook 时需要 `019`。切换前先处理完旧 RQ 索引队列中的任务，历史任务不会自动重放。此前手动入库的文档使用不同的 ID。切换来源前先核对历史文档，避免相同内容以两个 ID 同时提供检索。

```powershell
Get-Content .\sql\postgresql\018_knowledge_sync.sql -Raw |
  docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U agentbase -d agentbase
Get-Content .\sql\postgresql\019_confluence_webhook.sql -Raw |
  docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U agentbase -d agentbase
Get-Content .\sql\postgresql\020_evaluation_queue.sql -Raw |
  docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U agentbase -d agentbase
Get-Content .\sql\postgresql\021_chunk_evaluation.sql -Raw |
  docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U agentbase -d agentbase
```

首次运行时初始化主库和评测库，合并 SQL 已包含上述迁移。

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

文档索引和异步评测统一使用 PostgreSQL 和 RocketMQ 5，各自使用独立 Topic、消费组和 Worker。示例配置让 API 和索引 Worker 共用 Milvus 和 Elasticsearch。开发环境如改用内存检索，API 可从 PostgreSQL 刷新已发布分块，但无法共享其他进程的内存向量。生产环境示例如下。

```env
GOV_SERVICE_AGENT_ENV=production
GOV_SERVICE_AGENT_ALLOW_IN_MEMORY_FALLBACKS=false

GOV_SERVICE_AGENT_VECTOR_BACKEND=milvus
GOV_SERVICE_AGENT_KEYWORD_BACKEND=elasticsearch
GOV_SERVICE_AGENT_ROCKETMQ_ENDPOINTS=127.0.0.1:32681
GOV_SERVICE_AGENT_ROCKETMQ_TOPIC=knowledge-sync
GOV_SERVICE_AGENT_ROCKETMQ_GROUP=knowledge-indexer
GOV_SERVICE_AGENT_SYNC_FEED_URL=
GOV_SERVICE_AGENT_SYNC_POLL_SECONDS=300

GOV_SERVICE_AGENT_EVALUATION_ENABLED=true
GOV_SERVICE_AGENT_EVAL_DATABASE_URL=postgresql+psycopg://eval_user:password@eval-db/enterprise_kb_agent_eval
GOV_SERVICE_AGENT_EVAL_QUEUE_BACKEND=rocketmq
GOV_SERVICE_AGENT_EVAL_ROCKETMQ_TOPIC=evaluation-runs
GOV_SERVICE_AGENT_EVAL_ROCKETMQ_GROUP=evaluation-worker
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

### 知识源增量同步

文档正文由源系统维护。文件库支持按名称、来源或外部 ID 检索，版本管理保留发布、下线、灰度和已有历史版本的对比与回滚。手动文件上传、粘贴入库、手动创建版本的接口已移除。聊天图片独立处理。

```text
Confluence 页面通知 / 定时轮询 ─┐
钉钉在线文档 / 知识库定时轮询 ──┤
Webhook / PostgreSQL CDC 行事件 ─┤
分页变更接口（默认每 5 分钟） ───┴→ PostgreSQL 任务与待投递记录 → RocketMQ → 索引 Worker
                                                                      ↓
                                      文档去重 → 分块与向量化 → PostgreSQL / Milvus / ES
```

API 与 Worker 使用同一主库和索引配置。使用 `python -m enterprise_kb_agent.indexing.worker` 或 `./restart-app.bat worker` 启动常驻进程，它同时负责轮询、发送和消费。`--poll-once` 只补拉一轮并持久化，投递和消费仍由常驻 Worker 完成。RocketMQ 使用独立的普通消息 Topic。生产环境可配置 `GOV_SERVICE_AGENT_ROCKETMQ_ACCESS_KEY`、`GOV_SERVICE_AGENT_ROCKETMQ_SECRET_KEY` 和 `GOV_SERVICE_AGENT_ROCKETMQ_TLS`。

#### 直接同步 Confluence

在 Worker 的 `.env` 中配置以下字段。`GOV_SERVICE_AGENT_CONFLUENCE_BASE_URL` 留空会关闭连接器。配置生效后，Worker 启动时立即同步，此后每隔 `GOV_SERVICE_AGENT_SYNC_POLL_SECONDS` 秒同步一次，默认 300 秒。通用变更接口可同时使用。

**权限范围** 连接器只导入正文读取账号可读的指定空间内的当前页面。`GOV_SERVICE_AGENT_CONFLUENCE_ACL_MODE` 默认为 `fixed`，所有页面共用 `GOV_SERVICE_AGENT_CONFLUENCE_ACL_TOKENS`；此模式要求所有同步页面具有一致的目标读者，可见范围必填，只有全部内容都允许知识库全员阅读时才可单独填写 `all`。设置为 `inherit` 后，连接器按每页的有效阅读权限生成本地用户 ACL，配置方式见下文。受限文档要求 API 和 Worker 均启用 ACL，并使用可信认证身份。

Cloud 配置示例，空间 Key 和 ACL 用英文逗号分隔。将占位值换成实际值，令牌只保存在本地环境或密钥管理服务中。

```dotenv
GOV_SERVICE_AGENT_CONFLUENCE_EDITION=cloud
GOV_SERVICE_AGENT_CONFLUENCE_BASE_URL=https://your-team.atlassian.net/wiki
GOV_SERVICE_AGENT_CONFLUENCE_SPACE_KEYS=ENG,OPS
GOV_SERVICE_AGENT_CONFLUENCE_EMAIL=kb-reader@example.com
GOV_SERVICE_AGENT_CONFLUENCE_TOKEN=<API_TOKEN>
GOV_SERVICE_AGENT_CONFLUENCE_CLOUD_ID=
GOV_SERVICE_AGENT_ACL_ENABLED=true
GOV_SERVICE_AGENT_CONFLUENCE_ACL_MODE=fixed
GOV_SERVICE_AGENT_CONFLUENCE_ACL_TOKENS=group:engineering
```

- **Cloud** 使用账号邮箱和 API token。带作用域的令牌需填写站点 Cloud ID，并授权读取空间和页面（`read:space:confluence`、`read:page:confluence`）。此时请求会通过 Atlassian API 网关发送，文档链接仍指向原站点。普通站点令牌留空 Cloud ID。
- **Data Center** 将 `EDITION` 改为 `data_center`，`BASE_URL` 改为自建站点 HTTPS 根地址，保留实际上下文路径（如 `https://wiki.example.com/confluence`）。`TOKEN` 使用只读账号的个人访问令牌（PAT），`EMAIL` 和 `CLOUD_ID` 留空。

**自动继承逐页权限** 在上述连接配置基础上，API 和 Worker 使用一致的 ACL 开关及用户目录，Worker 设置以下继承配置：

```dotenv
GOV_SERVICE_AGENT_ACL_ENABLED=true
GOV_SERVICE_AGENT_ACL_DIRECTORY_FILE=/absolute/path/confluence-directory.json
GOV_SERVICE_AGENT_CONFLUENCE_ACL_MODE=inherit
GOV_SERVICE_AGENT_CONFLUENCE_ACL_TOKENS=
GOV_SERVICE_AGENT_CONFLUENCE_PERMISSION_EMAIL=kb-permissions@example.com
GOV_SERVICE_AGENT_CONFLUENCE_PERMISSION_TOKEN=<PERMISSION_API_TOKEN>
```

目录 JSON 的键是本系统认证后的用户 ID，Cloud 使用稳定的 `accountId` 做关联，不使用邮箱、显示名或群组同名匹配：

```json
{
  "users": {
    "1001": {
      "departments": ["tech/infra/sre"],
      "groups": ["engineering"],
      "confluence_account_id": "<atlassian-account-id-1001>"
    },
    "1002": {
      "departments": ["tech/infra"],
      "groups": ["engineering"],
      "confluence_account_id": "<atlassian-account-id-1002>"
    }
  }
}
```

Data Center 将每个用户的 `confluence_account_id` 换成 `confluence_user_key`，值使用 Confluence 的稳定 `userKey`。映射须一对一；重复字段、重复远端账号或无效目录会中止同步。无映射用户不会获得授权。同步最终仅生成 `user:1001` 这样的个人 ACL，不直接复制远端用户组名；部门和群组字段用于本地目录及可选的 ACL 上限。

- **Cloud 权限读取** 对每个映射账号调用内容权限检查接口检查 `read`。检查其他账号要求查询账号具备 `Confluence Administrator` 全局权限。使用带作用域的令牌时，还需 `read:content.permission:confluence`（细粒度）或 `read:confluence-content.permission`（经典）权限作用域。查询复用正文连接的 Cloud ID，自动将 v2 路径切换到 v1，保留 `/ex/confluence/<cloudId>/wiki` 网关前缀。
- **Data Center 权限读取** 先从活跃许可用户列表排除停用、已删除或无许可的账号，再读取映射用户的组关系、用户及群组的全局 `use` 和空间 `read` 权限，最后与页面及全部祖先的阅读限制逐层求交集。查询账号必须有权读取这些接口和祖先页面。采用普通用户的显式阅读授权，不向本地复制匿名访问或管理员绕过限制的能力；部署版本须支持相应 REST 接口。活跃用户接口依赖远端搜索索引，站点重建索引期间其结果可能暂不完整。
- **账号与上限** `PERMISSION_EMAIL`、`PERMISSION_TOKEN` 留空时分别复用正文读取凭据；Data Center 仅使用令牌，邮箱留空。可为权限查询单独提供凭据，正文仍使用原只读账号。继承模式的 `ACL_TOKENS` 留空或单独填 `all` 表示不额外收窄；填写 `group:engineering`、`dept:tech` 或个人 token 则根据本地目录进一步取交集，不能扩大 Confluence 授权。`all` 不得与受限 token 混用。
- **无授权与失败** 页面无匹配读者时写入独立的拒绝访问标记，索引不会将它回退成 `all`，空身份也无法匹配。权限查询失败、分页不完整或阅读限制未展开时中止当前同步并等待重试，不生成默认公开 ACL。已有索引保留上一成功同步的 ACL，直到后续更新或下线任务完成。
- **权限变化** 每轮轮询重新加载目录、读取页面详情并计算权限，ACL 参与页面策略指纹。即使正文版本不变，祖先限制、空间授权、远端组成员或本地映射发生变化，导致有效读者变化后仍会提交新索引任务。页面 Webhook 会重新读取该页权限；祖先及空间变更影响的子页面、账号或组变化，以及没有发出页面通知的变更，由后续轮询补齐。生效时间还包括队列和索引处理耗时，不是请求时实时鉴权。Cloud 请求量随页面数和映射账号数增长，应按规模设置轮询间隔。

**运行条件** 按快速开始安装依赖和启动 PostgreSQL、RocketMQ。已有主库需应用 `018_knowledge_sync.sql`，连接器复用其中的游标和任务表。配置完成后运行 `./restart-app.bat worker`，已运行的 Worker 需要重启。`--poll-once` 对所有已配置的源各拉取一轮，只写入任务和游标。

**更新与删除** 每轮分页读取空间的页面列表，按站点和页面 ID 识别文档。默认还会读取页面详情并完整枚举 PDF、DOCX、DOC 附件。`inherit` 模式每轮重新计算页面权限；页面版本、空间、有效 ACL 或附件清单变化时才提交索引任务。同步保留标题、正文文本、表格文字、来源链接和原始页面版本，不执行宏。页面事件和游标在同一事务内提交。连接器维护独立递增的同步版本，允许同一页面以原版本恢复，也允许页面正文版本不变时更新附件。

**PDF / Word 附件** Cloud 和 Data Center 均支持。附件作为所属页面的派生分块参与检索，保留文件名、附件 ID、附件版本和来源链接，沿用页面的固定或继承 ACL。不是单独的知识库文档；附件移除、改名、版本更新会重建该页分块，页面下线或删除会连同其附件分块一起移除。已有页面会在升级后的下一轮成功同步中补入附件。默认每 5 分钟轮询一次，生效时间还包括排队和解析耗时。

```dotenv
GOV_SERVICE_AGENT_CONFLUENCE_ATTACHMENTS_ENABLED=true
GOV_SERVICE_AGENT_ATTACHMENT_INDEXING_ENABLED=true
GOV_SERVICE_AGENT_ATTACHMENT_MAX_PER_DOCUMENT=30
GOV_SERVICE_AGENT_ATTACHMENT_MAX_BYTES=20971520
```

- Cloud 令牌需要 `read:attachment:confluence` 权限；Data Center 的 PAT 账号需能读取相应页面及附件。下载凭据仅从 Worker 配置读取，不写入任务、文档或前端。Cloud 下载经签名 CDN 重定向时，不转发 Confluence 认证头或 Cookie。
- PDF、DOCX 复用已配置的文档解析器；扫描 PDF 的识别效果和范围取决于 MinerU/OCR 配置及现有页数限制。旧版 `.doc` 需要 Worker 安装 LibreOffice，并可通过 `GOV_SERVICE_AGENT_LEGACY_DOC_CONVERTER_COMMAND` 指定命令。当前只同步这三种附件类型，不下载外部链接或执行预览宏。
- 每页默认最多 30 个受支持附件，每个最大 20 MiB。完整附件清单参与变更检测；超过数量限制或枚举失败时不推进游标，避免把未读取到的附件误判为删除。下载或解析失败时整页索引任务失败并按原有队列策略重试，保留上次完整内容，失败详情可在索引任务中查看。Worker 收到 ACL 变化后会先收回旧索引中的失效权限，再处理附件；失败期间只保留新旧 ACL 的保守交集，不向新增读者开放旧内容。新的完整 ACL 在索引成功后生效。
- 附件在 Worker 中按快照版本回查后下载；版本变更会拒绝旧快照，等待后续轮询提交的新任务。附件二进制不长期缓存，也不向当前公开图片接口导出附件内图片；检索支持解析得到的文本与表格，引用指回 Confluence 的附件地址。
- 将 `CONFLUENCE_ATTACHMENTS_ENABLED` 设为 `false` 后，下一轮成功同步会移除该页已有附件分块，保留页面正文。API 与 Worker 的附件开关应保持一致。关闭整个连接器仍沿用下文的原有保留策略。

只有所有配置空间均完成枚举后，才会按 ID 再查缺失页面。页面返回 404（也可能因服务账号失去可见权限）、不再处于当前发布状态或已移出所选空间时，会提交知识库删除任务。网络异常、鉴权失败或分页中断不会按缺失批量删除。停用连接器或从配置中移除整个空间会停止跟踪，已导入的文档仍保留，收回访问权限时需另行下线这些文档。

#### Confluence 原生 Webhook

回调地址为 `POST /api/declaration-qa/knowledge/sync/confluence`。启用后可以直接发送页面事件 JSON，无需组装 `DocumentChange`。定时轮询继续补漏。每套配置对应一个站点，请使用 HTTPS，保留原始请求体、签名和认证头，回调 URL 不带查询参数。

已有主库在 `018` 的基础上执行 `019_confluence_webhook.sql`。在 API 和常驻 Worker 中配置一致的 `CONFLUENCE_BASE_URL`、`CONFLUENCE_EDITION`、主库和下列开关。Worker 继续使用上文的只读账号、空间与 ACL。签名密钥只需配置在 API，单独存放，不要复用 REST 令牌或内部 API Key。配置后重启 API 和常驻 Worker。

```dotenv
GOV_SERVICE_AGENT_CONFLUENCE_WEBHOOK_ENABLED=true
GOV_SERVICE_AGENT_CONFLUENCE_WEBHOOK_SECRET=<站点的回调密钥>
GOV_SERVICE_AGENT_CONFLUENCE_CONNECT_CLIENT_KEY=
```

| 通知来源 | 配置和签名方式 |
| --- | --- |
| Data Center | 在管理后台的 Webhooks 中填写回调 URL，Secret 与 `WEBHOOK_SECRET` 一致，`CONNECT_CLIENT_KEY` 留空。接收端按原始请求体校验 `X-Hub-Signature` 的 HMAC-SHA256。 |
| Cloud Connect | 使用已安装应用的 `sharedSecret` 和 `clientKey` 分别填写 `WEBHOOK_SECRET`、`CONNECT_CLIENT_KEY`。在描述符中把页面事件的 `url` 设为上述完整相对路径，保留请求体。接收端校验 `Authorization: JWT …` 的 HS256 签名、签发方、时间和请求路径哈希（qsh）。此模式不接受 HMAC。应用安装和密钥轮换由部署方管理。 |
| Cloud Forge | 由 Forge 触发器将原始事件对象序列化为 JSON，使用独立的 `WEBHOOK_SECRET` 对实际发送的字节计算 HMAC-SHA256，设置 `X-Hub-Signature: sha256=<小写十六进制摘要>`。`CONNECT_CLIENT_KEY` 留空。支持 Forge 事件格式，未实现 Forge Remote 的 FIT 验证。 |

按站点支持的事件订阅 `page_created`、`page_updated`、`page_moved`、`page_trashed`、`page_removed`、`page_restored`、`page_archived`、`page_unarchived` 等，也可订阅 `attachment_created`、`attachment_updated`、`attachment_removed`、`attachment_trashed`、`attachment_restored` 等附件事件。接收端支持 `X-Event-Key`、`event`、`webhookEvent` 和 `eventType`。Connect 也可只带 `page` 对象。附件事件只有明确携带所属页面（`page.id`、类型为 `page` 的 `attachment.container`，或 `containerType=page` 的 `content.containerId`）才会触发该页回查；未携带父页面的附件通知被忽略，由轮询补齐。通知中的附件链接、版本和正文不用于下载或写入。以下为两种请求体的精简示例。

```json
{"event":"page_updated","page":{"id":12345,"spaceKey":"ENG","version":8}}
```

```json
{"eventType":"avi:confluence:restored:page","content":{"type":"page","id":"12345"}}
```

- `202` 返回 `notice_id` 和 `page_id`，表示通知已写入 `declaration_qa.confluence_webhook_inbox`。该序号仅用于标识通知，索引任务在回查后按需创建。签名通过但无需处理的事件返回 `204`。格式或页面 ID 错误返回 `400`，签名错误返回 `401`，请求体超过 1 MiB 返回 `413`，未开启返回 `404`，配置或入库不可用返回 `503`。
- 同站点同页面的待处理通知合并。常驻 Worker 空闲时每秒检查一次，按页面 ID 向配置的站点读取当前状态。通知中的链接、正文、版本、空间和 ACL 均不用于写入。只有已同步且仍在跟踪范围内的页面才可能下线，迟到的删除通知会重新确认页面是否已恢复。`fixed` 使用统一 ACL，`inherit` 回查该页当前有效阅读权限；支持站点发出的页面权限更新通知，未覆盖的权限变化由轮询补齐。
- 回查失败或 Worker 退出时，未确认的通知可在 5 分钟租约到期后再次领取。回查期间收到的新通知保留独立序号。轮询和推送共用页面游标、递增版本和 Outbox，避免对同一快照重复建任务。`--poll-once` 只执行轮询。

#### 钉钉在线文档 / 知识库

支持企业内部应用读取钉钉知识库目录中的在线文字文档（`category=ALIDOC`、`extension=adoc`），也可直接指定在线文档节点 ID。钉钉与 Confluence 可以同时启用，共用 PostgreSQL 事务任务表、RocketMQ 和检索索引；文档 ID 按来源、企业和节点区分，内容相同也不会跨来源合并权限。不需要增加数据库迁移。

**应用与同步账号** 在钉钉开放平台配置企业内部应用，开通知识库读取、知识库节点读取和企业存储文件读权限，并在应用可用范围内指定一个能读取目标资料的同步账号。读取 API 的 `operatorId` 使用该账号的 **unionId**，不是 userId。将应用 AppKey、AppSecret、企业 corpId 和同步账号 unionId 配置到索引 Worker；凭据仅用于请求官方 `https://api.dingtalk.com`，不会存入索引任务。客户端在本轮同步内缓存 accessToken，过期或收到 401 时刷新；限流和服务端临时错误有次数受限的重试。

```dotenv
GOV_SERVICE_AGENT_DINGTALK_ENABLED=true
GOV_SERVICE_AGENT_DINGTALK_APP_KEY=<企业内部应用 AppKey>
GOV_SERVICE_AGENT_DINGTALK_APP_SECRET=<企业内部应用 AppSecret>
GOV_SERVICE_AGENT_DINGTALK_CORP_ID=<企业 corpId>
GOV_SERVICE_AGENT_DINGTALK_OPERATOR_UNION_ID=<同步账号 unionId>
GOV_SERVICE_AGENT_DINGTALK_WORKSPACE_IDS=<知识库 workspaceId>,<另一知识库 workspaceId>
GOV_SERVICE_AGENT_DINGTALK_DOCUMENT_IDS=
GOV_SERVICE_AGENT_DINGTALK_ACL_MODE=inherit
GOV_SERVICE_AGENT_DINGTALK_ACL_TOKENS=
GOV_SERVICE_AGENT_ACL_ENABLED=true
GOV_SERVICE_AGENT_ACL_DIRECTORY_FILE=/absolute/path/knowledge-directory.json
```

`WORKSPACE_IDS` 从官方知识库接口的 `workspaceId` 字段获取。只同步部分在线文档时，留空 `WORKSPACE_IDS`，把 `https://alidocs.dingtalk.com/i/nodes/<节点ID>` 中的节点 ID 填入 `DOCUMENT_IDS`。两项均支持英文逗号分隔，至少配置一项。连接器会校验知识库返回的 `corpId`，阻止跨企业混入文档。

**默认逐用户继承权限** API 和 Worker 均启用 ACL，使用一致的本地用户目录。目录键是本系统登录认证后的用户 ID，`dingtalk_union_id` 是对应钉钉账号的稳定标识，不按姓名或同名部门关联。例如：

```json
{
  "users": {
    "1001": {"departments": ["tech/infra"], "groups": ["engineering"], "dingtalk_union_id": "<员工一 unionId>"},
    "1002": {"departments": ["hr"], "dingtalk_union_id": "<员工二 unionId>"}
  }
}
```

每轮重新读取目录，并针对每个映射账号调用节点接口，带上其 `operatorId` 和 `withPermissionRole=true`。只把 `OWNER`、`MANAGER`、`EDITOR`、`DOWNLOADER`、`READER` 映射为对应的本地个人 ACL；`NONE` 和明确的无权读取结果不会授权。这样由钉钉计算知识库、文档及组关系产生的最终读取权限，不直接复制远端组名。无映射用户不被授权，重复 unionId 或损坏的目录会阻止本轮同步。全部账号不可读时写入拒绝所有用户的独立标记，不退回全员可见。

`DINGTALK_ACL_TOKENS` 在继承模式可留空，填写 `group:engineering`、`dept:tech` 或个人 token 时仅进一步收窄读者。若所有同步资料确实有相同读者，可显式使用 `DINGTALK_ACL_MODE=fixed` 并配置 ACL；此模式不会逐页继承钉钉权限，只有全部资料允许知识库全员查看时才可填 `all`。不同平台的用户映射可以保存在同一个目录中。

**启动与更新** 使用已有的 `./restart-app.bat worker` 或 `python -m enterprise_kb_agent.indexing.worker`。默认每 300 秒同步一次，间隔由 `GOV_SERVICE_AGENT_SYNC_POLL_SECONDS` 控制。已有 Worker 在配置后需重启。`--poll-once` 只读取一轮并提交持久任务，实际索引仍由常驻 Worker 处理。

- 正文转换保留标题、段落、文本链接的显示文字、列表、引用、高亮/分栏中的嵌套文字以及文档内表格。钉钉返回的图片和 `Undefined` 等未支持块不做 OCR，跳过的类型和数量记录在文档的 `dingtalk_unsupported_blocks` 元数据中。本接入不处理在线表格（`axls`）、演示、钉盘上传文件和快捷方式，也不会下载正文中的外部链接。
- 每轮完整枚举配置的目录，并读取正文和有效权限；正文、标题、移动位置或 ACL 改变才创建新索引任务，源时间戳不变的内容更新也会识别。读取前后核对节点修改信息，遇到并发编辑或游标竞争时重新读取。源更新时间仅作元数据，任务使用本系统的单调版本号，允许删除后恢复。
- 只有所有配置知识库枚举成功后才核对缺失文档，并按 ID 回查；明确删除、同步账号明确失去文档读取权限、文档移出配置范围时提交删除任务。分页中断、网络错误、应用权限缺失不当作批量删除。关闭连接器或从配置中移除整个知识库/显式文档会停止跟踪并保留已导入内容，需要回收历史内容时应另行下线。
- 权限变化不是实时校验：生效时间包括轮询、权限查询、队列和索引耗时；源端查询失败时保留上一成功快照。Worker 收到新的 ACL 后先收回旧索引中的失效权限，再构建新内容，新增读者需等新内容完整索引后才能访问。
- 默认每轮最多检查 5000 个目录节点，每篇正文最多 10000 个块/行内元素/表格单元格，分别由 `DINGTALK_MAX_NODES` 和 `DINGTALK_MAX_BLOCKS` 控制。超过限制、正文格式不完整或权限响应未知时停止该轮，不发布截断内容。继承模式的请求量随文档数与映射用户数增长，应按企业规模调整同步范围和轮询间隔。

接口契约参考钉钉官方 [获取节点列表](https://open.dingtalk.com/document/development/get-node-list)、[获取节点](https://open.dingtalk.com/document/development/get-knowledge-base-acquisition-node)、[查询块元素](https://open.dingtalk.com/document/development/api-docblocksquery) 和 [块元素数据结构](https://open.dingtalk.com/document/development/block-data-structure)。本仓库提供离线契约和检索回归；部署方仍需用本企业应用验证权限与实际资料读取。

#### 通用变更通知

可信上游携带 `X-Gov-Service-Agent-API-Key` 向 `POST /api/declaration-qa/knowledge/sync/events` 提交单条事件。服务端用 `GOV_SERVICE_AGENT_INTERNAL_API_KEY` 验证服务身份。`202` 表示任务已持久化，响应中的 `job_id` 可查询进度。`upsert` 需要完整文本或 Markdown 和显式的 `metadata.acl_tokens`。全员公开请传 `["all"]`。受限知识需要 API 和 Worker 同时启用 ACL。

```json
{
  "source": "wiki",
  "external_id": "payroll/guide",
  "revision": 42,
  "operation": "upsert",
  "title": "薪资核对流程",
  "content": "每月第三个工作日完成核对。",
  "metadata": {"acl_tokens": ["dept:hr"], "department": "hr"}
}
```

删除同样需要一个更大的版本号，源系统需保留可补拉的删除事件。

```json
{"source":"wiki","external_id":"payroll/guide","revision":43,"operation":"delete"}
```

`source` 与 `external_id` 共同决定稳定文档 ID。`revision` 是同一源文档严格递增的正整数，删除后重建也要递增。同版同内容复用任务，同版不同内容返回 `409`。消费时跳过已有更新版本的事件，删除后保留版本记录，防止旧更新恢复已删除的文档。源版本与知识库管理版本独立，源同步会更新同一文档，沿用已有发布状态，不会自动创建一串草稿。

#### 数据库变更与轮询补漏

同一接口和轮询页还可接收 PostgreSQL CDC 行事件，可带 `payload` 外层。`op` 为 `c`、`r`、`u` 时读取 `after` 的 `id`、`title`、`content`、`metadata` 和可选 `source_url`，`d` 读取 `before.id`。`source.db`、`source.schema`、`source.table` 拼成来源，例如 `corp.public.docs`，`source.lsn` 是正整数版本号。若源端同一文档有多次变更共用 LSN，适配器需先生成递增版本，再发送上面的标准事件。数据库日志采集和 Git 通知转换由上游负责。Confluence 原生事件使用上方的专用回调接口。

配置 `GOV_SERVICE_AGENT_SYNC_FEED_URL` 后，Worker 启动时立即拉取，之后按 `GOV_SERVICE_AGENT_SYNC_POLL_SECONDS` 轮询。留空时关闭该变更接口的轮询，不影响 Confluence 同步。可用 `GOV_SERVICE_AGENT_SYNC_FEED_TOKEN` 设置出站 Bearer 凭据。上游提供 `GET <feed>?cursor=<上页游标>&limit=100`，首次游标为空。每页最多 100 条，响应示例如下。

```json
{
  "events": [{"source":"wiki","external_id":"payroll/guide","revision":43,"operation":"delete"}],
  "next_cursor":"2026-12-14T09:00:00Z/43",
  "has_more":false
}
```

上游可用变更日志序号或 `(updated_at, 唯一变更 ID)` 作为稳定游标。有事件或还有下一页时必须推进游标。空闲时返回空数组、原游标和 `has_more=false`。每页的游标和任务在同一事务提交，失败后从最后成功页继续。通用 Webhook 不会推进该变更接口的补拉游标。单次最多处理 100 页，积压可用下一轮继续补拉。

#### 异步任务和失败恢复

- 发布、下线、灰度、回滚、删除、全量重建和评测知识草稿入库使用同一索引队列。RocketMQ 消息仅包含任务 ID。任务正文保存在 PostgreSQL。索引按文档版本组串行处理，全量重建与增量写入互斥。管理写请求返回 `202` 和任务 ID，删除结果与重建数量在任务完成后查询。评测草稿提交后进入 `indexing`，其 `knowledge_draft.job_id` 对应索引任务，索引成功后才标记 `published`。
- 入库复用原始内容、业务元数据、处理配置和完整性记录。内容与处理条件未变化时跳过解析和向量计算。ACL 或正文变化会重建该篇文档的索引。在原地更新期间，暂存或失败的文档暂时不可检索，重试仍沿用原发布状态。PostgreSQL 在文档事务提交时递增 `knowledge_sync_state.revision`，问答进程按该修订隔离缓存。使用 Milvus 和 Elasticsearch 组合时按需读取分块，无须在每次更新后加载全库。
- 投递失败后 10 秒再发，已投递但未完成的记录租约为 5 分钟。索引失败默认间隔 10、30、90 秒重试，耗尽后写入 `failed` 和 `payload.retry.dead_letter=true`，由应用记录待人工处理的任务，不另外发送至 RocketMQ 死信 Topic。异常退出时未确认的消息可重新消费。
- `GET /api/declaration-qa/index-jobs/{job_id}` 查看阶段与结果，`POST /api/declaration-qa/index-jobs/{job_id}/retry` 重新激活已失败的任务。源同步任务的查询和重试要求内部服务身份。排查积压可查看 `knowledge_sync_events.ready_at`、`lease_until`、`dispatch_attempts` 和 `dispatch_error`。
- `POST /api/declaration-qa/knowledge/reindex` 用于主动重建全部已发布知识的检索索引。索引重建、变更同步与任务结果可以分别追踪。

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

`acl_tokens` 支持 `all`（全员）、`dept:<部门路径>`、`group:<用户组>` 和 `user:<user_id>`。外部同步要求显式传入非空列表，缺失时拒收。仅未声明权限的历史文档沿用全员可见的默认值。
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

示例语料含受限文档。先为 API 和索引 Worker 开启 ACL，并为 API 设置内部服务密钥。启动两个进程后，在运行脚本的终端设置 `GOV_SERVICE_AGENT_INTERNAL_API_KEY`，再导入语料并生成绑定文档 ID 的评测数据集。

```powershell
python scripts/import_enterprise_kb.py --base-url http://127.0.0.1:8010
python -m enterprise_kb_agent.application.evals.import_dataset materials/evaluation/enterprise-kb-v1.json
```

导入脚本通过 `GOV_SERVICE_AGENT_INTERNAL_API_KEY` 环境变量或 `--api-key` 接收内部服务凭据。生成数据集前会等待索引完成。修改语料或权限时请同时递增清单中对应条目的 `revision`，缺省为 1。

## 评测

评测由两部分组成：

- PostgreSQL 保存数据集、用例、运行结果、评分、候选失败样本和发布门禁
- Langfuse 保存 Agent Trace，并接收 `eval.*` 和 `eval.case_passed` 分数

企业知识库问答使用 `enterprise-kb-v1.json`，由示例语料导入脚本生成。
此前评测中保存的业务确认步骤会标记为 `unsupported_turn`。

异步评测需启动独立评测 Worker，API 与 Worker 使用一致的主库、评测库和 RocketMQ 配置：

```powershell
python -m enterprise_kb_agent.application.evals.worker
```

评测任务和参数保存在主库的 `eval_runs` / `eval_jobs`，两者在同一事务中创建，API 返回 `202`。独立评测库用于回放时的会话、业务夹具和审计隔离。Worker 同时负责投递待发送记录、回收过期执行和消费评测消息；消息仅包含 `run_id`，不传递 Python 函数或数据集正文。Redis 继续用于缓存等其他功能。

| 配置 | 默认值 | 含义 |
| --- | --- | --- |
| `GOV_SERVICE_AGENT_EVAL_JOB_TIMEOUT_SECONDS` | 14400 | 每次执行的硬超时，含工作流初始化；到期终止子进程 |
| `GOV_SERVICE_AGENT_EVAL_JOB_MAX_RETRIES` | 3 | 首次执行之外的最多重试次数 |
| `GOV_SERVICE_AGENT_EVAL_JOB_RETRY_INTERVAL_SECONDS` | 10 | 重试间隔基数，默认依次为 10、30、90 秒，最大 3600 秒 |
| `GOV_SERVICE_AGENT_EVAL_WORKER_CONCURRENCY` | 1 | 每个 Worker 的最大并发执行数，也可启动多个实例 |
| `GOV_SERVICE_AGENT_EVAL_HEARTBEAT_SECONDS` | 20 | 数据库租约和消息不可见时间的续租间隔 |
| `GOV_SERVICE_AGENT_EVAL_LEASE_SECONDS` | 90 | 数据库执行租约 |
| `GOV_SERVICE_AGENT_EVAL_INVISIBLE_SECONDS` | 120 | RocketMQ 消息不可见时间，长任务持续续租 |

心跳间隔的三倍不得超过租约或消息不可见时间。每次执行使用 `spawn` 子进程，支持 Windows 和 Linux；关闭 Worker、续租失败或超时时会停止子进程，父进程消失后子进程也会退出。默认每实例执行一个任务，可按模型限额调整并发。

重复消息通过数据库原子领取和执行令牌隔离；失效执行不能再写入明细、评分或最终结果。运行异常、超时和进程崩溃执行有界重试；参数/类型错误直接失败。评分或发布门禁不达标属于已完成的评测，不触发重试。重试从头回放并清除上一次不完整的明细和评分，因此不会累计重复结果；已发出的模型请求和外部 Trace 可能重复，不能保证外部调用恰好一次。

成功结果或下一次重试安排提交数据库后才确认消息。发送失败默认 10 秒后再发，发送后 60 秒仍未领取可重新投递。重试耗尽后 `eval_runs.status=failed`、`eval_jobs.dead_letter=true`，停止自动投递；修复原因后从评测页面重新创建运行。这里由应用记录死信，不另外发送至 MQ 死信 Topic。排查可查询 `eval_jobs.attempts`、`last_error`、`dispatch_error`、`lease_until` 和 `ready_at`。

从 RQ 升级时，先暂停创建新评测，让旧版本 RQ Worker 处理完已排队和运行中的评测，再停止旧 Worker。主库应用 `020_evaluation_queue.sql`，运行 `docker compose run --rm mq-init` 创建评测 Topic 和消费组，将 API / Worker 的 `GOV_SERVICE_AGENT_EVAL_QUEUE_BACKEND` 改为 `rocketmq`，然后部署并启动新版本。旧 `GOV_SERVICE_AGENT_EVAL_QUEUE_NAME` 已移除；历史 RQ 任务不会自动重放，遗留未完成任务需在确认旧 Worker 已停止后重新创建。仅本地同步调试保留 `inline`，生产配置不允许该模式。

队列的 PostgreSQL 集成测试会创建并清理独立临时数据库，需要提供具有建库权限的测试连接。以下命令从临时目录运行，避免加载项目的实际 `.env`：

```powershell
$env:EVAL_QUEUE_TEST_DATABASE_URL = "postgresql+psycopg://postgres:password@localhost:5432/postgres"
$evaluationProject = (Get-Location).Path
$env:PYTHONPATH = "$evaluationProject\src"
Push-Location $env:TEMP
try {
  python -m pytest "$evaluationProject\tests\enterprise_kb_agent_evaluation_queue_test.py" "$evaluationProject\tests\enterprise_kb_agent_worker_test.py" -q
} finally { Pop-Location }
```

如需真实 MQ 冒烟测试，额外设置 `EVAL_QUEUE_TEST_ROCKETMQ_ENDPOINTS`，指向已创建默认评测 Topic / 消费组的隔离测试服务；未设置时跳过该项。

固定检索指标会在同一次运行中同时输出 `retrieval_recall_at_5`、
`retrieval_recall_at_10` 和 `retrieval_mrr_at_10`。启动运行时传入
`"run_retrieval_ablation": true`，会冻结Agent实际生成的检索Query，额外输出
`bm25`、`vector`、`rrf`、`rrf_rerank` 四组消融结果。

所有检索评测统一以 **chunk** 为单位，包括完整数据集、单条运行、旧版离线入口、发布门禁和四组消融评测。每道题用 `expected_chunk_ids` 标注应命中的全部相关 chunk；`expected_doc_ids` 仅保留文档来源信息。不能把相关文档里的所有 chunk 自动当作该问题的金标。

- `Recall@K = |前 K 个结果的 chunk_id 集合 ∩ 全部期望 chunk_id 集合| / |全部期望 chunk_id 集合|`。例如应命中 A、B、C，前 5 个结果命中 A、C，则 Recall@5 为 `2/3`。
- Precision@K 的分母为 K；Hit@K 表示是否命中过至少一个金标 chunk；MRR 使用第一个正确 chunk 的排名；NDCG 使用去重后的正确 chunk 排名。重复率也按 chunk ID 计算，同文档的不同 chunk 不是重复。
- 先取前 K 个结果再统计命中；重复 chunk 不增加命中数，也不会用第 K 名之后的结果补位。金标去重后全部保留，超过 K 个也不会截断分母。父块上下文扩展不让同文档的其他 chunk 自动获得命中。
- 汇总指标为有 chunk 标注用例的宏平均，`recall_at_k` 是分数平均，`hit_at_k` 单独表示命中率。缺少 chunk 金标的指标为 `null`，不混入平均；只标文档的旧用例还需补充 chunk 金标，不能通过检索发布门禁。门禁检查 chunk Recall@K，默认阈值为 0.95。
- RAGAS、离线 Judge 和线上 Judge 的检索证据也按 chunk ID 去重，使用命中 chunk 的正文，不使用扩展父块的整段正文替代。答案相关性、忠实度等仍评估回答质量，检索指标与这些语义评分分别记录。

每条运行明细的 `retrieval_evaluation` 保存计算版本、K、期望 chunk、实际 chunk 排名及各 K 的命中列表，页面可查看分子和分母。主库需要应用 `021_chunk_evaluation.sql`。历史结果保持原值；新旧计算版本的检索指标不会直接进行基线差值比较，补齐金标后需重新运行。新版本计算标识为 `chunk-retrieval-v2`。

企业语料导入脚本会保留 curation 中显式填写的 `expected_chunk_ids`。旧 curation 若只有 `source_files`，生成的数据集仍需人工补齐 chunk 金标；已有按 chunk 标注的 `database-retrieval-golden-v1.json` 可继续使用。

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
| Confluence 原生页面通知 | `POST /knowledge/sync/confluence` |
| 通用知识源通知 | `POST /knowledge/sync/events` |
| 文档列表 | `GET /knowledge/documents` |
| 历史版本对比 | `GET /knowledge/documents/{left}/compare/{right}` |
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
