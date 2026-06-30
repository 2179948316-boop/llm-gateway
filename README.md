# LLM Application Gateway

多模型智能路由中间件 -- 根据请求复杂度自动将 LLM 请求分发到最合适的模型，兼顾质量与成本。

## 项目介绍

这是一个 **LLM 应用网关 / 模型路由中间件**，作为基础设施层部署在你的应用和各类大模型之间。它对外暴露标准的 OpenAI 兼容 API，对内根据请求内容智能选择模型，并提供语义缓存、限流、熔断等企业级能力。

任何使用 OpenAI SDK 的应用，只需把 `base_url` 改为本网关地址，即可零改造接入全部能力。

### 核心能力

**智能路由** -- 规则引擎对请求做多维评分（文本长度、对话轮数、代码块、技术关键词、推理关键词等），自动将请求路由到三个模型层级：

| 复杂度评分 | 层级 | 模型 | 适用场景 |
|:---:|:---:|:---|:---|
| 0-3 | Tier 1 | deepseek-r1:1.5b | 简单问答、短对话、日常闲聊 |
| 4-7 | Tier 2 | qwen3:4b | 代码分析、中等长度解释、多轮对话 |
| 8-16 | Tier 3 | DeepSeek Cloud API | 复杂推理、架构设计、长文本分析 |

**语义缓存** -- 基于 nomic-embed-text 向量 + ChromaDB 的语义相似度检索。相似问题直接返回缓存结果（余弦相似度 >= 0.92），实测可将重复查询的响应时间从 15 秒降至 0.3 秒，提速约 49 倍。

**限流与熔断** -- Redis Sorted Set 实现真滑动窗口限流（分钟级 + 小时级双窗口），每个模型独立维护三态熔断器（CLOSED / OPEN / HALF_OPEN），模型故障时自动 fallback 到备选模型。

**API Key 认证** -- Bearer Token 或 Query Parameter 两种方式传入，支持多 Key 配置。

### 架构总览

```
客户端 (OpenAI SDK / curl / 任意应用)
            |
            v
  +---- LLM Gateway ----+
  |                      |
  |  Auth (API Key)      |
  |  Rate Limiter (Redis)|
  |  Semantic Cache      |------> ChromaDB (本地持久化)
  |  Complexity Router   |
  |  Circuit Breaker     |------> Redis (状态共享)
  |  Provider Adapter    |
  |                      |
  +----------------------+
       |        |        |
       v        v        v
   Ollama    Ollama   DeepSeek
  (1.5b)     (4b)     (Cloud)
```

### 技术栈

FastAPI + httpx（异步 HTTP）+ Redis（限流 / 熔断状态）+ ChromaDB（语义缓存向量库）+ Ollama（本地模型推理）+ DeepSeek API（云端大模型）

---

## 环境配置

### 前置依赖

在开始之前，确保以下软件已安装：

| 软件 | 版本要求 | 用途 |
|:---|:---|:---|
| Python | >= 3.10 | 运行网关 |
| Ollama | 最新版 | 本地模型推理 |
| Redis | >= 6.0 | 限流 / 熔断（可选，不可用时静默降级） |

### 下载 Ollama 模型

网关默认使用以下模型，需要预先通过 Ollama 下载：

```bash
# 轻量模型 (Tier 1) -- 简单问答
ollama pull deepseek-r1:1.5b

# 中等模型 (Tier 2) -- 代码分析、多轮对话
ollama pull qwen3:4b

# 视觉模型 -- 图片理解（可选）
ollama pull qwen3-vl:4b

# Embedding 模型 -- 语义缓存
ollama pull nomic-embed-text
```

### Python 环境

```bash
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 配置文件

复制示例配置文件并根据需要修改：

```bash
cp .env.example .env
```

`.env` 文件各字段说明：

```ini
# ---- Ollama 本地模型 ----
OLLAMA_BASE_URL=http://localhost:11434     # Ollama 服务地址
OLLAMA_MODEL_LIGHT=deepseek-r1:1.5b        # Tier 1 轻量模型
OLLAMA_MODEL_MEDIUM=qwen3:4b               # Tier 2 中等模型
OLLAMA_MODEL_VISION=qwen3-vl:4b            # 视觉模型
EMBEDDING_MODEL=nomic-embed-text           # Embedding 模型
OLLAMA_REQUEST_TIMEOUT=180                 # 请求超时(秒)

# ---- DeepSeek 云端 API ----
DEEPSEEK_API_KEY=sk-xxxx                   # DeepSeek API Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat               # Tier 3 云端模型

# ---- Redis ----
REDIS_URL=redis://localhost:6379/0         # Redis 地址(不可用时自动降级)
RATE_LIMIT_RPM=60                          # 每分钟请求上限
RATE_LIMIT_RPH=1000                        # 每小时请求上限

# ---- 语义缓存 ----
CACHE_SIMILARITY_THRESHOLD=0.92            # 缓存命中阈值(越高越严格)
CACHE_TTL_SECONDS=3600                     # 缓存过期时间(秒)
CACHE_MAX_SIZE=10000                       # 缓存条目上限

# ---- 熔断器 ----
CB_FAILURE_THRESHOLD=5                     # 60秒内失败次数阈值
CB_RECOVERY_TIMEOUT=30                     # 熔断恢复探测间隔(秒)
CB_HALF_OPEN_MAX_CALLS=2                   # 半开状态成功次数要求

# ---- 网关 ----
GATEWAY_PORT=8000                          # 网关端口
API_KEYS=key-001,key-002                   # 允许的 API Key(逗号分隔)
```

---

## 启动教程

### 启动网关

```bash
# 确保 Ollama 正在运行
ollama serve    # 如果 Ollama 未作为后台服务运行

# 启动网关
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

启动成功后会看到：

```
INFO  | LLM Gateway Starting
INFO  | Ollama:  http://localhost:11434
INFO  | Models:  deepseek-r1:1.5b / qwen3:4b / deepseek-chat
INFO  | Ollama connected. Available: ['deepseek-r1:1.5b', 'qwen3:4b', ...]
```

### 健康检查

```bash
curl http://localhost:8000/health
```

返回：

```json
{"status": "ok", "ollama": "connected", "gateway": "running"}
```

---

## 使用教程

### 方式一：curl 直接调用

```bash
# 非流式请求 -- 简单问题自动路由到 Tier 1
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer key-001" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "你好"}]
  }'
```

响应中会包含 `gateway` 扩展字段，展示路由决策详情：

```json
{
  "id": "gw-abc123",
  "model": "deepseek-r1:1.5b",
  "choices": [{"message": {"role": "assistant", "content": "你好！有什么..."}}],
  "gateway": {
    "routed_model": "deepseek-r1:1.5b",
    "complexity_score": 0,
    "tier": 1,
    "cache_hit": false,
    "latency_ms": 520
  }
}
```

```bash
# 流式请求
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer key-001" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "解释一下什么是微服务架构"}],
    "stream": true
  }'
```

```bash
# 指定具体模型（跳过自动路由）
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer key-001" \
  -d '{
    "model": "qwen3:4b",
    "messages": [{"role": "user", "content": "写一段 Python 快排"}]
  }'
```

### 方式二：OpenAI Python SDK（推荐）

网关完全兼容 OpenAI API 格式，可以直接作为 OpenAI SDK 的后端：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="key-001",        # 对应 .env 中配置的 API_KEYS
)

# 非流式
response = client.chat.completions.create(
    model="auto",             # "auto" = 自动路由
    messages=[
        {"role": "system", "content": "你是一个技术专家"},
        {"role": "user", "content": "微服务和单体架构各有什么优缺点？"},
    ],
)
print(response.choices[0].message.content)
print(f"路由到: {response.model}")  # 网关自动选择了合适的模型

# 流式
stream = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "用 Python 实现一个 LRU 缓存"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### 方式三：接入已有项目

如果你的项目已经在用 OpenAI SDK 或兼容接口，只需要改一行配置：

```python
# 原来的代码
client = OpenAI(api_key="sk-xxx", base_url="https://api.openai.com/v1")

# 改为网关地址，其余代码完全不动
client = OpenAI(api_key="key-001", base_url="http://localhost:8000/v1")
```

---

## API 端点一览

| 端点 | 方法 | 说明 |
|:---|:---:|:---|
| `/v1/chat/completions` | POST | 核心接口，OpenAI 兼容，支持 stream |
| `/v1/models` | GET | 列出所有可用模型及层级信息 |
| `/health` | GET | 健康检查（Ollama 连通性） |
| `/admin/stats` | GET | 使用统计（请求数、缓存命中率、层级分布） |
| `/admin/circuit-breakers` | GET | 各模型熔断器状态 |
| `/admin/cache/stats` | GET | 语义缓存条目统计 |
| `/admin/cache/clear` | POST | 清空语义缓存 |

---

## 项目结构

```
app/
  main.py              FastAPI 入口、lifespan、CORS、中间件注册
  config.py            pydantic-settings 配置管理

  schemas/
    chat.py            OpenAI 兼容的请求/响应数据模型
    models.py          模型列表数据模型

  providers/
    base.py            ModelProvider 协议定义
    ollama_provider.py Ollama 本地模型适配器（httpx 异步）
    deepseek_cloud.py  DeepSeek 云端 API 适配器

  router/
    complexity.py      规则引擎复杂度评分（7 个维度）
    model_tier.py      层级映射 + fallback 链 + 路由决策

  middleware/
    auth.py            API Key 认证中间件
    rate_limiter.py    Redis 滑动窗口限流器
    circuit_breaker.py 三态熔断器

  cache/
    embedding.py       nomic-embed-text 向量服务封装
    semantic_cache.py  ChromaDB 语义缓存（查询 + 存储）

  observability/
    logger.py          结构化日志配置

  routes/
    chat_completions.py POST /v1/chat/completions 核心路由
    models.py          GET /v1/models
    admin.py           Admin 端点（统计、缓存管理、熔断器状态）
```

---

## 常见问题

**Redis 没装能用吗？** 可以。限流器和熔断器在 Redis 不可用时会自动降级：限流器静默放行所有请求，熔断器退化为内存模式（单进程有效）。语义缓存不依赖 Redis。

**模型路由可以手动覆盖吗？** 可以。在请求的 `model` 字段填入具体模型名（如 `"qwen3:4b"`）即可跳过自动路由。也可以传 `"auto"` 使用自动路由。

**语义缓存的阈值怎么调？** `.env` 中的 `CACHE_SIMILARITY_THRESHOLD` 控制缓存命中的严格程度（0-1）。默认 0.92 表示语义非常相似才命中。如果缓存命中率太低可以适当降低（如 0.88），如果频繁误命中可以提高（如 0.95）。

**DeepSeek Cloud 没配 API Key 会怎样？** Tier 3 会 fallback 到 Tier 2 的本地模型，不会报错。只有 Ollama 也连不上时才会返回 503。
