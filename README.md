# LangChain 培训教程

面向**有丰富开发经验、但从未接触过大模型开发**的软件工程师，11 章 Notebook 带你从零掌握基于 LangChain 的应用开发方法。

---

## 这份教程的定位

你已经是资深工程师。你不需要被科普「什么是变量」，你需要的是：

- LLM 开发与传统开发**根本差异**在哪，哪些经验可以复用、哪些必须放弃
- LangChain 1.x 的**正确写法**（网上大量中文教程仍是已废弃的 0.x API）
- 每个 API 背后的**设计意图**，而不只是用法
- 生产环境真正会遇到的坑：成本失控、检索失效、Agent 绕圈、评估体系

因此本教程的特点是：**讲原理、给判断标准、标出安全红线**，而不是罗列 API。

---

## 学习路径

| 章节 | 主题 | 你会掌握 |
|---|---|---|
| [第 0 章](notebooks/00_环境准备与第一次调用.ipynb) | 环境准备与第一次调用 | LLM 心智模型、LangChain 定位、跑通链路 |
| [第 1 章](notebooks/01_消息体系与三种调用姿态.ipynb) | 消息体系与三种调用姿态 | 消息角色、invoke/stream/batch、结构化输出 |
| [第 2 章](notebooks/02_提示词模板与LCEL.ipynb) | 提示词模板与 LCEL | 模板化、Few-shot、管道组合、可测试性 |
| [第 3 章](notebooks/03_工具调用.ipynb) | 工具调用 | **模型只提议、执行权在你**、完整调用循环 |
| [第 4 章](notebooks/04_Agent核心.ipynb) | Agent 核心 | `create_agent`、ReAct、选型判断标准 |
| [第 5 章](notebooks/05_中间件.ipynb) | 中间件 | AOP 式装配、审批门、脱敏、成本记账 |
| [第 6 章](notebooks/06_记忆与状态.ipynb) | 记忆与状态 | checkpointer、会话隔离、上下文裁剪 |
| [第 7 章](notebooks/07_RAG检索增强.ipynb) | RAG 检索增强 | 完整链路、切分策略、**先查检索再查生成** |
| [第 8 章](notebooks/08_流式输出与可观测性.ipynb) | 流式输出与可观测性 | 三种流模式、追踪体系、调试方法论 |
| [第 9 章](notebooks/09_综合实战.ipynb) | 综合实战 | 把 8 章知识组装成完整应用 |
| [第 10 章](notebooks/10_从Demo到生产.ipynb) | 从 Demo 到生产 | 评估体系、降级策略、成本护栏、上线清单 |

**建议节奏**：第 0~2 章一天，第 3~5 章一天，第 6~8 章一天，第 9~10 章一天。**务必动手运行**——只看不跑，收获会减少一半以上。

---

## 快速开始 · 方式一：Docker（推荐）

学员端不需要安装 Python，也不需要配置镜像源，只需装好 Docker。

```bash
# 1. 准备密钥（可选：不配置也能启动，只是无法调用模型）
cp .env.example .env
#    编辑 .env，填入 DEEPSEEK_API_KEY=sk-xxxx

# 2. 构建并启动
docker compose up --build

# 3. 浏览器打开
#    http://localhost:8888/lab
```

**没有 `.env` 也能正常启动**——此时教程内容可以正常阅读，只是模型调用不可用。这是刻意设计的：让「先看看教程长什么样」不被密钥卡住。

> 详细说明（镜像构成、密钥注入、持久化、安全加固、讲师工作流）见下方 [Docker 部署](#docker-部署) 章节。

---

## 快速开始 · 方式二：本地 Python

### 1. 环境要求

- Python ≥ 3.10（本教程在 3.13 上验证通过）
- 一个可用的模型 API Key（教程默认使用 DeepSeek）

### 2. 安装依赖

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

# 国内网络请务必使用镜像源（详见下方说明）
pip install -r requirements.txt -i https://mirrors.cloud.tencent.com/pypi/simple
```

> 🚀 **强烈建议：先换镜像源再装。**
> 从 pypi.org 直连安装本教程的全量依赖树（40+ 个包，含 LangGraph 与 Jupyter）在国内网络下常需 **10 分钟以上**且容易中途超时；
> 切换到腾讯云镜像后实测可降到 **秒级**。一次性配置（Windows 为 `%APPDATA%\pip\pip.ini`）：
>
> ```ini
> [global]
> index-url = https://mirrors.cloud.tencent.com/pypi/simple
> trusted-host = mirrors.cloud.tencent.com
> timeout = 60
> ```

> ⚠️ **Windows 用户请务必安装 `tzdata`**（已包含在 requirements.txt 中）。
> Windows 系统不自带 IANA 时区数据库，`zoneinfo.ZoneInfo("Asia/Shanghai")` 会抛
> `ZoneInfoNotFoundError`。这是第 3 章时间工具的运行前提。
>
> 另：`numpy` 也是必需的——第 7 章的 `InMemoryVectorStore` 用它计算余弦相似度，
> 缺失时报 `ImportError: cosine_similarity requires numpy`。

### 3. 配置密钥

```bash
cp .env.example .env
```

编辑 `.env`，填入你的 Key：

```bash
DEEPSEEK_API_KEY=sk-your-key-here
```

> 申请地址：https://platform.deepseek.com/
> 如果你使用其他供应商（OpenAI、内网网关等），参见第 1 章「一行切换模型」。

### 4. 自检

```bash
python examples/00_env_check.py
```

看到三项均通过即可开始学习。

### 5. 打开 Notebook

```bash
jupyter lab notebooks/
# 或用 VS Code / PyCharm 直接打开 notebooks/ 下的 .ipynb
```

---

## 目录结构

```text
langchain_guid/
├── notebooks/                  # ★ 教程正文（11 个 Notebook，按顺序学习）
├── docs/src/                   # Notebook 的 Markdown 源文件
├── common/                     # 跨章节复用的代码
│   ├── model.py                #   模型初始化（切换供应商的唯一入口）
│   ├── tools.py                #   演示工具集（时间/订单/用户/高危操作）
│   ├── rag.py                  #   RAG 组件（向量化、检索器、检索工具）
│   └── assistant.py            #   完整助手装配（第 9 章的产物）
├── data/
│   └── 知识库_星海数据平台.md   # RAG 章节的演示语料
├── examples/
│   └── 00_env_check.py         # 环境自检脚本
├── tools/
│   ├── build_notebooks.py      # Notebook 构建（Markdown → ipynb）
│   └── run_notebooks.py        # Notebook 执行 + 真实输出回填
├── docker/
│   └── entrypoint.sh           # 容器入口（启动自检 + 子命令分发）
├── Dockerfile                  # 运行镜像定义
├── docker-compose.yml          # 默认编排（零挂载，行为最可复现）
├── docker-compose.dev.yml      # 开发覆盖（挂载项目目录，改文件即时生效）
├── .dockerignore               # 构建上下文排除（含 .env 防泄漏）
├── .gitattributes              # 统一换行符（保证 shell 脚本在容器内可执行）
├── requirements.txt
├── .env.example                # 密钥模板
└── .gitignore                  # 已排除 .env
```

---

## Docker 部署

### 为什么值得用容器

本地安装需要 Python 环境加 40 余个依赖包；在学员机器上「把环境装对」往往比讲清楚知识点更耗时。镜像把环境整体固化下来：

| 收益 | 具体说明 |
|---|---|
| 零环境配置 | 学员只需 Docker，无需装 Python、无需配镜像源 |
| 环境一致性 | 所有人跑的是同一套依赖版本，「在我这能跑」不再成立 |
| 离线分发 | 在联网机器 `docker save` 出 tar 包，可直接拷进内网 `docker load` |
| 隔离性 | 不污染学员本机的 Python 环境 |

### 镜像构成

| 层次 | 内容 | 设计考量 |
|---|---|---|
| 基础镜像 | `python:3.13-slim` | 与教程验证环境同版本；slim 控制体积 |
| 系统层 | `tzdata`（IANA 时区库） | slim 不带时区数据，缺失会导致时间类示例异常 |
| 依赖层 | `requirements.txt` 全量 | 独立分层，改代码时命中缓存不重装 |
| 代码层 | `notebooks/ docs/ common/ data/ tools/` | 快照式内置，保证「镜像即完整教程」 |
| 入口层 | `/usr/local/bin/entrypoint.sh` | 放系统路径，避免被开发模式的挂载遮蔽 |
| 运行用户 | `appuser`（UID/GID 1000） | 非 root，避免以 root 身份写宿主机挂载目录 |
| 环境变量 | `TZ=Asia/Shanghai`、UTF-8 locale、`PYTHONUNBUFFERED=1` | 时区正确、中文不乱码、日志实时输出 |
| 健康检查 | 请求 `/api` 判断存活 | 用 Python 实现，不为一个探针引入 curl |

镜像内已固化腾讯云 pip 源以加速构建。海外构建可覆盖：

```bash
docker compose build --build-arg PIP_INDEX_URL=https://pypi.org/simple
```

### 命令速查

| 目的 | 命令 |
|---|---|
| 构建并后台启动 | `docker compose up --build -d` |
| 查看启动日志 | `docker compose logs -f` |
| 停止并删除容器 | `docker compose down` |
| 进入容器 | `docker compose exec tutorial bash` |
| 执行全部 Notebook（讲师回归） | `docker compose run --rm tutorial run` |
| 由 Markdown 重建 Notebook | `docker compose run --rm tutorial build` |
| 跑环境自检 | `docker compose run --rm tutorial python examples/00_env_check.py` |
| 完全重建（依赖变更后） | `docker compose build --no-cache` |
| 导出镜像供离线分发 | `docker save langchain-tutorial:latest -o tutorial.tar` |
| 离线导入 | `docker load -i tutorial.tar` |
| 换端口启动（8888 被占用时） | `JUPYTER_PORT=8890 docker compose up -d` |

容器也支持直接透传任意命令，无需进入 shell：

```bash
docker compose run --rm tutorial jupyter lab --version
docker compose run --rm tutorial run 07          # 只回归第 7 章
```

### 密钥注入

密钥**永远不会进入镜像**（`.dockerignore` 已排除 `.env`，运行时也不做 COPY）。三种注入方式任选：

```bash
# 方式 1：compose 自动读取项目根目录的 .env（最省事）
cp .env.example .env && vi .env
docker compose up

# 方式 2：用独立的密钥文件（适合多环境切换）
docker run --rm -p 8888:8888 --env-file .env.production langchain-tutorial

# 方式 3：直接给环境变量（适合 CI，不落地文件）
docker run --rm -p 8888:8888 -e DEEPSEEK_API_KEY=sk-xxxx langchain-tutorial
```

**优先级**：已存在的环境变量 > `.env` 文件内容。这是 Notebook 引导单元刻意采用 `load_dotenv(..., override=False)` 的结果，保证外部注入的密钥不会被仓库里的 `.env` 覆盖。

**换模型不需要重新构建镜像**：

```bash
LC_MODEL=deepseek:deepseek-v4-pro docker compose up -d
```

### 卷与持久化

默认配置**不挂载任何目录**：镜像内即为完整快照，容器可随时删除重建，行为最可复现——这适合「验证镜像内容是否真的能跑」和分发给学员。

需要在宿主机直接改教程内容、并让执行输出落回宿主机时，使用开发配置：

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up
```

它会整体挂载项目目录到 `/app`，于是：

- 宿主机改 `docs/src/*.md` 或 `common/*.py`，容器内立即可见
- 容器内执行 Notebook 的真实输出，直接写回宿主机 `notebooks/`
- 第 6 章的 `checkpoints.db` 落在项目根，与本地运行行为一致

> ⚠️ 挂载会**遮蔽**镜像内的 `/app`，此后运行的代码以宿主机为准。因此**不要用开发模式验证「镜像交付内容是否正确」**——那必须用默认配置。入口脚本刻意放在 `/usr/local/bin`（不在挂载范围内），以保证这套容器基础设施始终来自镜像。

关于第 6 章生成的 `checkpoints.db`（SQLite 检查点库），其容器内位置取决于运行方式：

| 运行方式 | 文件位置 |
|---|---|
| `docker compose run --rm tutorial run` | `/app/checkpoints.db`（执行器以项目根为工作目录） |
| 在 JupyterLab 中手动运行第 6 章 | `/app/notebooks/checkpoints.db`（内核以 Notebook 所在目录为工作目录） |

默认配置下它随容器销毁——这通常正是期望行为（每次从干净状态开始，多轮对话示例的输出才可复现）。需要保留时用开发模式即可，文件会自然落到宿主机项目目录，与本地运行完全一致。

### 安全须知

出于教学便利，容器**默认关闭访问鉴权**（日志中会明确提示 `All authentication is disabled`），以便学员打开浏览器即用。这带来一个必须明确的边界：

> **默认配置仅适用于本机或受信内网。不要直接暴露到公网。**

上线到共享环境前，至少做以下三件事：

```bash
# 1. 启用访问令牌
JUPYTER_TOKEN=$(openssl rand -hex 16) docker compose up -d
#    然后浏览器访问时用该 token 登录

# 2. 端口只监听本机（把 compose 的 ports 改成）
#    - "127.0.0.1:8888:8888"

# 3. 如需给他人访问，放在反向代理（Nginx / Traefik）之后并启用 HTTPS
```

另外：JupyterLab 内置终端与文件浏览器，能执行任意代码——把它当作「有 shell 权限的服务」对待，而不是静态文档站。

### 讲师工作流：在容器里做回归

教程要求「11/11 全部通过」。用容器执行可以完全避开本机环境差异：

```bash
# 一次跑完全部章节，并把真实输出写回宿主机 notebooks/
docker compose -f docker-compose.yml -f docker-compose.dev.yml \
  run --rm tutorial run

# 只跑改动过的章节
docker compose -f docker-compose.yml -f docker-compose.dev.yml \
  run --rm tutorial run 03 05

# 改完 Markdown 源文件后重建，再回归（注意：重建会清空旧输出）
docker compose -f docker-compose.yml -f docker-compose.dev.yml \
  run --rm tutorial build
```

> 回归需要真实调用模型，因此 `DEEPSEEK_API_KEY` 必须可用。
> 也可用 `NB_TIMEOUT=420` 放宽单单元超时（默认 300 秒）。

### Docker 常见问题

| 现象 | 原因与解决 |
|---|---|
| `http://localhost:8888` 打不开 | 先用 `docker compose logs -f` 看服务是否就绪；健康检查转 `healthy` 约需 10~40 秒 |
| 端口 8888 被占用 | `JUPYTER_PORT=8890 docker compose up -d` |
| 构建卡在 `pip install` | 网络问题。国内默认走腾讯源；若在海外，用 `--build-arg PIP_INDEX_URL=https://pypi.org/simple` |
| 容器启动后提示未检测到 API Key | 密钥未注入。确认 `.env` 在**项目根目录**（与 `docker-compose.yml` 同级），且等号两侧无空格 |
| 改了 `docs/src/*.md` 但容器里没变化 | 默认配置不挂载。改用 `-f docker-compose.dev.yml` 组合启动 |
| 挂载目录无写权限（Linux） | 容器内 UID 为 1000。用 `sudo chown -R 1000:1000 .` 或构建时 `--build-arg APP_UID=$(id -u)` |
| Notebook 报 `No module named 'common'` | 引导单元会自动定位项目根。若自定义了 `ServerApp.root_dir` 请确保包含 `notebooks/` 与 `common/` |
| 容器内时间不对 | 镜像已设 `TZ=Asia/Shanghai`。如需覆盖，改 compose 的 `TZ` 环境变量 |
| `exec format error`（Apple 芯片） | 为跨架构架构构建。加 `--platform linux/amd64`，或用 buildx 构建多架构镜像 |
| 想彻底重来 | `docker compose down -v --rmi local && docker compose up --build` |

---

## 关于课程设计的三点说明

**1. 为什么用 DeepSeek 作为默认模型？**

中文能力强、价格低、接口兼容 OpenAI 协议，且国内网络可直接访问。教程中所有代码都通过 `init_chat_model` 初始化，**切换供应商只需改一个字符串**。

默认模型为 **`deepseek-flash`**（DeepSeek-V4.1-Flash）。有一点需要提前知道：它**默认运行在思考模式**下，而思考模式与强制函数调用（`with_structured_output` / `create_agent(response_format=...)`）不兼容，会报 `400 Thinking mode does not support this tool_choice`。因此教程统一通过 `extra_body={"thinking": {"type": "disabled"}}` 关闭思考模式，这个差异已收敛在 `common/model.py` 的 `get_model()` 中。详见第 0 章。

**2. 为什么 RAG 章节自己实现了一个向量化类？**

真正调用 embedding API 或本地部署模型会引入额外密钥或数百 MB 的模型下载，破坏「开箱即跑」的体验。教程中的 `CharNgramEmbeddings` 是零依赖的离线实现，**它的主要教学价值在于展示 Embeddings 接口只需要两个方法**。生产环境的替换方案在章节中有完整说明。

**3. 演示数据都是虚构的**

`common/tools.py` 中的订单、用户数据，以及 `data/` 中的知识库文档，都是为了教学虚构的。它们不需要任何外部服务，保证教程完全离线可运行。

---

## 常见问题

| 问题 | 原因与解决 |
|---|---|
| `ImportError: cannot import name 'LLMChain'` | 抄了 0.x 老教程。本教程基于 1.x，旧 API 已移出主包 |
| `UnicodeEncodeError: 'gbk'` | Windows 控制台编码问题。Notebook 首个单元已统一处理 |
| `AuthenticationError` | 检查 `.env` 是否被正确加载，等号两侧不要有空格 |
| `APIConnectionError` | 网络不通。公司内网需要配置代理或走内网网关 + `base_url` |
| 回答不完整、突然断句 | `max_tokens` 设小了，检查 `finish_reason` 是否为 `length` |
| Notebook 找不到 `common` 模块 | 首个单元按「项目标志文件」自动定位根目录（不依赖 `.env` 是否存在） |
| `pip install` 极慢或超时 | 未使用镜像源。见「安装依赖」一节，换腾讯云源 |
| `ZoneInfoNotFoundError` | Windows 缺 IANA 时区库，`pip install tzdata` |
| `No module named 'langgraph.checkpoint.sqlite'` | 第 6 章持久化示例缺依赖，`pip install langgraph-checkpoint-sqlite` |
| 中间件里 token 用量恒为 `None` | `ModelResponse` 无 `usage_metadata`，需遍历 `.result` 取 `AIMessage`（详见第 5 章） |
| `ValueError: Function must have a docstring` | `@tool` 在**定义时**即校验 docstring，反例函数也要写 |
| `400 Thinking mode does not support this tool_choice` | `deepseek-flash` 默认开启思考模式，与强制函数调用冲突。加 `extra_body={"thinking": {"type": "disabled"}}` |
| 模型回复为空字符串但不报错 | 思考模式下 `max_tokens` 被 `reasoning_tokens` 耗尽。关闭思考模式，或把 `max_tokens` 提到 1000 以上 |
| `Completions.create() got an unexpected keyword argument 'thinking'` | 思考开关必须经 `extra_body` 传，不能放进 `model_kwargs` |
| `/usr/bin/env: 'bash\r': No such file or directory` | `entrypoint.sh` 被存成了 CRLF。镜像构建时已用 `sed` 自动修正，若自建镜像请保留该步骤 |

---

## 维护说明

Notebook 由 Markdown 源文件生成，**请勿直接编辑 `.ipynb`**（会被覆盖）：

```bash
# 修改 docs/src/*.md 后重新构建
python tools/build_notebooks.py

# 只重建某一章
python tools/build_notebooks.py 07
```

这样做的好处是：教程内容以纯文本形式进行版本管理，diff 清晰，便于 Code Review。

### 全量回归验证

教程里的每段代码都经过实际执行验证。修改内容后应重新跑一遍回归：

```bash
# 重建全部 Notebook（会清空旧的执行结果）
python tools/build_notebooks.py

# 执行全部 Notebook，并把真实输出写回 .ipynb
python tools/run_notebooks.py --timeout 300

# 只跑指定章节
python tools/run_notebooks.py 03 05 --timeout 300
```

`run_notebooks.py` 会逐个报告通过情况，并汇总失败清单。**要求：11/11 全部通过。**
执行结果会就地写回 Notebook，因此学习者打开 `.ipynb` 时直接能看到真实运行输出，无需自己跑一遍即可对照阅读。

未安装本地 Python 环境时，改用容器执行（见 [讲师工作流](#讲师工作流在容器里做回归)）。

### 修改 Docker 相关文件时的注意事项

| 文件 | 改这里要留意什么 |
|---|---|
| `Dockerfile` | 依赖层在代码层之前，调整顺序会破坏构建缓存 |
| `docker/entrypoint.sh` | 必须保持 LF 换行。Windows 编辑器易存成 CRLF，Dockerfile 中的 `sed` 是兜底 |
| `.dockerignore` | 新增任何含密钥的文件都必须同步加进去 |
| `requirements.txt` | 变更后需 `docker compose build --no-cache` 才生效 |
| `docker-compose*.yml` | 默认配置与开发配置的差异只应是「是否挂载」 |
