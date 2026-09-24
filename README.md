# LangChain 培训教程

面向**有丰富开发经验、但从未接触过大模型开发**的软件工程师，14 章 Notebook 带你从零掌握基于 LangChain 的应用开发方法。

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
| [第 11 章](notebooks/11_LangGraph图编排.ipynb) | LangGraph 图编排 | 状态/节点/边、条件边、检查点与时间旅行、人在环 |
| [第 12 章](notebooks/12_多Agent协作.ipynb) | 多 Agent 协作 | 子 Agent 即工具、交接、主管调度、并行扇出、上下文边界 |
| [第 13 章](notebooks/13_补充_Microsoft_Agent_Framework.ipynb) | 补充：Microsoft Agent Framework 多人对话 | AutoGen/SK/MSAF 族谱、GroupChat/Handoff/Magentic、框架选型 |

**建议节奏**：第 0~2 章一天，第 3~5 章一天，第 6~8 章一天，第 9~10 章一天，第 11~12 章各半天，第 13 章半天。**务必动手运行**——只看不跑，收获会减少一半以上。

> 第 11、12 章是**进阶章**：前 10 章用 `create_agent` 完成工作，第 11 章打开它的封装直接操作底层的图，第 12 章在此之上处理多 Agent 的分工与上下文边界。如果你已经能用 Agent 解决业务问题，跳过这两章不影响其他章节的阅读；当你遇到「流程必须固定顺序」「需要在业务步骤中间停下等人审批」「需要把上下文切分开」这类需求时，再回来读它们。

> 第 13 章是**补充章**（可选）：用微软的 Agent Framework（AutoGen 的官方续作）再实现一遍多人对话，并与前 12 章的 LangGraph 写法做对照。它不引入新的必学概念，价值在于**打破框架绑定**——看清「多人对话」这件事里哪些是框架 API、哪些是通用设计。只在你有跨框架选型需求、或想验证自己对多 Agent 的理解是否依赖某个框架时阅读。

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
├── notebooks/                  # ★ 教程正文（14 个 Notebook，按顺序学习）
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
├── docker-compose.lan.yml      # 局域网覆盖（强制访问令牌，供他人用 IP 访问）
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
| 基础镜像 | `python:3.13-slim` | 与教程验证环境同版本；slim 控制体积；可用 `BASE_IMAGE` 参数换国内加速地址 |
| 系统层 | `tzdata`（IANA 时区库），apt 源**构建时自动换国内** | slim 不带时区数据，缺失会导致时间类示例异常；apt 换源是构建提速的关键一环 |
| 依赖层 | `requirements.txt` 全量 | 独立分层，改代码时命中缓存不重装 |
| 代码层 | `notebooks/ docs/ common/ data/ tools/` | 快照式内置，保证「镜像即完整教程」 |
| 入口层 | `/usr/local/bin/entrypoint.sh` | 放系统路径，避免被开发模式的挂载遮蔽 |
| 运行用户 | `appuser`（UID/GID 1000） | 非 root，避免以 root 身份写宿主机挂载目录 |
| 环境变量 | `TZ=Asia/Shanghai`、UTF-8 locale、`PYTHONUNBUFFERED=1` | 时区正确、中文不乱码、日志实时输出 |
| 健康检查 | 请求 `/api` 判断存活 | 用 Python 实现，不为一个探针引入 curl |

### 构建提速：三处国内镜像

国内网络下构建慢，通常卡在三个地方。本项目**三处都已默认指向国内**，一般无需任何配置：

| 耗时点 | 典型症状 | 本项目的处理 |
|---|---|---|
| 拉取基础镜像 | 卡在 `Pulling python:3.13-slim` 数分钟 | 需在 **Docker 引擎层**配置 registry 加速（见下），或用 `BASE_IMAGE` 参数临时替换 |
| `apt-get update` | 卡在 `Get:1 http://deb.debian.org/...` 数十秒后超时 | `Dockerfile` **自动把 apt 源换成国内镜像** |
| `pip install` | 卡在 `Downloading langchain-...` 十分钟以上 | 镜像内已固化**腾讯云 PyPI 源** |

#### 1. 基础镜像：配置 registry 加速器（推荐，一次配置长期有效）

在 Docker 引擎层加镜像加速地址。**Docker Desktop**：`Settings → Docker Engine`，把 `registry-mirrors` 加进 JSON 后 `Apply & Restart`；**Linux**：写入 `/etc/docker/daemon.json` 后 `systemctl restart docker`。

```json
{
  "registry-mirrors": [
    "https://docker.m.daocloud.io",
    "https://docker.1ms.run"
  ]
}
```

验证是否生效（应能在输出里看到 `Registry Mirrors`）：

```bash
docker info | grep -A 3 "Registry Mirrors"
```

> **地址实测说明（2026-09-18）**：上表两个地址的 `/v2/` 端点均返回规范的
> `401 + Bearer realm`，属**正常可用**响应。以下地址本次实测不可用，故未列入：
> `hub-mirror.c.163.com`、`mirror.baidubce.com`（连接失败）、
> `mirror.ccs.tencentyun.com`（仅腾讯云 VPC 内网可达）、
> `docker.nju.edu.cn`（返回 403，可能因探测出口在境外）。
> 探测经代理出口完成，**你在自己网络下的结果可能不同**，以 `docker info` 为准。
> 阿里云用户也可在容器镜像控制台生成专属加速地址 `https://<你的ID>.mirror.aliyuncs.com`。

不想改引擎配置时，可以只对本次构建替换基础镜像：

```bash
docker compose build --build-arg BASE_IMAGE=docker.m.daocloud.io/library/python:3.13-slim
# 或（compose 已把该参数接到环境变量）
BASE_IMAGE=docker.m.daocloud.io/library/python:3.13-slim docker compose build
```

#### 2. apt 源：Dockerfile 已自动替换

`Dockerfile` 在 `apt-get update` 之前把源文件里的主机名换成国内镜像，**只替换主机名，保留原有 scheme 与路径**，因此同时兼容两种格式，不需要关心基础镜像是 Debian 12 还是 13：

| 基础镜像 | 源文件 | 格式 |
|---|---|---|
| Debian 12 bookworm | `/etc/apt/sources.list` | 单行式 |
| Debian 13 trixie | `/etc/apt/sources.list.d/debian.sources` | deb822 块式 |

主源与安全源一并替换（`deb.debian.org` → 镜像站，`security.debian.org` → 镜像站）。已验证腾讯云镜像站同时提供 `/debian` 与 `/debian-security` 两个路径，`trixie` 与 `bookworm` 的 Release 元数据均真实可用。

可换用其他镜像站（填主机名即可）：

```bash
APT_MIRROR=mirrors.aliyun.com docker compose build
APT_MIRROR=mirrors.tuna.tsinghua.edu.cn docker compose build
```

海外构建想还原官方源，把 `APT_MIRROR` 置空即可：

```bash
APT_MIRROR= PIP_INDEX_URL=https://pypi.org/simple docker compose build
```

构建日志中会打印替换后的实际源地址，便于确认：

```text
#5 [3/9] RUN set -eux; ... 
#5 0.123 URIs: http://mirrors.cloud.tencent.com/debian
#5 0.123 URIs: http://mirrors.cloud.tencent.com/debian-security
```

> 另：apt 索引下载已加 `Acquire::Retries=3`，偶发抖动会自动重试，避免整段构建白跑。

#### 3. pip 源

镜像内已通过 `PIP_INDEX_URL` 环境变量固化腾讯云源，海外构建可覆盖：

```bash
docker compose build --build-arg PIP_INDEX_URL=https://pypi.org/simple
```

#### 可选进阶：用 BuildKit 缓存挂载进一步加速重复构建

上面三处解决的是「首次构建慢」。如果你会频繁改动 `requirements.txt` 或 Dockerfile，可再加缓存挂载，让 apt 索引与 pip wheel 跨构建复用（需要 BuildKit，Docker 23+ / Docker Desktop 与 compose v2 默认开启）：

```dockerfile
# apt 层：注意有缓存挂载后就不要再 rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends tzdata

# pip 层：需同时覆盖 PIP_NO_CACHE_DIR=1
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    PIP_NO_CACHE_DIR=0 python -m pip install -r requirements.txt
```

本项目默认**未启用**此方案，以保持对传统构建器（旧版 Docker）的兼容。

### 命令速查

| 目的 | 命令 |
|---|---|
| 构建并后台启动 | `docker compose up --build -d` |
| 局域网访问（强制令牌） | `docker compose -f docker-compose.yml -f docker-compose.lan.yml up -d` |
| 仅本机可访问 | `HOST_BIND=127.0.0.1 docker compose up -d` |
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
| 换 apt 源构建（默认腾讯云） | `APT_MIRROR=mirrors.aliyun.com docker compose build` |
| 基础镜像走国内加速地址 | `BASE_IMAGE=docker.m.daocloud.io/library/python:3.13-slim docker compose build` |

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

### 局域网访问：让其他人用 IP 直接打开

先说一个容易误判的前提：**默认配置已经在所有网卡上监听**。`docker-compose.yml` 的端口写法是 `"${HOST_BIND:-0.0.0.0}:${JUPYTER_PORT:-8888}:8888"`，默认解析为 `0.0.0.0:8888:8888`；容器内 JupyterLab 也以 `--ip=0.0.0.0 --ServerApp.allow_origin=*` 启动。

也就是说，「别人能不能访问」的分水岭**不在绑定地址**，而在另外三件事：

| 前提 | 默认状态 | 需要做什么 |
|---|---|---|
| 宿主防火墙放行入站 8888 | Linux **默认放行**（Docker 绕过 ufw/firewalld）；Windows 取决于 Docker Desktop 写入的规则 | 按需加/收规则（见下） |
| 访问鉴权 | **免密**（以 `--IdentityProvider.token=` 启动） | 必须设 `JUPYTER_TOKEN` |
| 传输加密 | 无（明文 HTTP） | 对外提供时加反向代理 + HTTPS |

> ⚠️ **免密 + 全接口暴露 = 把 shell 权限交给整个网段。** JupyterLab 自带终端与文件浏览器，访问者可在容器内执行任意命令，并读写容器可达的一切资源。这不是「多几个人看教程」，而是「多几个人拿到一台机器」。

#### 做法：叠加 lan 覆盖配置

仓库提供的 `docker-compose.lan.yml` 做两件事：**强制要求 `JUPYTER_TOKEN`**（缺失则启动即报错），以及给容器名开一个变量以便同机部署多份。

```bash
# 1. 生成令牌并写入 .env
python -c "import secrets;print('JUPYTER_TOKEN='+secrets.token_hex(16))" >> .env

# 2. 启动（若 .env 中没有 JUPYTER_TOKEN，compose 会直接报错退出——这是刻意设计）
docker compose -f docker-compose.yml -f docker-compose.lan.yml up -d

# 3. 取宿主 IP 后告知使用者
#    Windows: ipconfig      Linux: ip -4 addr
#    浏览器打开 http://<宿主IP>:8888/lab?token=<令牌>
```

只对内网某块网卡开放（多网卡宿主）：

```bash
HOST_BIND=192.168.1.100 docker compose \
  -f docker-compose.yml -f docker-compose.lan.yml up -d
```

同一宿主给多人各开一份（各自独立的内核环境与 `checkpoints.db`）：

```bash
INSTANCE_NAME=lc-zhangsan JUPYTER_PORT=8891 docker compose \
  -f docker-compose.yml -f docker-compose.lan.yml up -d
```

> 实现细节：Compose 合并多文件时，**序列是追加而非替换**。若在覆盖文件里重写 `ports`，会得到两条映射而报端口冲突，因此绑定网卡的能力被做进了默认配置的 `HOST_BIND` 变量。`docker-compose.lan.yml` 只覆盖标量与映射——这两类才真正「覆盖生效」。

#### 宿主防火墙

两个平台的机制**完全不同**，不要套用同一套心智模型：

- **Linux**：Docker 自己往 iptables 写 NAT 与 FORWARD 规则，`ufw` / `firewalld` 的规则**拦不住已发布的端口**。所以「默认就是通的」——真正需要动手的是**收紧**，且必须用 `DOCKER-USER` 链。
- **Windows / macOS（Docker Desktop）**：端口由宿主上的 Docker 进程监听，**受宿主防火墙管辖**。Windows 上若从别的机器连不上，加一条入站规则即可；注意 `-Profile` 用 `Private`，不要对公共网络开放。

```powershell
# Windows（管理员 PowerShell）—— 只对「专用网络」放行
New-NetFirewallRule -DisplayName "JupyterLab 8888" -Direction Inbound `
  -Protocol TCP -LocalPort 8888 -Action Allow -Profile Private
```

```bash
# Linux —— 只允许内网网段访问 8888，其余丢弃（ufw/firewalld 无法替代这一条）
sudo iptables -I DOCKER-USER -p tcp --dport 8888 ! -s 192.168.1.0/24 -j DROP

# 重启后仍生效（Debian/Ubuntu）
sudo apt-get install -y iptables-persistent && sudo netfilter-persistent save
```

> 规则细节：流量到达 `DOCKER-USER` 链时 DNAT 已完成，因此这里的 `--dport` 匹配的是**容器端口**——本教程宿主端口与容器端口同为 8888；若用 `JUPYTER_PORT` 改了宿主端口，此处**仍写 8888**。另外该规则只匹配入站新建连接（回程包的 dport 是随机端口），无需额外放行 `ESTABLISHED`。

#### 反向代理与 HTTPS

要挂域名或对不可信网络提供访问时，用 Caddy 两行即可（自动签发证书）：

```caddyfile
tutorial.example.com {
    reverse_proxy 127.0.0.1:8888
    basicauth {
        student $2a$14$<bcrypt 哈希>
    }
}
```

三个必须处理的点：

| 要点 | 原因 |
|---|---|
| 反代必须转发 `Upgrade` / `Connection` 头 | 单元执行、内核状态、终端全走 WebSocket；不转发只能看到界面，点运行无反应 |
| `proxy_read_timeout` 提到 300s 以上 | 单次模型调用可能超过默认 60s，反代会返回 504 |
| 挂子路径需设 `--ServerApp.base_url` | 否则前端静态资源路径全错，页面白屏 |

#### 局域网访问常见故障

| 现象 | 原因与解决 |
|---|---|
| 本机能开、别人打不开 | Windows：宿主防火墙未放行入站 8888；或 `HOST_BIND` 绑到了对方不可达的网卡；或两台机器不在同一网段（公司网络常做终端隔离） |
| 有界面但代码跑不动、内核一直 connecting | 反向代理未转发 WebSocket |
| 提示需要 token 但不知是哪个 | 令牌就是 `.env` 里的 `JUPYTER_TOKEN`；也可在 `docker compose logs` 里核对启动参数 |
| 换网络后 IP 变了，服务连不上 | `HOST_BIND` 写死了网卡 IP，DHCP 换址后映射失效。改静态 IP，或回到 `0.0.0.0` 配合防火墙白名单 |
| 多人同跑一个容器，变量互相污染 | 一个容器只有一个内核环境。用 `INSTANCE_NAME` + `JUPYTER_PORT` 各开一份 |

### 安全须知

出于教学便利，容器**默认关闭访问鉴权**（日志中会明确提示 `All authentication is disabled`），以便学员打开浏览器即用。这带来一个必须明确的边界：

> **默认配置仅适用于本机或受信内网。不要直接暴露到公网。**

上线到共享环境前，至少做以下三件事：

```bash
# 1. 启用访问令牌（Windows 无 openssl 时改用：
#    python -c "import secrets;print(secrets.token_hex(16))"）
JUPYTER_TOKEN=$(openssl rand -hex 16) docker compose up -d
#    然后浏览器访问时用该 token 登录

# 2. 端口只监听本机
HOST_BIND=127.0.0.1 docker compose up -d

# 3. 如需给他人访问，放在反向代理（Nginx / Traefik / Caddy）之后并启用 HTTPS
```

要让**别人用 IP 直接访问**时的完整做法（含强制令牌的覆盖配置、宿主防火墙、反代注意事项），见上一节 [局域网访问](#局域网访问让其他人用-ip-直接打开)。

另外：JupyterLab 内置终端与文件浏览器，能执行任意代码——把它当作「有 shell 权限的服务」对待，而不是静态文档站。

### 讲师工作流：在容器里做回归

教程要求「14/14 全部通过」。用容器执行可以完全避开本机环境差异：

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
| 构建卡在 `apt-get update` | 基础镜像的 apt 源没换成国内。本项目 Dockerfile 已自动替换；若你用了自定义基础镜像或改过该步骤，用 `APT_MIRROR=mirrors.cloud.tencent.com` 显式指定 |
| 构建卡在 `Pulling python:3.13-slim` | 未配置 registry 加速器。见「构建提速：三处国内镜像」，或用 `BASE_IMAGE=` 临时替换为加速地址 |
| 构建报 `deb.debian.org: Connection timed out` | 换源未生效（常见于公司网络只放行镜像站）。确认构建日志中打印的 `URIs:` 已指向镜像站 |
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
| `ImportError: Install grandalf to draw graphs` | `graph.get_graph().draw_ascii()` 需要额外依赖 `grandalf`。第 11 章改用零依赖的 `draw_mermaid()`（也可 `pip install grandalf`） |
| 自画的图里模型像失忆、反复问同一问题 | `messages` 通道忘了加 reducer，历史被新一轮覆盖。需声明为 `Annotated[list, add_messages]`（第 11 章） |
| `interrupt` 恢复后节点从头执行或报 `KeyError` | `Command(resume=...)` 必须配**同一个 `thread_id`**，且 `compile()` 时要传 checkpointer（第 11 章） |
| `as_tool()` 包装子 Agent 后，传进去的参数「丢了」 | `as_tool()` 按普通函数签名映射参数，与 `create_agent` 的 `{"messages": [...]}` 输入对不上，**不报错但入参失效**。改用手写 `@tool` 包装（第 12 章） |
| `create_agent` 里工具返回 `Command(goto=...)` 不生效，也不报错 | 跳转目标节点不在那张图里，`goto` 被静默忽略。交接必须发生在自己用 `StateGraph` 画的图上（第 12 章） |
| 多 Agent 里报 400 `must be followed by tool messages` | 带 `tool_calls` 的 `AIMessage` 必须配一条对应的 `ToolMessage`（含 `tool_call_id`），这是消息协议的硬性要求（第 12 章） |
| 下一棒 Agent 答非所问 | 主管的 `instruction` 没存进 state 或没传给专家，传成了上一轮的输出（第 12 章） |
| 中间件里 token 用量恒为 `None` | `ModelResponse` 无 `usage_metadata`，需遍历 `.result` 取 `AIMessage`（详见第 5 章） |
| `ValueError: Function must have a docstring` | `@tool` 在**定义时**即校验 docstring，反例函数也要写 |
| `400 Thinking mode does not support this tool_choice` | `deepseek-flash` 默认开启思考模式，与强制函数调用冲突。加 `extra_body={"thinking": {"type": "disabled"}}` |
| 模型回复为空字符串但不报错 | 思考模式下 `max_tokens` 被 `reasoning_tokens` 耗尽。关闭思考模式，或把 `max_tokens` 提到 1000 以上 |
| `Completions.create() got an unexpected keyword argument 'thinking'` | 思考开关必须经 `extra_body` 传，不能放进 `model_kwargs` |
| `/usr/bin/env: 'bash\r': No such file or directory` | `entrypoint.sh` 被存成了 CRLF。镜像构建时已用 `sed` 自动修正，若自建镜像请保留该步骤 |
| `ImportError: cannot import name 'ChatAgent'`（或 `AgentThread`） | MSAF 1.x 的破坏性改名：`ChatAgent`→`Agent`、`AgentThread`→`AgentSession`。网上 AutoGen/SK 教程普遍是旧名（第 13 章） |
| MSAF 连不上 DeepSeek（`NotFoundError` / 404） | 用了 `OpenAIChatClient`（走 Responses API）。DeepSeek 兼容的是 Chat Completions，必须用 `OpenAIChatCompletionClient`（第 13 章） |
| `GroupChatBuilder(orchestrator_agent=...)` 报 400 | 该路径要求模型支持 `json_schema` 结构化输出，DeepSeek 不支持。改用 `selection_func` 指定发言顺序（第 13 章） |
| Handoff 工作流启动即报工具名非法 | Agent `name` 会成为工具名，必须匹配 `^[a-zA-Z0-9_-]+$`，**中文名会失败**；人类可读的部分放 `instructions`/`description`（第 13 章） |
| MSAF 里 `output_from` 与 `intermediate_output_from` 同时设置即抛异常 | 设计上互斥：要么只要最终产出，要么连中间过程一起要（第 13 章） |
| 人在环审批通过后报类型错误 | 恢复值不能是字符串，必须构造 `AgentRequestInfoResponse` 对象（第 13 章） |
| Notebook 里 `asyncio.run()` 报 `RuntimeError: This event loop is already running` | Notebook 已有运行中的事件循环，顶层直接 `await` 即可，不要 `asyncio.run()`（第 13 章） |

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

`run_notebooks.py` 会逐个报告通过情况，并汇总失败清单。**要求：14/14 全部通过。**
执行结果会就地写回 Notebook，因此学习者打开 `.ipynb` 时直接能看到真实运行输出，无需自己跑一遍即可对照阅读。

未安装本地 Python 环境时，改用容器执行（见 [讲师工作流](#讲师工作流在容器里做回归)）。

### 修改 Docker 相关文件时的注意事项

| 文件 | 改这里要留意什么 |
|---|---|
| `Dockerfile` | 依赖层在代码层之前，调整顺序会破坏构建缓存；`BASE_IMAGE` / `APT_MIRROR` 两个参数的默认值即国内镜像，改动会改变构建期网络行为 |
| `Dockerfile` 中的 sed 换源 | 只替换主机名（`deb.debian.org` / `security.debian.org`），不要改成写死 URI —— 写死发行版代号会在 Debian 大版本更新后失效 |
| `docker/entrypoint.sh` | 必须保持 LF 换行。Windows 编辑器易存成 CRLF，Dockerfile 中的 `sed` 是兜底 |
| `.dockerignore` | 新增任何含密钥的文件都必须同步加进去 |
| `requirements.txt` | 变更后需 `docker compose build --no-cache` 才生效 |
| `docker-compose*.yml` | 默认配置与开发配置的差异只应是「是否挂载」；`docker-compose.lan.yml` 与开发配置**不可叠加**（挂载等于把宿主机目录的读写权限一并交给所有访问者） |
| `docker-compose.lan.yml` | 覆盖文件里**不要**写 `ports` —— Compose 合并多文件时序列是**追加**而非替换，会得到两条映射导致端口冲突。绑定网卡的开关走 `HOST_BIND`（已内建在默认配置中） |
