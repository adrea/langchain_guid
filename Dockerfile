# syntax=docker/dockerfile:1
# =============================================================================
# LangChain 培训教程 · 运行镜像
# =============================================================================
# 这个镜像提供的是「教程运行环境」，包含两件事：
#   1. 全部 Python 依赖（LangChain 1.x 生态 + JupyterLab）
#   2. 项目代码快照（notebooks / docs / common / data / tools）
#
# 使用方式（两条最常用）：
#   docker build -t langchain-tutorial:latest .
#   docker run --rm -p 8888:8888 --env-file .env langchain-tutorial:latest
#
# 设计要点：
#   · 依赖层与代码层分离 —— 改教程内容不会触发重新安装依赖
#   · 三处镜像全走国内 —— 基础镜像 / apt / pip，国内构建从「超时」降到「分钟级」
#   · 非 root 用户运行 —— 避免容器进程以 root 身份写宿主机挂载目录
#   · 显式时区与 UTF-8 locale —— 第 3 章的时间工具依赖正确的时区数据
#   · 健康检查用 Python 实现 —— 避免为装一个 curl 而增大镜像
#   · 入口脚本放在 /usr/local/bin —— 不被项目目录挂载遮蔽（见 docker-compose.dev.yml）
# =============================================================================

# ---- 基础镜像（可覆盖为国内加速地址）----------------------------------------
# 【提速点 1/3】拉取 python:3.13-slim 本身在国外链路下就可能耗时数分钟。
# 把基础镜像做成参数，慢的时候不必改文件：
#   docker build --build-arg BASE_IMAGE=docker.m.daocloud.io/library/python:3.13-slim .
# 更彻底的做法是在 Docker 引擎层配 registry-mirrors 全局加速（见 README）。
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

# ---- 构建期可覆盖参数 -------------------------------------------------------
# 三处镜像均可用 build-arg 覆盖。海外构建想还原官方源：
#   --build-arg APT_MIRROR= --build-arg PIP_INDEX_URL=https://pypi.org/simple
ARG APT_MIRROR=mirrors.cloud.tencent.com
ARG PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple
ARG PIP_TRUSTED_HOST=mirrors.cloud.tencent.com
ARG APP_UID=1000
ARG APP_USER=appuser

# ---- 基础环境变量 -----------------------------------------------------------
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=Asia/Shanghai \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST} \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# ---- 系统依赖 ---------------------------------------------------------------
# 【提速点 2/3】apt 换国内源。
# 官方 slim 镜像的源指向 deb.debian.org / security.debian.org，国内直连
# `apt-get update` 通常数十秒起步，且容易在中途超时中断；换国内镜像后一般数秒完成。
#
# 做法：只替换主机名，保留原有 scheme 与路径 —— 改动面最小，不会碰到发行版代号。
# 同时兼容两种源文件格式，无需关心基础镜像是 Debian 12 还是 13：
#   · Debian 12 bookworm：/etc/apt/sources.list                 单行式
#   · Debian 13 trixie  ：/etc/apt/sources.list.d/debian.sources  deb822 块式
# security 源同样可直接替换：已验证腾讯云镜像站同时提供 /debian 与 /debian-security
# 两个路径（trixie / bookworm 的 Release 元数据均真实可用）。
#
# 只装 tzdata：slim 基础镜像不带 IANA 时区数据库，系统层时间戳会退化为 UTC。
# （Python 侧的 zoneinfo 由 requirements.txt 里的 pip 版 tzdata 提供，两者互补）
#
# Acquire::Retries=3 让偶发的索引下载失败自动重试，避免构建整段白跑。
RUN set -eux; \
    if [ -n "${APT_MIRROR}" ]; then \
        for f in /etc/apt/sources.list /etc/apt/sources.list.d/debian.sources; do \
            [ -f "$f" ] || continue; \
            sed -i "s|deb\.debian\.org|${APT_MIRROR}|g; s|security\.debian\.org|${APT_MIRROR}|g" "$f"; \
        done; \
    fi; \
    grep -h -E '^(deb |URIs:)' \
        /etc/apt/sources.list /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
    apt-get -o Acquire::Retries=3 update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tzdata; \
    ln -snf "/usr/share/zoneinfo/${TZ}" /etc/localtime; \
    echo "${TZ}" > /etc/timezone; \
    rm -rf /var/lib/apt/lists/*

# ---- 运行期用户 -------------------------------------------------------------
# 固定 UID/GID 为 1000：与多数 Linux 宿主机的首个普通用户一致，
# bind mount 时不容易出现「容器内无权限写宿主机目录」的问题。
RUN set -eux; \
    groupadd --gid "${APP_UID}" "${APP_USER}"; \
    useradd --uid "${APP_UID}" --gid "${APP_UID}" --create-home --shell /bin/bash "${APP_USER}"

WORKDIR /app

# ---- 依赖层（独立分层，改代码时命中缓存）------------------------------------
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

# ---- 代码层 -----------------------------------------------------------------
COPY --chown=${APP_UID}:${APP_UID} common/     ./common/
COPY --chown=${APP_UID}:${APP_UID} data/       ./data/
COPY --chown=${APP_UID}:${APP_UID} docs/       ./docs/
COPY --chown=${APP_UID}:${APP_UID} examples/   ./examples/
COPY --chown=${APP_UID}:${APP_UID} notebooks/  ./notebooks/
COPY --chown=${APP_UID}:${APP_UID} tools/      ./tools/
COPY --chown=${APP_UID}:${APP_UID} README.md    ./
COPY --chown=${APP_UID}:${APP_UID} .env.example ./

# /app 目录本身由 WORKDIR 以 root 创建，必须显式改属主：
# 否则非 root 用户无法在 /app 下生成 checkpoints.db、.ipynb_checkpoints 等运行期文件。
RUN chown -R "${APP_UID}:${APP_UID}" /app

# 入口脚本放在系统路径而非项目目录：
# 目的是让它不被 docker-compose.dev.yml 的项目目录挂载所遮蔽，
# 保证「容器基础设施」始终来自镜像自身，行为可预期。
#
# 这里的 sed 是一道**防御性处理**：Windows 上用编辑器修改过 entrypoint.sh 时，
# 文件可能被存成 CRLF。此时容器内会报难以定位的
#     /usr/bin/env: 'bash\r': No such file or directory
# 注意 .gitattributes 救不了这种情况 —— 它只在 git clone 时生效，
# 而 docker build 直接读取工作区文件。
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN set -eux; \
    sed -i 's/\r$//' /usr/local/bin/entrypoint.sh; \
    chmod 0755 /usr/local/bin/entrypoint.sh

USER ${APP_USER}

# 密钥通过运行时注入，绝不进镜像：
#   docker run --env-file .env ...        或    -e DEEPSEEK_API_KEY=sk-xxx
ENV DEEPSEEK_API_KEY=""

EXPOSE 8888

# Jupyter 的 /api 端点无需鉴权即可访问，用它做存活探测；
# 只要能建立连接且返回码不是 5xx，就认为服务已就绪。
HEALTHCHECK --interval=30s --timeout=8s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys;\
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8888/api', timeout=5).status < 500 else 1)"

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["jupyter"]
