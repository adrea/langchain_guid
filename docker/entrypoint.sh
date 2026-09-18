#!/usr/bin/env bash
# =============================================================================
# 容器入口脚本
# =============================================================================
# 职责：
#   1. 启动前做一次环境自检（密钥是否提供），把常见故障挡在启动阶段
#   2. 提供几个语义化子命令，避免用户记忆冗长的 jupyter 参数
#
# 子命令：
#   jupyter   （默认）启动 JupyterLab 服务
#   run       执行全部 Notebook 并写回真实输出（讲师回归用）
#   build     由 docs/src/*.md 重建 notebooks/*.ipynb
#   shell     进入 bash
#   <其他>    作为普通命令透传执行，例如：
#               docker run ... python examples/00_env_check.py
# =============================================================================
set -euo pipefail

# 仅在交互式终端启用颜色，避免非 TTY 日志（compose logs / CI）出现乱码
if [ -t 1 ]; then
    BOLD=$'\033[1m'; DIM=$'\033[2m'; RED=$'\033[31m'
    YEL=$'\033[33m'; GRN=$'\033[32m'; NC=$'\033[0m'
else
    BOLD=''; DIM=''; RED=''; YEL=''; GRN=''; NC=''
fi

log()  { printf '%s\n' "${DIM}[entrypoint]${NC} $*"; }
warn() { printf '%s\n' "${YEL}[警告]${NC} $*" >&2; }
die()  { printf '%s\n' "${RED}[错误]${NC} $*" >&2; exit 1; }

# 项目根目录。可用环境变量覆盖，便于在非标准路径部署或做端到端测试。
APP_DIR="${APP_DIR:-/app}"
PLACEHOLDER_KEY="sk-your-deepseek-key-here"

# -----------------------------------------------------------------------------
# 启动前环境自检
# -----------------------------------------------------------------------------
preflight() {
    log "工作目录: $(pwd)   （项目根: ${APP_DIR}）"

    local key="${DEEPSEEK_API_KEY:-}"
    if [ -z "${key}" ] || [ "${key}" = "${PLACEHOLDER_KEY}" ]; then
        warn "未检测到有效的 DEEPSEEK_API_KEY。"
        printf '%s\n' \
            "        模型调用会失败（Notebook 仍可打开阅读）。" \
            "        提供密钥的三种方式：" \
            "          1) docker run  --env-file .env ..." \
            "          2) docker run  -e DEEPSEEK_API_KEY=sk-xxx ..." \
            "          3) docker compose 的 environment 段（读取项目根目录的 .env）" >&2
        # 不是致命错误：学员可能只想先浏览教程内容
    else
        log "DEEPSEEK_API_KEY 已加载（${key:0:6}...，长度 ${#key}）"
    fi

    if [ -f "${APP_DIR}/.env" ]; then
        log "检测到 ${APP_DIR}/.env（仓库内密钥文件，已由 .dockerignore 排除出镜像）"
    fi

    log "模型: ${LC_MODEL:-deepseek:deepseek-flash}   时区: ${TZ:-未设置}"
}

# -----------------------------------------------------------------------------
# 子命令
# -----------------------------------------------------------------------------
cmd_jupyter() {
    local port="${JUPYTER_PORT:-8888}"
    local token="${JUPYTER_TOKEN:-}"

    # root_dir 设为项目根：学员在左侧文件树里能同时看到 notebooks/ 与 common/，
    # 便于对照「章节代码」与「被引用的公共模块」。
    local args=(
        lab
        "--ip=0.0.0.0"
        "--port=${port}"
        "--no-browser"
        "--ServerApp.root_dir=${APP_DIR}"
        "--ServerApp.allow_origin=*"
    )

    if [ -n "${token}" ]; then
        # Jupyter Server 原生读取 JUPYTER_TOKEN 环境变量，无需命令行传参
        log "已启用访问令牌鉴权（JUPYTER_TOKEN 已设置）"
    else
        # 显式关闭鉴权：教学场景下免去每次输 token 的摩擦。
        # 安全边界依赖「端口仅映射到受信网络」，详见 README「安全须知」。
        # 注意参数名：--ServerApp.token 在 jupyter-server 2.x 已废弃，
        # 必须使用新的 --IdentityProvider.token。
        args+=("--IdentityProvider.token=")
        log "未设置 JUPYTER_TOKEN，已关闭访问鉴权"
    fi

    printf '%s\n' "${DIM}  访问地址: http://localhost:${port}/lab${NC}"
    printf '%s\n' "${DIM}  远程访问时请把 localhost 替换为容器所在机器的 IP${NC}"

    exec jupyter "${args[@]}"
}

cmd_run() {
    # 默认给足超时：章节内含多次真实模型调用
    local timeout="${NB_TIMEOUT:-300}"
    log "执行全部 Notebook（单单元超时 ${timeout}s）..."
    exec python tools/run_notebooks.py --timeout "${timeout}" "$@"
}

cmd_build() {
    log "由 docs/src/*.md 重建 Notebook ..."
    exec python tools/build_notebooks.py "$@"
}

cmd_shell() {
    # 必须透传参数，否则 `entrypoint.sh shell -c "cmd"` 会静默丢弃 -c
    exec bash "$@"
}

# -----------------------------------------------------------------------------
# 分发
# -----------------------------------------------------------------------------
preflight

case "${1:-jupyter}" in
    jupyter|lab)  shift || true; cmd_jupyter "$@" ;;
    run)          shift || true; cmd_run "$@" ;;
    build)        shift || true; cmd_build "$@" ;;
    shell|bash)   shift || true; cmd_shell "$@" ;;
    -*)
        # docker run ... --some-flag  → 视为 jupyter 的参数
        cmd_jupyter "$@" ;;
    *)
        log "透传执行: $*"
        exec "$@" ;;
esac
