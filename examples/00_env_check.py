"""
示例 00 · 环境自检
====================================================================
运行方式：
    python examples/00_env_check.py

作用：
    在不消耗（或几乎不消耗）API 额度的前提下，确认三件事是否就绪：
      1. LangChain 及配套包版本是否正确（必须是 1.x，不是 0.3.x）
      2. .env 中的 API Key 能否被正确读取
      3. 能否真正连通模型服务并拿到回复

排障顺序：只要本脚本通过，后面所有章节的代码就都有运行基础。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# --- Windows 控制台中文输出兼容（0.x 老教程里几乎没有这一步，但它是刚需）---
if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

# --- 让脚本无论从哪个目录执行，都能找到项目根目录下的 .env ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

DIVIDER = "=" * 68


def check_versions() -> dict[str, str]:
    """检查关键包的版本，并给出是否符合 LangChain 1.x 基线的判断。"""
    from importlib.metadata import PackageNotFoundError, version

    print(DIVIDER)
    print("① 依赖版本检查")
    print(DIVIDER)

    packages = {
        "langchain": "1.0.0",
        "langchain-core": "1.0.0",
        "langchain-deepseek": "1.0.0",
        "langgraph": "1.0.0",
    }
    found: dict[str, str] = {}

    for pkg, baseline in packages.items():
        try:
            v = version(pkg)
            found[pkg] = v
            major = int(v.split(".")[0])
            marker = "[OK]" if major >= 1 else "[!! 版本过旧，本教程按 1.x 编写]"
            print(f"  {pkg:<22} {v:<12} {marker}")
        except PackageNotFoundError:
            print(f"  {pkg:<22} {'未安装':<12} [-- 可选或需安装]")
            found[pkg] = ""

    return found


def check_env() -> str | None:
    """检查环境变量里是否真的读到了 Key（只显示前缀，避免泄露完整密钥）。"""
    print()
    print(DIVIDER)
    print("② 密钥配置检查")
    print(DIVIDER)

    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        print("  [失败] 未读到 DEEPSEEK_API_KEY")
        print(f"  期望位置：{PROJECT_ROOT / '.env'}")
        print("  排查建议：确认 .env 文件存在，且写法为 DEEPSEEK_API_KEY=sk-xxx（等号两侧无空格）")
        return None

    masked = f"{key[:6]}{'*' * 8}{key[-4:]}" if len(key) > 12 else "***"
    print(f"  [成功] 已读取 DEEPSEEK_API_KEY = {masked}")
    print(f"         长度 {len(key)} 字符，来源 {PROJECT_ROOT / '.env'}")
    return key


def check_connectivity() -> None:
    """真正发起一次模型调用，验证端到端链路是否通。"""
    print()
    print(DIVIDER)
    print("③ 模型连通性检查（会发起一次真实调用，消耗极少 token）")
    print(DIVIDER)

    from langchain.chat_models import init_chat_model

    # 字符串 "provider:model" 的写法让你可以一行切换到任何供应商
    # deepseek-flash 默认开启「思考模式」，会与强制 tool_choice 冲突，
    # 因此这里经 extra_body 关闭它（详见 common/model.py 的模块文档）
    try:
        model = init_chat_model(
            "deepseek:deepseek-flash",
            temperature=0,
            timeout=30,
            max_retries=2,
            extra_body={"thinking": {"type": "disabled"}},
        )
        reply = model.invoke("只回复三个字：连通了")
        print(f"  [成功] 模型回复：{reply.content!r}")
        print(f"         响应元数据：model={reply.response_metadata.get('model_name', 'n/a')}")
        print(f"         token 用量：{reply.usage_metadata}")
    except Exception as exc:
        print(f"  [失败] {type(exc).__name__}: {exc}")
        print("  排查建议：")
        print("    1. 检查网络是否可访问 api.deepseek.com")
        print("    2. 确认 Key 未过期、账户余额充足")
        print("    3. 若使用代理，确认 HTTPS_PROXY 环境变量配置正确")


def main() -> int:
    print()
    print(DIVIDER)
    print("  LangChain 培训教程 · 环境自检")
    print(DIVIDER)
    print()

    check_versions()
    key = check_env()
    if key:
        check_connectivity()

    print()
    print(DIVIDER)
    print("  自检结束。若三项均为 [OK]/[成功]，即可开始第 1 章。")
    print(DIVIDER)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
