"""
构建工具：把 docs/src/*.md 转换为 notebooks/*.ipynb
====================================================================
设计取舍说明：
    直接用 JSON 手写 .ipynb 极易出错（转义、cell id、metadata），
    因此本教程采用「Markdown 单一信息源」方案：
        docs/src/01_xxx.md   --(本脚本)-->   notebooks/01_xxx.ipynb

    转换规则非常简单，只依赖一条约定：
        · ```python 围栏代码块  →  code cell
        · 其余全部内容          →  markdown cell

    因此章节作者的注意力可以完全放在内容上，不必关心 Notebook 格式。

用法：
    python tools/build_notebooks.py            # 构建全部
    python tools/build_notebooks.py 03         # 只构建编号含 "03" 的章节
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "docs" / "src"
OUT_DIR = PROJECT_ROOT / "notebooks"

# 匹配 markdown 中的 python 围栏代码块
CODE_BLOCK = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)

# 所有 Notebook 共用的首个代码单元：统一处理项目根目录与 .env 加载
#
# 设计说明（容器部署前提）：
#   项目根目录的判定**不能依赖 .env 文件是否存在**。原因：容器部署时密钥通常
#   通过环境变量注入（docker compose 的 env_file / -e），.env 文件不在镜像里
#   也不需要挂载。若只认 .env，从 notebooks/ 启动时就会一路向上找到文件系统
#   根目录，导致 sys.path 被插到 "/"、`common` 包导入失败。
#   因此改为按「项目标志文件」探测，并同时兼容两种密钥来源。
BOOTSTRAP = '''# ===== 环境准备（每个 Notebook 独立可运行，无需关心当前工作目录）=====
import os, sys
from pathlib import Path

# 控制台中文输出兼容（Windows GBK 终端、容器内非 UTF-8 环境均适用）
if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
    sys.stdout.reconfigure(encoding="utf-8")

# 向上寻找项目根目录：以「项目标志文件」为准，而非依赖 .env 是否存在
_MARKERS = ("requirements.txt", "common/__init__.py", "docs/src")


def _find_project_root(start: Path) -> Path:
    start = start.resolve()
    for candidate in [start, *start.parents]:
        if any((candidate / marker).exists() for marker in _MARKERS):
            return candidate
    return start


PROJECT_ROOT = _find_project_root(Path.cwd())
sys.path.insert(0, str(PROJECT_ROOT))

# 加载 .env：文件存在则读取；不存在时由环境变量提供（load_dotenv 不会报错）
# override=False 表示「已存在的环境变量优先」，这正是容器部署期望的行为：
# 外部注入的密钥不会被仓库里的 .env 覆盖。
from dotenv import load_dotenv

_ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(_ENV_FILE, override=False)

_HAS_KEY = bool(os.getenv("DEEPSEEK_API_KEY"))
print(f"项目根目录: {PROJECT_ROOT}")
print(f"密钥来源  : {'.env 文件' if _ENV_FILE.exists() else '环境变量（未发现 .env 文件）'}")
print(f"DEEPSEEK_API_KEY 已加载: {_HAS_KEY}")
if not _HAS_KEY:
    print()
    print("  [!] 未检测到 DEEPSEEK_API_KEY，后续模型调用会失败。")
    print("      本地运行: 复制 .env.example 为 .env，填入你的 Key")
    print("      Docker   : 在 .env 或 docker compose 的 environment 中提供")'''


def parse_markdown(text: str) -> list[tuple[str, str]]:
    """把 Markdown 拆成 [("markdown", ...), ("code", ...), ...] 序列。"""
    parts: list[tuple[str, str]] = []
    cursor = 0

    for match in CODE_BLOCK.finditer(text):
        before = text[cursor:match.start()].strip()
        if before:
            parts.append(("markdown", before))
        parts.append(("code", match.group(1).rstrip()))
        cursor = match.end()

    tail = text[cursor:].strip()
    if tail:
        parts.append(("markdown", tail))

    return parts


def build_notebook(md_path: Path, out_path: Path) -> int:
    text = md_path.read_text(encoding="utf-8")
    parts = parse_markdown(text)

    cells = [nbf.v4.new_code_cell(BOOTSTRAP)]
    for kind, body in parts:
        if kind == "markdown":
            cells.append(nbf.v4.new_markdown_cell(body))
        else:
            cells.append(nbf.v4.new_code_cell(body))

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        }
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out_path))
    return len(cells)


def main() -> int:
    if not SRC_DIR.exists():
        print(f"[错误] 源目录不存在: {SRC_DIR}")
        return 1

    keyword = sys.argv[1] if len(sys.argv) > 1 else ""
    sources = sorted(SRC_DIR.glob("*.md"))
    if keyword:
        sources = [p for p in sources if keyword in p.name]

    if not sources:
        print("[警告] 没有找到匹配的 Markdown 源文件")
        return 1

    total = 0
    for md_path in sources:
        out_path = OUT_DIR / (md_path.stem + ".ipynb")
        n = build_notebook(md_path, out_path)
        total += 1
        print(f"  [OK] {md_path.name:<46} -> {out_path.name:<46} ({n} cells)")

    print(f"\n构建完成，共 {total} 个 Notebook，输出目录: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
