"""
执行工具：按顺序运行 notebooks/*.ipynb 并把真实输出写回文件。
====================================================================
用途：
    · 教程维护者验证「教程里的每段代码都真的能跑」
    · 代码或提示词改动后，一键回归验证全部章节

用法：
    python tools/run_notebooks.py              # 执行全部
    python tools/run_notebooks.py 03 04        # 只执行指定编号
    python tools/run_notebooks.py --timeout 300

说明：
    执行采用「就地更新」策略——执行结果（输出、执行计数）会写回 .ipynb 文件，
    这样学习者打开 Notebook 时就能看到真实运行结果，无需自己跑一遍即可对照阅读。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


def run_one(path: Path, timeout: int = 240) -> tuple[bool, str]:
    """执行单个 Notebook，返回 (是否成功, 说明)。"""
    nb = nbformat.read(str(path), as_version=4)

    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        # 以项目根目录为工作目录，保证相对路径引用（如 data/、common/）可用
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
        allow_errors=True,          # 允许错误，便于一次性看到所有问题
    )

    started = time.time()
    try:
        client.execute()
    except Exception as exc:
        return False, f"内核执行失败: {type(exc).__name__}: {exc}"

    elapsed = time.time() - started

    # 统计出错的单元
    errors = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                ename = out.get("ename", "Error")
                evalue = str(out.get("evalue", ""))[:120]
                errors.append(f"cell[{i}] {ename}: {evalue}")

    # 把执行结果写回文件
    nbformat.write(nb, str(path))

    if errors:
        detail = "\n".join(f"        {e}" for e in errors[:8])
        more = f"\n        ... 另有 {len(errors) - 8} 处错误" if len(errors) > 8 else ""
        return False, f"{elapsed:.1f}s, {len(errors)} 个单元报错\n{detail}{more}"

    return True, f"{elapsed:.1f}s, 全部单元执行成功"


def parse_args(argv: list[str]) -> tuple[list[str], int]:
    """解析命令行参数。

    支持两种写法，并保证 `--timeout 300` 里的数字不会被误当成章节编号：
        python tools/run_notebooks.py 03 04 --timeout 300
        python tools/run_notebooks.py --timeout=300
    """
    filters: list[str] = []
    timeout = 240

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.startswith("--timeout"):
            if "=" in arg:
                timeout = int(arg.split("=", 1)[1])
            elif i + 1 < len(argv):
                timeout = int(argv[i + 1])
                i += 1          # 跳过被消费掉的值
            else:
                print("[错误] --timeout 后面缺少数值")
                raise SystemExit(2)
        elif not arg.startswith("--"):
            filters.append(arg)
        i += 1

    return filters, timeout


def main() -> int:
    args, timeout = parse_args(sys.argv[1:])

    if not NOTEBOOK_DIR.exists():
        print(f"[错误] Notebook 目录不存在: {NOTEBOOK_DIR}")
        return 1

    notebooks = sorted(NOTEBOOK_DIR.glob("*.ipynb"))
    if args:
        notebooks = [p for p in notebooks if any(a in p.name for a in args)]

    if not notebooks:
        print("[警告] 没有匹配的 Notebook")
        return 1

    print(f"准备执行 {len(notebooks)} 个 Notebook（单单元超时 {timeout}s）\n")

    ok_count = 0
    failed = []
    for nb_path in notebooks:
        print(f"▶ {nb_path.name}")
        ok, msg = run_one(nb_path, timeout=timeout)
        status = "[OK]  " if ok else "[FAIL]"
        print(f"  {status} {msg}\n")
        if ok:
            ok_count += 1
        else:
            failed.append(nb_path.name)

    print("=" * 70)
    print(f"执行完成: {ok_count}/{len(notebooks)} 通过")
    if failed:
        print("失败清单:")
        for name in failed:
            print(f"  - {name}")
    print("=" * 70)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
