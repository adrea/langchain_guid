"""公共模块：各章 Notebook 共用的代码。

为什么要有这个包？
    Jupyter Notebook 的每个章节都是独立运行的，如果每章都重新定义一遍工具和模型，
    会产生大量重复代码（第 3 章光是定义工具就用了 60 行）。

    把「跨章节复用的基础设施」抽到 common 包，是真实项目的常规做法：
        · 章节文件聚焦于讲解当前知识点
        · 公共代码只有一份，改一处全局生效

模块说明：
    model.py  —— 模型初始化（统一入口，切换供应商只改一个字符串）
    tools.py  —— 演示用工具集（时间查询、订单查询、用户查询、高危操作）
"""

from .model import get_model
from .tools import (
    DANGEROUS_TOOLS,
    delete_all_records,
    get_current_time,
    query_order,
    search_user,
)

__all__ = [
    "get_model",
    "get_current_time",
    "query_order",
    "search_user",
    "delete_all_records",
    "DANGEROUS_TOOLS",
]
