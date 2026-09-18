"""演示工具集：第 3~5 章反复使用。

这些都是「假数据工具」——不依赖任何外部服务，保证教程完全离线可跑。
真实项目里把它们换成你的数据库查询、HTTP 调用即可。

注意观察每个工具的 docstring 写法：它们都是「写给模型看的 API 文档」，
包含「什么时候该用」的说明，而不只是「这个函数做了什么」。
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from langchain_core.tools import tool
from pydantic import BaseModel, Field


# ====================================================================
# 工具 1：时间查询（最简单的工具，用于讲解基本结构）
# ====================================================================

@tool
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """获取指定时区的当前时间。

    当用户询问「现在几点」「今天几号」，或需要基于当前时间做时间差计算时使用。

    Args:
        timezone: IANA 时区名称，例如 "Asia/Shanghai"、"UTC"、"America/New_York"
    """
    try:
        tz = ZoneInfo(timezone)
    except Exception:
        return (
            f"无效的时区名称 '{timezone}'。"
            f"请使用 IANA 格式，例如 Asia/Shanghai、UTC、America/New_York。"
        )
    now = datetime.now(tz)
    return now.strftime("%Y-%m-%d %H:%M:%S %Z")


# ====================================================================
# 工具 2：订单查询（用 Pydantic 定义复杂参数）
# ====================================================================

class OrderQuery(BaseModel):
    """订单查询的输入参数。"""

    order_id: str = Field(
        description="订单编号，格式为 A 开头加 4 位数字，例如 A1001"
    )
    detail_level: Literal["summary", "full"] = Field(
        default="summary",
        description="详情级别：summary 只返回状态与金额，full 返回完整明细",
    )


# 演示数据：模拟一个订单库
_ORDER_DB: dict[str, dict] = {
    "A1001": {
        "status": "已发货",
        "carrier": "顺丰速运",
        "tracking": "SF1234567890",
        "items": ["机械键盘 x1", "显示器支架 x2"],
        "amount": 899.00,
        "created_at": "2026-09-15 10:23:00",
        "customer": "北京星辰科技有限公司",
    },
    "A1002": {
        "status": "待付款",
        "carrier": None,
        "tracking": None,
        "items": ["USB-C 扩展坞 x1"],
        "amount": 249.00,
        "created_at": "2026-09-18 09:05:00",
        "customer": "上海云图信息技术有限公司",
    },
    "A1003": {
        "status": "已签收",
        "carrier": "京东物流",
        "tracking": "JD9988776655",
        "items": ["人体工学椅 x1"],
        "amount": 1580.00,
        "created_at": "2026-09-01 14:40:00",
        "customer": "深圳前海数据服务有限公司",
    },
}


@tool(args_schema=OrderQuery)
def query_order(order_id: str, detail_level: str = "summary") -> str:
    """查询订单的当前状态、物流信息与明细。

    当用户询问订单进度、物流状态、是否发货、订单金额或订单所属客户时使用。
    如果用户没有提供具体订单号，应先向用户询问，不要猜测订单号。
    """
    order = _ORDER_DB.get(order_id.strip().upper())
    if not order:
        available = "、".join(sorted(_ORDER_DB.keys()))
        return (
            f"未找到订单 {order_id}。"
            f"当前系统内可查询的测试订单号为：{available}。"
            f"请确认订单号是否正确，或使用上述订单号重试。"
        )

    if detail_level == "summary":
        return (
            f"订单 {order_id}：状态={order['status']}，"
            f"金额=¥{order['amount']:.2f}，"
            f"下单时间={order['created_at']}"
        )

    return (
        f"订单 {order_id} 完整明细\n"
        f"  状态    : {order['status']}\n"
        f"  客户    : {order['customer']}\n"
        f"  商品    : {'、'.join(order['items'])}\n"
        f"  金额    : ¥{order['amount']:.2f}\n"
        f"  下单时间: {order['created_at']}\n"
        f"  承运商  : {order['carrier'] or '—'}\n"
        f"  运单号  : {order['tracking'] or '—'}"
    )


# ====================================================================
# 工具 3：用户查询（演示「有指导性的错误信息」）
# ====================================================================

_USER_DB = {
    "alice": {"email": "alice@corp.com", "dept": "数据平台组"},
    "bob": {"email": "bob@corp.com", "dept": "广告算法组"},
    "carol": {"email": "carol@corp.com", "dept": "运维组"},
}


@tool
def search_user(username: str) -> str:
    """按用户名精确查找公司内部员工的信息（邮箱与所属部门）。

    仅支持精确匹配且区分大小写。当用户提供了昵称、中文姓名或邮箱时，
    应先向用户确认准确的用户名（英文小写），不要直接猜测。
    """
    key = username.strip()
    if key in _USER_DB:
        info = _USER_DB[key]
        return f"用户 {key}：邮箱={info['email']}，部门={info['dept']}"

    # 错误信息要「有指导性」：告诉模型下一步该怎么做
    if key.lower() in _USER_DB:
        return (
            f"未找到用户 '{key}'。注意本工具区分大小写，"
            f"'{key.lower()}' 是正确的用户名，请用该名称重试。"
        )
    return (
        f"未找到用户 '{key}'。该工具要求精确的用户名（英文小写）。"
        f"当前可查询的测试用户：{'、'.join(sorted(_USER_DB))}。"
        f"如果用户提供的是中文姓名或邮箱，请先向用户确认准确的用户名。"
    )


# ====================================================================
# 工具 4：高危操作（用于演示人工审批中间件）
# ====================================================================

@tool
def delete_all_records(table: str) -> str:
    """[高危操作] 清空指定数据表的所有记录。

    此操作不可逆。必须经过人工审批后方可执行。
    """
    # 真实系统中这里会执行危险的删除逻辑。
    # 演示环境下直接返回提示，说明这个函数本不该被直接执行。
    return (
        f"[安全拦截] delete_all_records('{table}') 未被真正执行。"
        f"这是教程的演示实现——生产环境中，此类高危操作必须由应用层拦截并转人工审批。"
    )


#: 需要人工审批的高危工具清单（第 5 章使用）
DANGEROUS_TOOLS: set[str] = {"delete_all_records", "refund_order", "send_customer_email"}


# ====================================================================
# 供第 3 章使用：便于一次性导入
# ====================================================================

ALL_TOOLS = [get_current_time, query_order, search_user, delete_all_records]
