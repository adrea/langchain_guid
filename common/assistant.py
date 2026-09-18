"""完整的助手装配（第 9 章的综合实战产物）。

第 9 章会展示逐层装配的过程以讲解原理；本模块把最终形态固化为一个函数，
供第 10 章（生产化议题）直接复用，避免重复上百行装配代码。

装配内容对应章节：
    模型初始化      → 第 0~1 章
    系统提示词      → 第 2 章思想
    工具            → 第 3 章（业务工具）+ 第 7 章（知识库检索工具）
    create_agent    → 第 4 章
    中间件          → 第 5 章（脱敏 + 成本记账）
    checkpointer    → 第 6 章（多轮记忆）
"""

from __future__ import annotations

import re
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import before_model, wrap_model_call
from langgraph.checkpoint.memory import InMemorySaver

from .model import get_model
from .rag import build_retriever_tool
from .tools import get_current_time, query_order

SYSTEM_PROMPT = """你是「星海数据平台」的智能技术支持助手，服务对象是平台运维与开发同事。

## 你的能力
1. search_knowledge_base —— 查询平台内部知识库（架构、数据口径、故障处理、开发规范）
2. query_order           —— 查询订单状态与明细
3. get_current_time      —— 获取当前时间

## 工作原则（严格遵守）

**关于知识类问题：**
- 涉及平台内部信息（口径定义、流程、规范、故障处理），必须先调用 search_knowledge_base
- 严禁凭你自己的知识回答平台内部问题
- 检索结果中没有的内容，如实回答「知识库中未找到相关信息」，并建议联系对应负责人
- 回答末尾标注依据来源

**关于订单类问题：**
- 必须调用 query_order 查询，严禁编造订单信息
- 用户未提供订单号时，先询问，不要猜测

**关于寒暄：**
- 简单的问候、自我介绍类问题无需调用工具，直接友好回应

## 输出风格
- 结论先行，再给依据
- 步骤类问题用有序列表
- 不确定的地方明确说明「不确定」，不要含糊其辞
"""

# ---------------------------------------------------------------- 脱敏
ID_CARD_RE = re.compile(r"\d{17}[\dXx]")
PHONE_RE = re.compile(r"1[3-9]\d{9}")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def mask_text(text: str) -> str:
    """对身份证号、手机号、邮箱做脱敏。"""
    text = ID_CARD_RE.sub(lambda m: m.group()[:6] + "********" + m.group()[-4:], text)
    text = PHONE_RE.sub(lambda m: m.group()[:3] + "****" + m.group()[-4:], text)
    text = EMAIL_RE.sub(lambda m: m.group()[:2] + "***@" + m.group().split("@")[1], text)
    return text


@before_model
def pii_guard(state, runtime=None):
    """在消息发给模型前做脱敏。"""
    messages = state.get("messages", [])
    if not messages:
        return None
    last = messages[-1]
    if last.type == "human" and isinstance(last.content, str):
        masked = mask_text(last.content)
        if masked != last.content:
            print("        [中间件·脱敏] 检测到敏感信息，已处理")
            return {"messages": messages[:-1] + [last.model_copy(update={"content": masked})]}
    return None


# ---------------------------------------------------------------- 成本
LEDGER: dict[str, int] = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
PRICE_INPUT_PER_M = 2.0     # 元 / 百万 token（示例价，按实际调整）
PRICE_OUTPUT_PER_M = 8.0


@wrap_model_call
def cost_tracker(request, handler):
    """统计每次模型调用的 token 消耗。

    ⚠️ 关键细节（1.x 中间件的常见陷阱）：
        ModelResponse 本身 **没有** usage_metadata 属性，
        它把模型返回的消息放在 `.result` 列表里。
        因此必须遍历 response.result 从 AIMessage 上取用量。
    """
    response = handler(request)

    for msg in getattr(response, "result", None) or []:
        usage = getattr(msg, "usage_metadata", None) or {}
        LEDGER["calls"] += 1
        LEDGER["input_tokens"] += usage.get("input_tokens", 0) or 0
        LEDGER["output_tokens"] += usage.get("output_tokens", 0) or 0

    return response


def cost_report() -> str:
    cost = (
        LEDGER["input_tokens"] / 1e6 * PRICE_INPUT_PER_M
        + LEDGER["output_tokens"] / 1e6 * PRICE_OUTPUT_PER_M
    )
    return (
        f"模型调用 {LEDGER['calls']} 次 | "
        f"输入 {LEDGER['input_tokens']} tok | "
        f"输出 {LEDGER['output_tokens']} tok | "
        f"预估成本 ¥{cost:.6f}"
    )


# ---------------------------------------------------------------- 装配
def build_assistant(temperature: float = 0, with_checkpointer: bool = True):
    """装配完整的助手并返回。"""
    model = get_model(temperature=temperature)

    tools = [build_retriever_tool(k=3), query_order, get_current_time]

    kwargs: dict[str, Any] = {
        "model": model,
        "tools": tools,
        "system_prompt": SYSTEM_PROMPT,
        "middleware": [pii_guard, cost_tracker],
    }
    if with_checkpointer:
        kwargs["checkpointer"] = InMemorySaver()

    return create_agent(**kwargs)
