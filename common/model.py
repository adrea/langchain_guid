"""模型初始化：全教程的单一入口。

设计要点：
    1. 供应商通过 "provider:model" 字符串指定，切换只改一行
    2. 生产常用的四个参数（timeout / max_retries 等）都给上默认值
    3. 把「模型从哪来」这件事收敛到一个函数，方便将来换成内网网关
    4. 把「思考模式」这类供应商私有参数的差异也收敛在这里（见下方说明）

关于 deepseek-flash 的思考模式（重要）：
    deepseek-flash 默认运行在**思考模式**下，回答前会先产生一段推理内容
    （计费上体现为 reasoning_tokens）。这会带来两个必须知道的后果：

    1. **与强制 tool_choice 不兼容**。LangChain 的
       `with_structured_output()` 与 `create_agent(response_format=...)`
       都依赖强制指定函数调用，在思考模式下会直接报 400：
         "Thinking mode does not support this tool_choice"
       实测 `method="json_mode"` / `"json_schema"` 两种替代方案同样不可用，
       因此**关闭思考模式是使用结构化输出的唯一可行路径**。
    2. **max_tokens 会被推理内容吃掉**。若 max_tokens 设得过小（实测 ≤100），
       全部额度被推理消耗，`content` 返回空字符串、`finish_reason='length'`，
       而调用本身不报错——这是极难排查的静默故障。

    DeepSeek 的思考开关不是 OpenAI 标准字段，需经 `extra_body` 透传：
        {"thinking": {"type": "disabled"}}   # 关闭
        {"thinking": {"type": "enabled"}}    # 开启

    本教程默认**关闭**思考模式，以保证全部章节行为一致、可复现。
    需要更强推理能力时，调用 `get_model(thinking=True)` 即可开启，
    但请避开依赖强制 tool_choice 的用法（结构化输出、Agent 的 response_format）。
"""

from __future__ import annotations

import os
from functools import lru_cache

from langchain.chat_models import init_chat_model

# 默认模型。切换供应商只需修改这里，或在调用时传入。
DEFAULT_MODEL = "deepseek:deepseek-flash"

# DeepSeek 思考模式开关（非标准字段，经 extra_body 透传）
_THINKING_OFF = {"thinking": {"type": "disabled"}}
_THINKING_ON = {"thinking": {"type": "enabled"}}


def _thinking_extra_body(model_id: str, thinking: bool) -> dict | None:
    """构造思考模式的 extra_body。

    只有 DeepSeek 系列认识 thinking 字段。换成 OpenAI / Anthropic 等供应商时
    必须传 None，否则会被服务端以「未知参数」拒绝。
    """
    if not model_id.startswith("deepseek"):
        return None
    return dict(_THINKING_ON if thinking else _THINKING_OFF)


@lru_cache(maxsize=16)
def _cached_model(
    model_id: str, temperature: float, max_tokens: int | None, thinking: bool
):
    kwargs = {
        "temperature": temperature,
        "timeout": 60,
        "max_retries": 3,
    }
    extra_body = _thinking_extra_body(model_id, thinking)
    if extra_body is not None:
        kwargs["extra_body"] = extra_body
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return init_chat_model(model_id, **kwargs)


def get_model(
    model_id: str | None = None,
    temperature: float = 0,
    max_tokens: int | None = None,
    thinking: bool = False,
):
    """获取模型实例。

    Args:
        model_id: "供应商:模型名"，默认取环境变量 LC_MODEL 或 DEFAULT_MODEL。
        temperature: 0 最确定；创意场景调高。
        max_tokens: 输出上限；None 表示由服务端默认值决定。
        thinking: DeepSeek 思考模式开关。默认 False（关闭），原因见模块文档。
            开启后推理更强，但不能与强制 tool_choice 共用（结构化输出会报 400）。

    切换示例：
        get_model("openai:gpt-4o-mini")            # 需安装 langchain-openai
        get_model("deepseek:deepseek-v4-pro")      # 同系列更强模型
        get_model(thinking=True)                   # 开启思考模式（推理更强）
    """
    model_id = model_id or os.getenv("LC_MODEL") or DEFAULT_MODEL
    return _cached_model(model_id, temperature, max_tokens, thinking)
