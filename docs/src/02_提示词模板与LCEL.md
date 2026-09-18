# 第 2 章 · 提示词模板与 LCEL 管道

> **本章定位**：把「拼字符串」这个动作，升级为可复用、可测试、可组合的工程资产。
> **面向工程师的类比**：`Runnable` ≈ 函数式编程里的可组合算子；LCEL 的 `|` ≈ Shell 的管道 / Java 的 `Stream` 链式调用。

---

## 2.1 为什么不能直接拼字符串

先看一段「能跑但会烂」的典型代码：

```python
# ❌ 反模式：字符串拼接散落在业务逻辑里
def bad_way(user_input, language):
    return model.invoke(
        "你是一个翻译助手。请把下面的内容翻译成" + language + "：\n" + user_input
    ).content

# 问题清单：
#   1. 提示词与业务逻辑耦合，改文案要动业务代码
#   2. 无法测试：断言不了「拼出来的完整 prompt 长什么样」
#   3. 变量直接插入，用户输入可能突破指令边界（提示词注入）
#   4. 无法复用：第二个功能要用同一套规则，只能复制粘贴
```

对照一下工程师熟悉的世界：

| 传统开发 | 提示词工程 |
|---|---|
| SQL 裸拼字符串 → 用 MyBatis / JPA 管理 | 提示词裸拼 → 用 `ChatPromptTemplate` 管理 |
| 配置硬编码 → 抽到配置文件 | 提示词硬编码 → 抽到模板文件 |

原则完全一致：**把易变的东西从逻辑里抽出来。**

---

## 2.2 ChatPromptTemplate：提示词的模板引擎

### 前置：先拿到模型对象

本章后面所有单元都要用 `model` 这个变量。本教程把「模型从哪来」收敛到了 `common/model.py` 的一个工厂函数里——这样将来要换成公司内网网关，只需改这一个文件（这本身就是工程化的第一个示范）。

```python
from common.model import get_model

# temperature=0 表示输出尽量稳定，适合分类、抽取这类要求确定性结果的场景
model = get_model(temperature=0)
print(f"模型已就绪: {type(model).__name__}")
```

> `common/` 是本教程随附的公共代码包，作用是让各章节不重复定义同一批模型与工具。你在自己项目里也应当这样组织——**重复定义是教程最大的敌人**。

### 进入正题

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一名{role}，服务对象是{audience}。回答要求：{style}"),
    ("human", "{question}"),
])

# 模板本身是一个 Runnable，可以直接 invoke 得到「填好变量的消息数组」
filled = prompt.invoke({
    "role": "资深数据库架构师",
    "audience": "刚入职的初级工程师",
    "style": "多用类比，避免堆砌术语，控制在 200 字内",
    "question": "什么是分库分表？什么时候才需要做？",
})

print(f"返回类型: {type(filled).__name__}")
print(f"消息数量: {len(filled.messages)}\n")
for i, msg in enumerate(filled.messages, 1):
    print(f"--- 消息 {i} (role={msg.type}) ---")
    print(msg.content)
    print()
```

**注意这个设计**：模板 `invoke` 出来的不是字符串，而是**消息数组**。你可以在真正调用模型之前把它打印出来——这就是「可测试性」：

```python
# 单元测试友好：不花一分钱，就能断言 prompt 拼装是否正确
def test_prompt_rendering():
    rendered = prompt.invoke({
        "role": "助手", "audience": "用户", "style": "简洁", "question": "测试",
    })
    assert "资深数据库架构师" not in rendered.messages[0].content  # 变量已正确替换
    assert "助手" in rendered.messages[0].content
    return "断言通过：变量替换符合预期"

print(test_prompt_rendering())
```

> 💡 **这是本章最实用的一个技巧**：所有 prompt 都可以在没有 API Key 的环境下做单元测试。把「提示词渲染」纳入 CI，是团队协作中防止提示词被误改的有效手段。

---

## 2.3 MessagesPlaceholder：给历史消息留一个槽位

第 1 章我们手工拼历史，很笨。模板提供了标准做法——**占位符**：

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{topic}领域的专家助手，回答简洁准确。"),
    MessagesPlaceholder(variable_name="history"),   # ← 历史消息从这里注入
    ("human", "{input}"),
])

# 第一次对话：history 传空列表
history = []
msgs = chat_prompt.invoke({
    "topic": "分布式系统",
    "history": history,
    "input": "我在用 Raft 协议做选主。",
})
print("【渲染结果】")
for m in msgs.messages:
    print(f"  [{m.type}] {m.content}")
```

```python
# 第二轮：把上一轮的消息追加进 history
reply = model.invoke(msgs)
history.extend([HumanMessage("我在用 Raft 协议做选主。"), reply])

msgs2 = chat_prompt.invoke({
    "topic": "分布式系统",
    "history": history,
    "input": "我刚才提到的协议怎么处理网络分区？",
})
print("【第二轮渲染结果】")
for m in msgs2.messages:
    print(f"  [{m.type}] {str(m.content)[:60]}")

print("\n--- 模型回复 ---")
print(model.invoke(msgs2).content)
```

`MessagesPlaceholder` 是后续所有「多轮对话」实现的基础零件。第 6 章的自动记忆管理，本质就是框架帮你维护这个列表。

---

## 2.4 Few-shot：用示例代替解释

对于格式类、分类类任务，**给例子比讲道理有效得多**。这是提示词工程里性价比最高的技巧之一：

```python
from langchain_core.prompts import FewShotChatMessagePromptTemplate

# 每个示例是一组「输入 → 输出」，会被渲染成多轮对话
examples = [
    {"input": "这个功能点了没反应", "output": "bug | P1 | 功能无响应"},
    {"input": "希望支持导出为 PDF", "output": "feature | P3 | 新增导出能力"},
    {"input": "你们的产品太烂了", "output": "complaint | P2 | 用户情绪负面"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是工单分类器。严格按「类别 | 优先级 | 摘要」格式输出，不要任何解释。"),
    few_shot,                      # ← 示例自动展开为多轮对话
    ("human", "{input}"),
])

# 看看渲染后的完整 prompt 长什么样（这是理解 few-shot 的最好方式）
rendered = final_prompt.invoke({"input": "登录后跳转到空白页，所有人都这样"})
for m in rendered.messages:
    print(f"[{m.type:>6}] {m.content}")
```

```python
result = model.invoke(final_prompt.invoke({"input": "登录后跳转到空白页，所有人都这样"}))
print("模型输出:", result.content)
```

**为什么 few-shot 有效**：模型是做「模式匹配」的高手。给出 3 个格式一致的样例，它就能推断出你想要的输出结构，比用自然语言描述格式规则更可靠、更省 token。

---

## 2.5 LCEL：用管道符组合

现在把零件串起来。LCEL（LangChain Expression Language）用 `|` 表达数据流：

```python
from langchain_core.output_parsers import StrOutputParser

chain = final_prompt | model | StrOutputParser()

# 一次调用完成「渲染模板 → 调模型 → 提取纯文本」
output = chain.invoke({"input": "搜索功能搜出来全是无关结果"})
print(f"类型: {type(output).__name__}")
print(f"内容: {output}")
```

`|` 的行为和 Shell 管道一致：**左边组件的输出，作为右边组件的输入**。

| 组件 | 输入 | 输出 |
|---|---|---|
| `final_prompt` | `dict` | `ChatPromptValue`（消息数组） |
| `model` | 消息数组 | `AIMessage` |
| `StrOutputParser()` | `AIMessage` | `str` |

### 为什么值得用 LCEL

1. **可组合**：任何一段链条都是 `Runnable`，可以嵌进另一段链条
2. **自动并行**：`RunnableParallel` 里的分支会并发执行
3. **流式透明**：`chain.stream()` 会自动让流式能力穿透整条链
4. **可观测**：每个环节在 LangSmith 中都是一个可见的 span

> ⚠️ **版本提示**：LCEL 在 1.x 中依然是一等公民，用于构建**确定性流程**。
> 但如果你要构建的是「模型自主决策调用工具」的 Agent，请用第 4 章的 `create_agent`，而不是自己拼链条。
> 判断标准：**流程固定 → LCEL；流程由模型决定 → Agent。**

---

## 2.6 组合算子：把数据流分叉和合并

### RunnableParallel：一路输入，多路处理

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# 同一段用户反馈，同时做「情感分析」和「关键信息提取」
analyze = RunnableParallel(
    sentiment=(
        ChatPromptTemplate.from_template("用『正面/负面/中性』一个词回答这段反馈的情感倾向：{text}")
        | model
        | StrOutputParser()
    ),
    keywords=(
        ChatPromptTemplate.from_template("提取这段反馈的 3 个关键词，逗号分隔：{text}")
        | model
        | StrOutputParser()
    ),
    original=RunnablePassthrough(),     # 原样透传输入
)

result = analyze.invoke({"text": "新版本界面好看多了，但是加载速度明显变慢了，希望优化。"})

print("【情感】  ", result["sentiment"])
print("【关键词】", result["keywords"])
print("【原文】  ", result["original"]["text"])
```

两个分支是**并发执行**的，因此总耗时接近单次调用。

### RunnableLambda：把普通函数接入管道

任何 Python 函数都能变成链条的一环——这是 LangChain 与传统代码的接缝处：

```python
from langchain_core.runnables import RunnableLambda

def count_chars(text: str) -> dict:
    return {"length": len(text), "preview": text[:20]}

# 把普通函数提升为 Runnable
runnable_fn = RunnableLambda(count_chars)

# 可以单独调用
print(runnable_fn.invoke("Hello LangChain"))
```

```python
# 更实用的形态：在链条中做「后处理」
import json

def extract_json(text: str) -> dict:
    """容错解析：模型偶尔会带 markdown 围栏，这里统一清洗。"""
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"error": "解析失败", "raw": text[:100]}

robust_chain = (
    ChatPromptTemplate.from_template('返回 JSON：{{"lang": "语言名", "year": 年份}}，说明 {topic} 是哪一年问世的。只返回 JSON。')
    | model
    | StrOutputParser()
    | RunnableLambda(extract_json)
)

print(robust_chain.invoke({"topic": "Java 编程语言"}))
```

> ⚠️ 注意模板里的 `{{` 和 `}}`：`ChatPromptTemplate` 用 `{}` 表示变量，要输出字面量花括号必须转义成双写。这是新人高频踩的坑。
>
> 另外，**当需要严格结构时，请优先用第 1 章的 `with_structured_output`，而不是自己写 JSON 解析**。上面的 `RunnableLambda` 演示是为了说明组合能力，不代表这是最佳实践。

---

## 2.7 提示词的工程化管理：三个落地建议

提示词不是一次性代码，而是**需要随业务持续迭代的资产**。具备工程素养的团队通常会做这三件事：

**建议一：集中存放，不散落在业务代码里**

```python
# prompts.py —— 单一信息源
TICKET_TRIAGE_SYSTEM = """你是工单分类器。
分类规则：
  - bug: 功能异常、报错、不可用
  - feature: 新功能诉求
  - complaint: 情绪化投诉，无具体技术描述
输出格式：类别 | 优先级 | 一句话摘要"""

TRANSLATE_SYSTEM = """你是专业翻译，目标语言是 {target_lang}。
要求：保持原文语气，专有名词保留英文原文。"""
```

**建议二：必须版本化**

提示词改动对输出质量的影响，往往比代码改动更大。用 Git 管理并在 commit message 里写明「为什么改」，同时保留对应的评估用例。

**建议三：用评估集守住质量底线**

每次改提示词，跑一遍固定测试集（第 10 章会讲具体做法）。人工肉眼看几个 case 就发布，是线上事故的主要来源之一。

---

## 2.8 本章小结

| 组件 | 作用 | 关键点 |
|---|---|---|
| `ChatPromptTemplate` | 提示词模板 | 可 `invoke` 出消息数组，**可离线做单测** |
| `MessagesPlaceholder` | 历史消息槽位 | 多轮对话的标准实现方式 |
| `FewShotChatMessagePromptTemplate` | 示例驱动 | 格式/分类任务优于自然语言描述 |
| LCEL `\|` | 管道组合 | 流程固定用它，模型自主决策用 Agent |
| `RunnableParallel` | 并发分支 | 一入多出，自动并行 |
| `RunnableLambda` | 接入自定义函数 | 链条与业务代码的接缝 |

**下一章**：工具调用 —— 理解模型「请求执行函数」这一核心机制。这是从「聊天机器人」跨向「能干活的应用」的关键一步。
