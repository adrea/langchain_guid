# 第 7 章 · RAG：让模型用上你的私有知识

> **本章定位**：RAG 是企业落地 LLM 最高频的场景。本章从原理讲到工程实现，并给出可运行的完整链路。
> **一句话理解 RAG**：**把「让模型背下来」换成「开卷考试」。**

---

## 7.1 为什么需要 RAG：模型的三个知识盲区

大模型的知识来自训练数据，这带来三个无法回避的局限：

| 盲区 | 具体表现 | 例子 |
|---|---|---|
| **不知道私有知识** | 训练数据里没有你公司的内部文档 | 「我们平台为什么排除 advert_source 8/9？」 |
| **不知道近期事件** | 存在知识截止日期 | 「上周发布的新版本改了什么？」 |
| **无法精确溯源** | 说不清答案的依据在哪 | 合规要求必须给出出处 |

### 三种解决思路的对比

```text
方案一：微调（Fine-tuning）
    把知识"喂"进模型权重
    ❌ 成本高、更新慢（知识一改就要重训）、无法溯源

方案二：长上下文（把文档全塞进 prompt）
    简单粗暴
    ❌ 成本随文档量线性上涨、超上下文窗口就废了、检索精度反而下降

方案三：RAG（检索增强生成）  ← 本方案
    先检索相关片段，再让模型基于片段回答
    ✅ 成本可控、知识实时更新、可溯源、无需训练
```

**RAG 的工程本质**：把「知识的存储与检索」交给成熟的检索系统（你熟悉的数据库/搜索引擎），把「理解与表达」交给模型。**各司其职。**

用工程师的话说：

```text
不用 RAG：  model.ask("我们平台的利用率口径是什么")
            → 模型：没听说过这个平台。（或者更糟：编造一个口径）

用 RAG：    ① 检索：找到文档中关于「利用率」的段落
            ② 增强：把该段落拼进 prompt
            ③ 生成：模型基于这段内容作答
            → 模型：利用率 = 有效竞价请求数 / 总请求数 × 100%，其中……（附出处）
```

---

## 7.2 RAG 的五步链路

```text
【离线索引阶段】—— 一次性，文档更新时重跑
  ① Load（加载）     : PDF/MD/网页 → Document 对象
  ② Split（切分）    : 长文档 → 语义完整的小片段 chunk
  ③ Embed（向量化）  : chunk → 高维向量（语义坐标）
  ④ Store（存储）    : 向量 + 原文 + 元数据 → 向量库

【在线检索阶段】—— 每次提问时执行
  ⑤ Retrieve（检索） : 问题向量化 → 找最相似的 top-k 个 chunk
        ↓
  ⑥ Generate（生成） : 把 chunk 拼进 prompt → 模型作答
```

**理解 Embedding 的关键直觉**：

向量化的作用是把「语义相似」变成「几何距离近」。文字不同但意思相近的两句话，在向量空间里距离很近：

```text
"利用率怎么算"        → [0.12, -0.34, 0.88, ...]
"Utilization 口径"    → [0.11, -0.31, 0.85, ...]   ← 距离很近（语义相同）
"今天天气怎么样"       → [-0.75, 0.42, -0.13, ...]  ← 距离很远（语义无关）
```

这就是为什么 RAG 能「理解」你的问题而不是只做关键词匹配——**它是按语义检索的**。

---

## 7.3 第一步：加载文档

```python
from pathlib import Path
from langchain_core.documents import Document

# 读取 Markdown 文档（真实项目可能是 PDF、Word、网页、数据库）
kb_path = PROJECT_ROOT / "data" / "知识库_星海数据平台.md"
raw_text = kb_path.read_text(encoding="utf-8")

print(f"文档路径: {kb_path.name}")
print(f"文档长度: {len(raw_text)} 字符")
print(f"前 200 字符预览:\n{raw_text[:200]}")
```

真实项目用 Loader 统一处理各种格式（需要额外安装 `langchain-community` / `pypdf` 等）：

```python
# 各种格式的加载方式（生产用法，本教程环境未安装这些包，故不执行）
#
#   from langchain_community.document_loaders import PyPDFLoader      # PDF
#   from langchain_community.document_loaders import Docx2txtLoader   # Word
#   from langchain_community.document_loaders import UnstructuredMarkdownLoader
#   from langchain_community.document_loaders import WebBaseLoader    # 网页
#
#   docs = PyPDFLoader("员工手册.pdf").load()
#   → 返回 list[Document]，每个 Document 有 page_content 和 metadata
print("Loader 的统一契约：任何格式 → list[Document]")
```

`Document` 是 RAG 链路中流转的标准数据单元，只有两个字段：

| 字段 | 内容 | 用途 |
|---|---|---|
| `page_content` | 文本内容 | 用于向量化与生成 |
| `metadata` | 字典（来源、页码、标题…） | 用于**过滤**与**溯源** |

> 💡 **metadata 是被严重低估的设计要素**。它让你能实现「只检索本部门文档」「按更新时间过滤」这类权限与时效控制，也是回答时标注出处的数据来源。**做 RAG 一定要在切分时就填好 metadata。**

---

## 7.4 第二步：切分（Split）—— 最容易出错的一步

为什么要切分？两个原因：

1. **检索精度**：整篇文档作为一个向量，语义太笼统，检索出来也不知道是哪一段相关
2. **上下文预算**：不可能把整篇文档塞进 prompt

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,        # 每个片段的字符数上限
    chunk_overlap=80,      # 相邻片段的重叠字符数
    separators=["\n## ", "\n### ", "\n\n", "\n", "。", " ", ""],   # 递归分割的优先级
)

# 先转成 Document，再切分（这样能保留 metadata）
base_doc = Document(page_content=raw_text, metadata={"source": kb_path.name})
chunks = splitter.split_documents([base_doc])

print(f"切分结果: {len(chunks)} 个片段")
print(f"平均长度: {sum(len(c.page_content) for c in chunks) // len(chunks)} 字符")
print(f"最短/最长: {min(len(c.page_content) for c in chunks)} / {max(len(c.page_content) for c in chunks)} 字符")

print("\n--- 前 3 个片段预览 ---")
for i, c in enumerate(chunks[:3]):
    print(f"\n[片段 {i}] len={len(c.page_content)}")
    print(c.page_content[:150])
```

### `separators` 这个参数是中文场景的关键

默认分隔符是 `["\n\n", "\n", " ", ""]`，对中文效果不好。**推荐按文档结构层级排列**：

```text
["\n## ", "\n### ", "\n\n", "\n", "。", " ", ""]
   ↑ 先按二级标题切，再按三级标题，再按段落、句子
```

这样切出来的片段更可能保留完整的小节语义。

### chunk_size 怎么定？没有标准答案，但有办法验证

| 场景 | 建议范围 | 理由 |
|---|---|---|
| 结构化 FAQ / 手册 | 200~400 字符 | 一问一答本身就短 |
| 技术文档、规范 | 400~800 字符 | 需要保留小节完整性 |
| 长篇文章、报告 | 800~1500 字符 | 段落级语义单元 |

**验证方法**（比调参更重要）：

```python
def evaluate_chunking(splitter, doc, test_questions):
    """切分质量的自检：用已知问题测试能否召回正确片段。"""
    test_chunks = splitter.split_documents([doc])
    print(f"当前配置切出 {len(test_chunks)} 个片段\n")

    for q, expected_kw in test_questions:
        hits = [
            i for i, c in enumerate(test_chunks)
            if expected_kw in c.page_content
        ]
        status = "✅ 命中" if hits else "❌ 未命中（切分把关键内容割裂了）"
        print(f"  {status}  「{q}」 → 关键词 '{expected_kw}' 出现在片段 {hits}")

    return test_chunks


test_cases = [
    ("利用率怎么算", "有效竞价请求数"),
    ("为什么排除 8 和 9", "advert_source"),
    ("Redis 连接不上怎么办", "protocol=2"),
]

_ = evaluate_chunking(splitter, base_doc, test_cases)
```

**如果关键词命中但检索仍不理想，说明问题在 embedding 或检索策略；如果关键词就没命中，说明是切分把信息割裂了。** 这个区分能帮你快速定位问题层次。

---

## 7.5 第三步：向量化（Embed）—— 理解接口契约

现在需要一个 Embedding 模型把文本转成向量。

> ⚠️ **本教程的一个务实取舍**：
> 主流做法是调用 embedding API（OpenAI、智谱、BGE 等）或本地部署模型（`sentence-transformers`）。
> 但前者需要额外密钥，后者需要下载数百 MB 模型权重且依赖 PyTorch（约 2GB）。
> 为了让本章**完全离线可运行**，下面自己实现一个轻量 Embeddings 类。
>
> **请重点看它展示了什么**：实现 LangChain 的 Embeddings 接口只需要两个方法。理解了这一点，切换任何embedding 服务都是改 10 行代码的事。

```python
import hashlib
import math

from langchain_core.embeddings import Embeddings


class CharNgramEmbeddings(Embeddings):
    """基于字符 n-gram 哈希的轻量向量化（教学用，零依赖、离线可跑）。

    原理：
        把文本切成 1-gram 和 2-gram 字符片段，对每个片段做哈希映射到固定维度，
        累加计数后做 L2 归一化。这样「共享更多字词片段」的文本，
        向量方向更接近，余弦相似度更高。

    局限（必须了解）：
        · 它捕捉的是「字面重合」，不是「语义相似」
        · 同义词、改写句无法召回（真正的 embedding 模型可以）
        · 因此它只适合演示链路，不能用于生产
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vectorize(self, text: str) -> list[float]:
        normalized = "".join(ch for ch in text.lower() if not ch.isspace())
        if not normalized:
            return [0.0] * self.dim

        # 提取 1-gram 与 2-gram 片段，2-gram 权重更高（信息量更大）
        grams: list[tuple[str, float]] = [(ch, 1.0) for ch in normalized]
        grams += [(normalized[i:i + 2], 1.8) for i in range(len(normalized) - 1)]

        vec = [0.0] * self.dim
        for gram, weight in grams:
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            # 用哈希的另一位决定符号，减少哈希碰撞造成的偏差
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    # ↓↓↓ LangChain Embeddings 接口要求实现的两个方法 ↓↓↓
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """文档向量化（索引阶段用）。"""
        return [self._vectorize(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """查询向量化（检索阶段用）。"""
        return self._vectorize(text)


embeddings = CharNgramEmbeddings(dim=512)
print(f"Embeddings 对象: {type(embeddings).__name__}")
print(f"向量维度: {len(embeddings.embed_query('测试'))}")
print(f"\nEmbeddings 接口只有两个方法：embed_documents / embed_query")
print("→ 生产环境换用真实模型时，改的只是这两个方法的实现")
```

### 生产环境的真实写法

```python
# 方案 A：调用 API（智谱、OpenAI、公司内部网关）
#   from langchain_openai import OpenAIEmbeddings
#   embeddings = OpenAIEmbeddings(
#       model="text-embedding-3-small",
#       base_url="https://your-internal-gateway/v1",   # 内网网关也能用
#   )

# 方案 B：本地部署（数据不出内网，适合涉密场景）
#   from langchain_huggingface import HuggingFaceEmbeddings
#   embeddings = HuggingFaceEmbeddings(
#       model_name="BAAI/bge-m3",                      # 中文效果优秀的开源模型
#       model_kwargs={"device": "cpu"},
#   )

print("生产选型要点：")
print("  1. 中文场景优先选 BGE 系列（bge-m3 / bge-large-zh）")
print("  2. 涉密数据必须本地部署，不能走外部 API")
print("  3. 索引与查询必须用同一个 embedding 模型（换模型要全量重建索引）")
```

> ⚠️ **一条血泪经验**：**索引和查询必须使用同一个 embedding 模型。**
> 中途换模型而不重建索引，会导致检索结果完全错乱——但系统不会报错，只是「答案质量悄悄变差」。这是最难排查的 RAG 故障类型之一。

---

## 7.6 第四步：存入向量库并检索

```python
from langchain_core.vectorstores import InMemoryVectorStore

# 建索引：对每个 chunk 计算向量并存入
vector_store = InMemoryVectorStore(embedding=embeddings)
vector_store.add_documents(chunks)

print(f"向量库已建立，共索引 {len(chunks)} 个片段")

# 创建检索器
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}          # 返回最相似的 3 个片段
)
print(f"检索器类型: {type(retriever).__name__}")
```

现在试试检索效果：

```python
def show_retrieval(query: str, k: int = 3):
    """展示检索结果和相似度分数。"""
    print("=" * 68)
    print(f"  查询: {query}")
    print("=" * 68)

    results = vector_store.similarity_search_with_score(query, k=k)
    for i, (doc, score) in enumerate(results, 1):
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"\n  [{i}] 相似度={score:.4f}  来源={doc.metadata.get('source', '?')}")
        print(f"      {preview}...")
    return results


_ = show_retrieval("平台的利用率是怎么定义的？")
```

再试几个不同类型的问题，观察检索是否合理：

```python
for q in [
    "数据延迟了怎么办",
    "Redis 连不上是什么原因",
    "什么时候不能上线",
    "有哪些收入任务需要回收",
]:
    results = vector_store.similarity_search_with_score(q, k=1)
    doc, score = results[0]
    top_line = doc.page_content.strip().split("\n")[0][:60]
    print(f"  Q: {q}")
    print(f"     → (score={score:.3f}) {top_line}\n")
```

> ✅ **这就是 RAG 的检索部分在工作。** 注意它找出来的是「包含相关内容的最小片段」，而不是整篇文档——这正是切分的价值。

---

## 7.7 第五步：把检索结果交给模型生成答案

先准备模型（前面都是离线索引阶段，用不到模型；从这一步开始才需要）：

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "deepseek:deepseek-flash",
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},   # 关闭思考模式，见第 0 章说明
)
print("模型就绪")
```

```python
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


def format_docs(docs) -> str:
    """把检索到的片段格式化成带编号的上下文。"""
    return "\n\n".join(
        f"[片段 {i}]\n{doc.page_content}"
        for i, doc in enumerate(docs, 1)
    )


rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是星海数据平台的技术支持助手。

回答规则：
1. 只依据下面提供的【参考资料】回答，不要使用你自己的先验知识
2. 如果参考资料中没有相关信息，明确回答「知识库中未找到相关信息」，绝不编造
3. 回答末尾用「依据：片段 N」的格式标注来源
4. 保持简洁，直接给出结论和关键步骤

【参考资料】
{context}"""),
    ("human", "{question}"),
])

# 用 LCEL 组装完整 RAG 链
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | model
    | StrOutputParser()
)

answer = rag_chain.invoke("我们平台的利用率是怎么计算的？")
print(answer)
```

再测一个「知识库里没有」的问题，验证它会不会编造——**这是 RAG 系统最重要的质量指标之一**：

```python
answer_no_info = rag_chain.invoke("请介绍一下我们公司的人工智能伦理委员会章程")
print(answer_no_info)
```

```python
# 一个真实存在、需要跨片段综合的问题
answer_complex = rag_chain.invoke("Redis 连接失败该怎么排查？")
print(answer_complex)
```

**关键观察**：第三个回答应该包含了 `protocol=2` 这个具体结论。**这个知识不在模型的训练数据里**——是 RAG 从你的文档里检索出来的。这就是 RAG 的全部价值。

---

## 7.8 两种 RAG 架构：Chain 还是 Agent

上面我们用的是 **RAG Chain**：流程固定（永远先检索、再生成）。

但有些问题不需要检索（比如「你好」），有些需要多轮检索（比如「对比 A 和 B 两件事」）。这时用 **Agentic RAG**：

```python
from langchain.agents import create_agent
from langchain.tools import tool as lc_tool

# 把检索器包装成工具，交给 Agent 自主决定何时调用
@lc_tool
def search_knowledge_base(query: str) -> str:
    """搜索星海数据平台的内部知识库。

    当用户询问平台架构、数据口径、故障处理、数据回收流程、
    开发规范等内部信息时使用此工具。
    不要用于寒暄或与平台无关的问题。
    """
    docs = retriever.invoke(query)
    if not docs:
        return "知识库中未找到相关信息。"
    return "\n\n".join(
        f"[来源: {d.metadata.get('source', '未知')}]\n{d.page_content}"
        for d in docs
    )


rag_agent = create_agent(
    model=model,
    tools=[search_knowledge_base],
    system_prompt="""你是星海数据平台的技术支持助手。

工作原则：
- 涉及平台内部信息的问题，必须先调用 search_knowledge_base 检索，不要凭记忆回答
- 检索结果中没有的内容，如实告知「知识库中未找到」，绝不编造
- 寒暄、闲聊类问题无需检索，直接友好回应""",
)
```

```python
# 需要检索的问题 → Agent 会调用工具
r1 = rag_agent.invoke({"messages": [{"role": "user", "content": "数据延迟超过 30 分钟我该做什么？"}]})
print("【需要检索】")
print(r1["messages"][-1].content)
```

```python
# 不需要检索的问题 → Agent 直接回答，省一次检索开销
r2 = rag_agent.invoke({"messages": [{"role": "user", "content": "你好，你是谁？"}]})
print("【不需要检索】")
print(r2["messages"][-1].content)

# 看看 Agent 实际调用了什么
tool_calls = [c["name"] for m in r2["messages"] for c in (getattr(m, "tool_calls", None) or [])]
print(f"\n本轮工具调用: {tool_calls or '(无调用，直接回答)'}")
```

### 两种架构的取舍

| 维度 | RAG Chain | Agentic RAG |
|---|---|---|
| 流程 | 固定：必检索 | 模型自主决定 |
| 成本 | 稳定（1 次模型 + 1 次检索） | 波动（可能 1~5 次往返） |
| 灵活性 | 低（寒暄也要检索） | 高（可综合多轮检索） |
| 可预测性 | 高，易测试 | 低，需更多评估 |
| 适用 | FAQ、文档问答、固定流程 | 复杂助手、多步骤研究 |

**建议**：**先用 RAG Chain 把业务跑通**，它的确定性和可测试性对初期迭代非常重要。等确实遇到「流程必须灵活」的需求，再升级到 Agentic RAG。

---

## 7.9 RAG 的质量优化清单

RAG 上线只是开始，真正的工作在调优。按优先级排列：

| 优先级 | 优化点 | 做法 |
|---|---|---|
| **P0** | 切分策略 | 按文档结构调整 separators；用第 7.4 节的测试方法验证 |
| **P0** | 提示词约束 | 明确「只依据参考资料」「不知道就说不知道」 |
| **P1** | 检索数量 k | 太小漏召回，太大引入噪声（一般 3~6 起步，用评估集调） |
| **P1** | metadata 过滤 | 按部门/时间/文档类型缩小检索范围 |
| **P2** | 混合检索 | 向量检索 + BM25 关键词检索融合（对专有名词效果显著） |
| **P2** | Rerank 重排 | 先召回 20 条，用重排模型精选 3 条 |
| **P3** | 查询改写 | 让模型先把口语化问题改写成检索友好的形式 |

### 一个反直觉但重要的发现

**RAG 效果不好时，绝大多数问题出在检索（召回），而不是生成。**

工程师的直觉通常是「换个更强的模型」，但实际经验是：**检索没找到正确内容，再强的模型也只能编造**。

诊断顺序应该是：

```text
答案不对
  ↓
先看检索结果对不对（打印 chunks）
  ├─ 检索结果里就没有正确内容 → 问题在切分 / embedding / k 值   ← 80% 的情况
  └─ 检索结果正确，答案仍不对 → 问题在提示词 / 模型能力         ← 20% 的情况
```

这个诊断路径能帮你节省大量时间。**永远先查检索，再查生成。**

---

## 7.10 本章小结

| 环节 | 关键结论 |
|---|---|
| 为什么用 RAG | 私有知识 + 实时性 + 可溯源，且无需训练、成本可控 |
| 链路 | Load → Split → Embed → Store → Retrieve → Generate |
| 切分 | **最容易出错的一步**；中文必须自定义 separators；用测试验证 |
| Embedding | 接口只需两个方法；**索引与查询必须同模型** |
| 检索 | `as_retriever(search_kwargs={"k": 3})`，k 值需要调优 |
| 两种架构 | Chain（固定、可测）优先，Agentic（自主、灵活）按需升级 |
| 排错顺序 | **先查检索，再查生成** |

**下一章**：流式输出与可观测性 —— 让用户看到「正在生成」，以及如何在出问题时看清每一步发生了什么。
