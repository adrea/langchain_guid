"""RAG 组件：把知识库构建过程封装成两个函数供后续章节复用。

第 7 章会详细讲解这里的每一步原理；第 9 章的综合实战直接调用本模块。

包含：
    CharNgramEmbeddings —— 一个零依赖、离线可运行的轻量向量化实现
    build_vector_store  —— 加载文档 → 切分 → 向量化 → 建库
    build_retriever     —— 在向量库之上创建检索器
    build_retriever_tool—— 把检索器包装成 Agent 可用的工具
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


class CharNgramEmbeddings(Embeddings):
    """基于字符 n-gram 哈希的轻量向量化（教学用，零依赖、完全离线）。

    原理：把文本切成 1-gram 与 2-gram 字符片段，哈希映射到固定维度后累加、
    L2 归一化。共享更多字词片段的文本，向量方向更接近。

    局限：捕捉的是「字面重合」而非「语义相似」，同义词无法召回。
        因此仅适合演示链路，生产环境请替换为真实 embedding 模型：

            # 调用 API
            from langchain_openai import OpenAIEmbeddings
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small",
                                          base_url="https://your-gateway/v1")

            # 本地部署（涉密场景）
            from langchain_huggingface import HuggingFaceEmbeddings
            embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vectorize(self, text: str) -> list[float]:
        normalized = "".join(ch for ch in text.lower() if not ch.isspace())
        if not normalized:
            return [0.0] * self.dim

        grams: list[tuple[str, float]] = [(ch, 1.0) for ch in normalized]
        grams += [(normalized[i : i + 2], 1.8) for i in range(len(normalized) - 1)]

        vec = [0.0] * self.dim
        for gram, weight in grams:
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vectorize(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vectorize(text)


#: 默认知识库文档（相对项目根目录）
DEFAULT_KB = "data/知识库_星海数据平台.md"


def find_project_root() -> Path:
    """向上查找包含 .env 的项目根目录。"""
    here = Path(__file__).resolve().parent
    for candidate in [Path.cwd(), *Path.cwd().parents, here, *here.parents]:
        if (candidate / ".env").exists():
            return candidate
    return here.parent


def _split(kb_content: str, source_name: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
        separators=["\n## ", "\n### ", "\n\n", "\n", "。", " ", ""],
    )
    base_doc = Document(page_content=kb_content, metadata={"source": source_name})
    return splitter.split_documents([base_doc])


@lru_cache(maxsize=4)
def build_vector_store(kb_path: str | None = None):
    """构建内存向量库（带缓存，同一进程内只建一次）。"""
    from langchain_core.vectorstores import InMemoryVectorStore

    root = find_project_root()
    path = Path(kb_path) if kb_path else root / DEFAULT_KB
    content = path.read_text(encoding="utf-8")

    chunks = _split(content, path.name)
    store = InMemoryVectorStore(embedding=CharNgramEmbeddings(dim=512))
    store.add_documents(chunks)
    return store


def build_retriever(k: int = 3, kb_path: str | None = None):
    """创建检索器。"""
    return build_vector_store(kb_path).as_retriever(search_kwargs={"k": k})


def build_retriever_tool(k: int = 3):
    """把检索器包装成 Agent 工具。"""
    from langchain_core.tools import tool

    retriever = build_retriever(k=k)

    @tool
    def search_knowledge_base(query: str) -> str:
        """搜索「星海数据平台」的内部知识库。

        知识库内容涵盖：平台架构与组件选型、数据口径定义（利用率/eCPM）、
        故障处理手册、数据回收流程、开发规范、常见问题。

        当用户询问该平台的任何内部信息时使用此工具。
        不要用于寒暄、闲聊或与平台无关的问题。
        """
        docs = retriever.invoke(query)
        if not docs:
            return "知识库中未找到相关信息。"
        return "\n\n".join(
            f"[来源: {d.metadata.get('source', '未知')}]\n{d.page_content}"
            for d in docs
        )

    return search_knowledge_base
