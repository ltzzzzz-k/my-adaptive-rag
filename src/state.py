from typing import TypedDict
from langchain_core.documents import Document


class AgentState(TypedDict, total=False):
    """LangGraph 所有节点共享的状态笔记本"""
    question: str               # 用户最原始的提问
    current_query: str          # 当前拿去检索的词（改写后会更新它）
    route: str                  # 路由决定："rag" 或 "general"
    documents: list[Document]   # 经过 Rerank 过滤后留下的达标文档
    max_score: float            # Rerank 最高分（用于判断有没有查到靠谱资料）
    retry_count: int            # 已经改写重试了几次
    answer: str                 # 最终生成的回答
    is_faithful: bool           # 幻觉自检结果：True=忠实于原文，False=有编造
    verify_count: int           # 已经因幻觉重生成了几次



