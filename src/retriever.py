import jieba
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from src.ingest import load_vectorstore
import httpx
from src.config import settings


def bm25_search(docs: list[Document], query: str, k: int = 3) -> list[Document]:
    """用 jieba 分词 + BM25 做关键词检索，返回前 k 块"""
    # 1. 把每块文档的正文切成词列表
    tokenized_corpus = [jieba.lcut(doc.page_content) for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)

    # 2. 把用户问题也切成词，给库里每块文档打关键词分
    tokenized_query = jieba.lcut(query)
    scores = bm25.get_scores(tokenized_query)

    # 3. 把 (分数, 文档) 拉拉链配对，按分数从高到低排，取前 k 块
    scored_docs = list(zip(scores, docs))
    scored_docs.sort(key=lambda item: item[0], reverse=True)
    return [doc for score, doc in scored_docs[:k]]


def rrf_fusion(
    vector_docs: list[Document],
    bm25_docs: list[Document],
    k_constant: int = 60,
) -> list[Document]:
    """用 RRF 倒数排名公式，把向量榜和 BM25 榜合并去重成一张总榜"""
    score_map: dict[str, float] = {}   # 文档正文 -> 累计 RRF 总分
    doc_map: dict[str, Document] = {}  # 文档正文 -> 对应的 Document 对象

    # 依次遍历两份榜单，按名次累加 1 / (60 + 名次)
    for result_list in [vector_docs, bm25_docs]:
        for rank, doc in enumerate(result_list, start=1):
            key = doc.page_content
            doc_map[key] = doc
            score_map[key] = score_map.get(key, 0.0) + 1.0 / (k_constant + rank)

    # 按累计 RRF 总分从高到低排出总榜
    sorted_keys = sorted(score_map, key=lambda key: score_map[key], reverse=True)
    return [doc_map[key] for key in sorted_keys]


def hybrid_search(query: str, top_k: int = 3) -> list[Document]:
    """混合检索入口：向量召回 + BM25 召回 -> RRF 融合"""
    vs = load_vectorstore()
    if vs is None:
        return []

    # 1. 向量检索（懂语义）
    vector_docs = vs.similarity_search(query, k=top_k)

    # 2. 直接从 FAISS 内部把所有已存文档取出来做 BM25（不用额外存一份数据！）
    all_docs = list(vs.docstore._dict.values())
    bm25_docs = bm25_search(all_docs, query, k=top_k)

    # 3. RRF 合并去重
    return rrf_fusion(vector_docs, bm25_docs)


def rerank_documents(
    query: str,
    docs: list[Document],
    top_n: int = 3,
) -> list[tuple[Document, float]]:
    """调用硅基流动 Rerank 接口，给候选文档精排打分，返回 [(文档, 分数), ...]"""
    if not docs:
        return []

    url = f"{settings.SILICONFLOW_BASE_URL}/rerank"
    headers = {
        "Authorization": f"Bearer {settings.SILICONFLOW_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.RERANK_MODEL,
        "query": query,
        "documents": [doc.page_content for doc in docs],
        "top_n": min(top_n, len(docs)),
        "return_documents": False,
    }

    response = httpx.post(url, headers=headers, json=payload, timeout=30.0)
    response.raise_for_status()
    data = response.json()

    ranked: list[tuple[Document, float]] = []
    for item in data["results"]:
        doc = docs[item["index"]]
        score = float(item["relevance_score"])
        ranked.append((doc, score))
    return ranked


def retrieve_with_rerank(
    query: str,
    coarse_k: int = 6,
    top_n: int = 3,
) -> list[tuple[Document, float]]:
    """完整两阶段检索入口：粗排 (向量+BM25+RRF) -> 精排 (Rerank)"""
    candidates = hybrid_search(query, top_k=coarse_k)
    return rerank_documents(query, candidates, top_n=top_n)


if __name__ == "__main__":
    # 故意同时测 1 个相关问题 + 1 个库里完全没有的无关问题！
    for q in ["SyncCore-X7 故障了打哪个分机号？", "今天北京天气怎么样？"]:
        print(f"\n================ 问题：{q} ================")
        results = retrieve_with_rerank(q, coarse_k=6, top_n=2)
        for rank, (doc, score) in enumerate(results, start=1):
            print(f"第 {rank} 名 | Rerank得分: {score:.4f} | 块号: {doc.metadata['chunk_id']}")
            print(doc.page_content[:80].replace("\n", " "), "...\n")