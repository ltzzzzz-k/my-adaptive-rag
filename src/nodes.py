from src.config import settings
from src.llm import get_llm, RouteDecision
from src.retriever import retrieve_with_rerank
from src.state import AgentState
from src.llm import get_llm, RouteDecision, HallucinationCheck


def route_node(state: AgentState) -> dict:
    """节点 1：意图路由，决定走知识库 ('rag') 还是直接聊 ('general')"""
    question = state["question"]
    llm = get_llm(temperature=0.0)
    router_llm = llm.with_structured_output(RouteDecision, method="function_calling")

    decision = router_llm.invoke(
        f"请判断下面用户问题应该走哪条路线：\n问题：{question}"
    )
    print(f"[route_node] 路由={decision.route} | 理由={decision.reason}")

    return {
        "route": decision.route,
        "current_query": question,
        "retry_count": 0,
        "verify_count": 0,
    }


def general_llm_node(state: AgentState) -> dict:
    """节点 2A：普通闲聊或通用常识，直接由 DeepSeek 回答"""
    llm = get_llm(temperature=0.7)
    res = llm.invoke(state["question"])
    print("[general_llm_node] 已通过通用模型生成回答")
    return {"answer": res.content}


def retrieve_node(state: AgentState) -> dict:
    """节点 2B：混合检索 + Rerank 精排，只留下高于及格线的文档"""
    query = state["current_query"]
    ranked = retrieve_with_rerank(query, coarse_k=10, top_n=3)

    if not ranked:
        print("[retrieve_node] 知识库为空，未检索到文档")
        return {"documents": [], "max_score": 0.0}

    max_score = ranked[0][1]
    good_docs = [doc for doc, score in ranked if score >= settings.RERANK_THRESHOLD]
    print(f"[retrieve_node] 最高分={max_score:.4f} | 达标文档数={len(good_docs)}")

    return {
        "documents": good_docs,
        "max_score": max_score,
    }


def rewrite_node(state: AgentState) -> dict:
    """节点 3：查不到及格文档时，改写检索词并把重试次数 +1"""
    old_query = state["current_query"]
    retry_count = state.get("retry_count", 0) + 1

    llm = get_llm(temperature=0.0)
    prompt = (
        f"原始用户问题：{state['question']}\n"
        f"上一次检索词：{old_query}\n"
        "上一次在企业知识库里没查到相关文档。请换一种更正式、更适合关键词和向量检索的说法重写检索词，"
        "只输出改写后的检索词本身，不要输出任何解释。"
    )
    res = llm.invoke(prompt)
    new_query = res.content.strip()
    print(f"[rewrite_node] 第 {retry_count} 次改写：{old_query} -> {new_query}")

    return {
        "current_query": new_query,
        "retry_count": retry_count,
    }


def generate_node(state: AgentState) -> dict:
    """节点 4：根据达标文档生成带来源的回答；若无资料则诚实拒答"""
    docs = state.get("documents", [])
    if not docs:
        print("[generate_node] 无达标文档，触发诚实拒答")
        return {"answer": "抱歉，在当前知识库中未找到与您问题直接相关的资料。"}

    # 把所有达标文档拼成带编号和来源的参考上下文
    context_parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "未知文档")
        chunk_id = doc.metadata.get("chunk_id", "?")
        context_parts.append(f"[{i}] (来源: {source}, 块号: {chunk_id})\n{doc.page_content}")
    context = "\n\n".join(context_parts)

    llm = get_llm(temperature=0.2)
    prompt = (
        "你是一个严谨的企业知识库助手。请【严格只根据】下面的参考资料回答用户问题，"
        "禁止编造资料里没有的信息，并在回答末尾注明参考来源。\n\n"
        f"参考资料：\n{context}\n\n"
        f"用户问题：{state['question']}"
    )
    res = llm.invoke(prompt)
    print("[generate_node] 已基于参考资料生成回答")
    return {"answer": res.content}


def verify_node(state: AgentState) -> dict:
    """节点 5：幻觉自检，核对回答是否完全忠实于参考资料"""
    docs = state.get("documents", [])
    verify_count = state.get("verify_count", 0) + 1

    # 如果是无资料拒答，直接放行，不用浪费钱查幻觉
    if not docs:
        return {"is_faithful": True, "verify_count": verify_count}

    context = "\n\n".join(doc.page_content for doc in docs)
    llm = get_llm(temperature=0.0)
    checker_llm = llm.with_structured_output(HallucinationCheck, method="function_calling")

    check = checker_llm.invoke(
        f"参考资料：\n{context}\n\n"
        f"待检查的回答：\n{state['answer']}\n\n"
        "请严格核对上述回答是否完全基于参考资料，没有任何无中生有的编造。"
    )
    print(f"[verify_node] 第 {verify_count} 次自检 | 忠实={check.is_faithful} | 理由={check.reason}")

    return {
        "is_faithful": check.is_faithful,
        "verify_count": verify_count,
    }


if __name__ == "__main__":
    state: AgentState = {"question": "SyncCore-X7 故障了打哪个分机号？"}

    for node_func in [route_node, retrieve_node, generate_node, verify_node]:
        patch = node_func(state)
        state.update(patch)

    print("\n================ 最终回答 ================")
    print(state["answer"])
    print(f"\n幻觉自检结果：is_faithful = {state['is_faithful']}")