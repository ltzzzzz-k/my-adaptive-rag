import sqlite3
from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from src.config import settings
from src.state import AgentState
from src.nodes import (
    route_node,
    general_llm_node,
    retrieve_node,
    rewrite_node,
    generate_node,
    verify_node,
)


# ==================== 3 个十字路口“交警函数” ====================

def decide_after_route(state: AgentState) -> Literal["retrieve", "general_llm"]:
    """岔路 1：根据意图路由结果，决定去查知识库还是直接闲聊"""
    if state.get("route") == "rag":
        return "retrieve"
    return "general_llm"


def decide_after_retrieve(state: AgentState) -> Literal["generate", "rewrite"]:
    """岔路 2：看 Rerank 最高分是否达标；不达标且没超重试上限就去改写，否则熔断进生成"""
    max_score = state.get("max_score", 0.0)
    retry_count = state.get("retry_count", 0)

    if max_score >= settings.RERANK_THRESHOLD:
        return "generate"
    if retry_count >= settings.MAX_RETRIES:
        print(f"[熔断保护] 已改写 {retry_count} 次仍无达标文档，停止重试并转入拒答")
        return "generate"
    return "rewrite"


def decide_after_verify(state: AgentState) -> Literal["end", "generate"]:
    """岔路 3：幻觉自检通过（或已重生成过一次熔断）则结束，否则打回重写"""
    is_faithful = state.get("is_faithful", True)
    verify_count = state.get("verify_count", 0)

    if is_faithful or verify_count >= 2:
        return "end"
    print("[幻觉退回] 检测到编造内容，退回 generate 节点重新生成")
    return "generate"


# ==================== 组装并编译 LangGraph 状态图 ====================

def build_graph():
    """构建并返回带 SQLite 存档器的完整 Adaptive RAG 图"""
    workflow = StateGraph(AgentState)

    # 1. 注册 6 个节点
    workflow.add_node("route", route_node)
    workflow.add_node("general_llm", general_llm_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("verify", verify_node)

    # 2. 连普通固定边
    workflow.add_edge(START, "route")
    workflow.add_edge("general_llm", END)
    workflow.add_edge("rewrite", "retrieve")   # 改写完后，必须绕回去重新检索！
    workflow.add_edge("generate", "verify")    # 生成完后，必须经过幻觉自检！

    # 3. 连 3 处条件岔路边
    workflow.add_conditional_edges(
        "route",
        decide_after_route,
        {"retrieve": "retrieve", "general_llm": "general_llm"},
    )
    workflow.add_conditional_edges(
        "retrieve",
        decide_after_retrieve,
        {"generate": "generate", "rewrite": "rewrite"},
    )
    workflow.add_conditional_edges(
        "verify",
        decide_after_verify,
        {"end": END, "generate": "generate"},
    )

    # 4. 接入本地 SQLite 存档器并编译
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    db_path = settings.DATA_DIR / "checkpoints.db"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    return workflow.compile(checkpointer=checkpointer)


# 导出一个全局编译好的图对象，方便后面 FastAPI 和评测脚本直接导入使用
app_graph = build_graph()


if __name__ == "__main__":
    # 一次性验收 3 条完全不同的路线！
    test_cases = [
        ("session_1", "你好，用一句话解释什么是 Docker"),            # 预期：闲聊快车道
        ("session_2", "SyncCore-X7 故障了打哪个分机号？"),            # 预期：知识库精准命中 + 自检通过
        ("session_3", "星辰科技员工的年终奖怎么发？"),                 # 预期：库里没有 -> 改写2次 -> 熔断拒答！
    ]

    for thread_id, q in test_cases:
        print(f"\n==================== 测试 [{thread_id}]：{q} ====================")
        config = {"configurable": {"thread_id": thread_id}}
        final_state = app_graph.invoke({"question": q}, config=config)
        print("最终回答：\n", final_state["answer"])