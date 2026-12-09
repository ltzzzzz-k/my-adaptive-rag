import json
import time
from pathlib import Path
from pydantic import BaseModel, Field

from src.llm import get_llm
from src.ingest import load_vectorstore
from src.graph import app_graph


class EvalJudgment(BaseModel):
    """自动阅卷老师的结构化打分结果"""
    is_correct: bool = Field(
        description="待评回答是否准确满足标准答案的核心要求？若是拒答题，只有诚实说明未找到且未瞎编才判 True"
    )
    reason: str = Field(description="一句话说明判分理由")


def judge_answer(question: str, expected: str, actual: str) -> EvalJudgment:
    """LLM-as-a-Judge：调用 DeepSeek 当自动阅卷老师"""
    llm = get_llm(temperature=0.0)
    judge_llm = llm.with_structured_output(EvalJudgment, method="function_calling")
    return judge_llm.invoke(
        f"考题：{question}\n"
        f"标准答案要求：{expected}\n"
        f"系统实际回答：{actual}\n\n"
        "请严格按照标准答案要求判分。"
    )


def run_naive_rag(question: str) -> str:
    """对照组（Baseline）：最普通的单路向量 RAG（无 BM25、无 Rerank 过滤、无改写熔断）"""
    vs = load_vectorstore()
    docs = vs.similarity_search(question, k=3)
    context = "\n\n".join(doc.page_content for doc in docs)
    llm = get_llm(temperature=0.2)
    res = llm.invoke(f"请根据以下资料回答用户问题：\n{context}\n\n问题：{question}")
    return res.content


def run_adaptive_rag(question: str, case_id: int) -> str:
    """实验组：你亲手从 0 写的完整 Adaptive RAG"""
    my_cfg = {"configurable": {"thread_id": f"eval_case_{case_id}"}}
    final_state = app_graph.invoke({"question": question}, config=my_cfg)
    return final_state.get("answer", "")


def evaluate_system(name: str, cases: list[dict], runner_func):
    """跑完一整套试卷，统计总准确率、防幻觉拒答率、平均耗时"""
    total = len(cases)
    correct_count = 0
    trap_total = 0
    trap_correct = 0
    latencies = []

    print(f"\n================ 开始评测：{name} ================")
    for case in cases:
        start = time.perf_counter()
        answer = runner_func(case["question"], case["id"])
        cost = time.perf_counter() - start
        latencies.append(cost)

        judgment = judge_answer(case["question"], case["expected"], answer)
        if judgment.is_correct:
            correct_count += 1
        if case["is_unanswerable"]:
            trap_total += 1
            if judgment.is_correct:
                trap_correct += 1

        mark = "✅" if judgment.is_correct else "❌"
        print(f"题 {case['id']:02d} [{case['category']}] {mark} ({cost:.2f}s) | {judgment.reason}")

    return {
        "name": name,
        "accuracy": correct_count / total * 100,
        "refusal_acc": (trap_correct / trap_total * 100) if trap_total else 0.0,
        "avg_latency": sum(latencies) / total,
    }


if __name__ == "__main__":
    cases_path = Path(__file__).parent / "test_cases.json"
    with open(cases_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    # 1. 先跑普通单路向量 RAG（对照组）
    naive_res = evaluate_system(
        "Baseline (普通单路向量 RAG)",
        test_cases,
        lambda q, cid: run_naive_rag(q),
    )

    # 2. 再跑你的完整 Adaptive RAG（实验组）
    adaptive_res = evaluate_system(
        "Mine (混合检索 + Rerank + 自适应改写 + 幻觉自检)",
        test_cases,
        lambda q, cid: run_adaptive_rag(q, cid),
    )

    # 3. 打印最终对比成绩单！
    print("\n" + "=" * 65)
    print(f"{'系统版本':<32} | {'总准确率':<8} | {'拒答防幻觉':<8} | {'平均耗时'}")
    print("-" * 65)
    for r in [naive_res, adaptive_res]:
        print(f"{r['name']:<32} | {r['accuracy']:>6.1f}% | {r['refusal_acc']:>8.1f}% | {r['avg_latency']:.2f}s")
    print("=" * 65)