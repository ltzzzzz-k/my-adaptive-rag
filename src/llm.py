from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from src.config import settings


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    """创建一个 DeepSeek 对话模型实例"""
    return ChatOpenAI(
        model=settings.DEEPSEEK_MODEL,
        api_key=settings.DEEPSEEK_API_KEY,
        base_url=settings.DEEPSEEK_BASE_URL,
        temperature=temperature,
    )


class RouteDecision(BaseModel):
    """意图路由的结构化输出格式"""
    route: Literal["rag", "general"] = Field(
        description="如果问题涉及内部文档、具体公司/业务资料或上传的文件内容，选 'rag'；如果是打招呼或通用常识问答，选 'general'"
    )
    reason: str = Field(
        description="用一句话简短说明为什么做这个路由选择"
    )

class HallucinationCheck(BaseModel):
    """幻觉自检的结构化输出格式"""
    is_faithful: bool = Field(
        description="回答中的事实、数字、规则是否都能在参考资料中找到依据？全部有依据填 True，有任何编造填 False"
    )
    reason: str = Field(
        description="用一句话说明判定通过或不通过的理由"
    )

if __name__ == "__main__":
    # 1. 创建严谨型模型（temperature=0 让输出最稳定）
    llm = get_llm(temperature=0.0)

    # 2. 给模型套上“结构化输出模具”（DeepSeek 需显式指定 method="function_calling"）
    router_llm = llm.with_structured_output(RouteDecision, method="function_calling")

    # 3. 测试两个不同类型的问题
    for q in ["你好，请介绍一下什么是 HTTP 协议", "星辰咖啡馆的招牌饮品卖多少钱？"]:
        decision = router_llm.invoke(f"请判断下面用户问题应该走哪条路线：{q}")
        print(f"问题: {q}")
        print(f"  -> 路由结果: {decision.route} | 理由: {decision.reason}\n")