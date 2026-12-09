import os
from langfuse.langchain import CallbackHandler


def get_langfuse_callbacks() -> list:
    """如果 .env 配置了 Langfuse 密钥，返回监控回调列表；没配则返回空列表不报错"""
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        return [CallbackHandler()]
    return []