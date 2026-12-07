import os
from pathlib import Path
from dotenv import load_dotenv

# 找到项目根目录，加载根目录下的 .env 文件
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    """项目统一配置中心"""
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    DEEPSEEK_MODEL: str = "deepseek-chat"

    SILICONFLOW_API_KEY: str = os.getenv("SILICONFLOW_API_KEY", "")
    SILICONFLOW_BASE_URL: str = "https://api.siliconflow.cn/v1"
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"
    DATA_DIR: Path = BASE_DIR / "data"
    FAISS_DIR: Path = DATA_DIR / "faiss_index"
    CHUNK_SIZE: int = 120
    CHUNK_OVERLAP: int = 30
    RERANK_THRESHOLD: float = 0.3   # Rerank 及格分数线（低于 0.3 判定没查到！）
    MAX_RETRIES: int = 2            # 最多允许改写问题重试 2 次（防死循环熔断）


settings = Settings()