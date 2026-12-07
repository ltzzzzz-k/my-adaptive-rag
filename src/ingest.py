from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings


def get_embeddings() -> OpenAIEmbeddings:
    """创建硅基流动 Embedding 模型实例"""
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.SILICONFLOW_API_KEY,
        base_url=settings.SILICONFLOW_BASE_URL,
        check_embedding_ctx_length=False,
    )


def load_vectorstore() -> FAISS | None:
    """从硬盘加载本地 FAISS 索引；如果还没建过，返回 None"""
    index_file = settings.FAISS_DIR / "index.faiss"
    if not index_file.exists():
        return None
    return FAISS.load_local(
        folder_path=str(settings.FAISS_DIR),
        embeddings=get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def load_text(file_path: Path) -> str:
    """读取 .txt / .md / .pdf 文件的纯文本内容"""
    suffix = file_path.suffix.lower()
    if suffix in (".txt", ".md"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    elif suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    else:
        raise ValueError(f"暂不支持的文件类型: {suffix}")


def ingest_file(file_path: str | Path, overwrite: bool = False) -> list[Document]:
    """完整入库流程：读文件 -> 切块 -> 向量化存入 FAISS -> 保存到本地"""
    path = Path(file_path)
    raw_text = load_text(path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    chunks = splitter.split_text(raw_text)

    # 把每段文本打包成带来源标签的 Document
    docs = []
    for i, text in enumerate(chunks):
        docs.append(
            Document(
                page_content=text,
                metadata={"source": path.name, "chunk_id": i},
            )
        )

    embeddings = get_embeddings()
    existing_vs = None if overwrite else load_vectorstore()

    if existing_vs is None:
        # 还没有索引（或指定覆盖重建）：从零新建
        vectorstore = FAISS.from_documents(documents=docs, embedding=embeddings)
    else:
        # 已经有索引：在原索引上追加新文档
        existing_vs.add_documents(docs)
        vectorstore = existing_vs

    settings.FAISS_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(settings.FAISS_DIR))
    print(f"入库成功：{path.name} 共切分并存入 {len(docs)} 个文本块")
    return docs


if __name__ == "__main__":
    # 1. 自动准备一份测试文档
    sample_dir = settings.DATA_DIR / "sample_docs"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_file = sample_dir / "company_policy.md"

    sample_content = """# 星辰科技内部员工与业务手册

## 1. 报销与差旅制度
员工出差住宿标准：一线城市（北上广深）每晚不超过 600 元，新一线及二线城市每晚不超过 400 元。
餐饮补贴按出差天数计算，每天固定补贴 120 元，无需发票。
所有报销单必须在出差结束后 15 个工作日内通过 OA 系统提交，超期不予受理。

## 2. 内部核心产品代号
公司自研的大模型网关产品内部代号为 Project-Nebula-V2，默认服务端口为 8901。
数据同步服务内部代号为 SyncCore-X7，负责人是架构组林工，故障应急热线分机号 4092。

## 3. 净 GMV 统计口径
公司财务部规定，月度「净 GMV」的计算公式为：已支付订单总金额，减去已退款订单金额，并且必须剔除测试账号（is_test=1）产生的订单。
"""
    with open(sample_file, "w", encoding="utf-8") as f:
        f.write(sample_content)

    # 2. 执行入库（overwrite=True 表示每次跑测试都干净重建，不重复叠加）
    ingest_file(sample_file, overwrite=True)

    # 3. 从硬盘重新读出 FAISS 索引并验收搜索！
    vs = load_vectorstore()
    results = vs.similarity_search("出差去上海住酒店报销上限是多少？", k=2)
    print("\n--- FAISS 向量检索验收结果 ---")
    for doc in results:
        print(f"[来源: {doc.metadata['source']} | 块号: {doc.metadata['chunk_id']}]")
        print(doc.page_content)
        print("-" * 40)