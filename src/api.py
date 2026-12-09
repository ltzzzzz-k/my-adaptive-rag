import json
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.config import settings
from src.ingest import ingest_file
from src.graph import app_graph
from src.observability import get_langfuse_callbacks

app = FastAPI(title="My Adaptive RAG API", version="1.0.0")


class ChatRequest(BaseModel):
    """前端发来提问时的 JSON 请求体格式"""
    question: str = Field(..., min_length=1, description="用户的提问内容")
    thread_id: str = Field(default="default_session", description="会话存档号")


@app.get("/health")
def health_check():
    """健康检查接口：确认后端服务正常运行"""
    return {"status": "ok"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """窗口 1：上传文档 (.txt / .md / .pdf) 并入库到 FAISS"""
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in (".txt", ".md", ".pdf"):
        raise HTTPException(status_code=400, detail="目前只支持 .txt / .md / .pdf 文件")

    upload_dir = settings.DATA_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    save_path = upload_dir / Path(filename).name

    # 读取上传的二进制字节写入硬盘，再调用第 2 课的 ingest_file 入库
    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    docs = ingest_file(save_path, overwrite=False)
    return {
        "message": "文档入库成功",
        "filename": save_path.name,
        "chunks_added": len(docs),
    }


@app.post("/chat")
def chat(req: ChatRequest):
    """窗口 2：普通一次性问答接口（跑完整张图后一次性返回）"""
    my_cfg = {
    "configurable": {"thread_id": req.thread_id},
    "callbacks": get_langfuse_callbacks(),
    }
    final_state = app_graph.invoke({"question": req.question}, config=my_cfg)

    sources = [
        f"{doc.metadata.get('source')} (块号 {doc.metadata.get('chunk_id')})"
        for doc in final_state.get("documents", [])
    ]
    return {
        "answer": final_state.get("answer", ""),
        "route": final_state.get("route", ""),
        "max_score": final_state.get("max_score", 0.0),
        "is_faithful": final_state.get("is_faithful", True),
        "sources": sources,
    }


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """窗口 3：SSE 实时流式接口（每跑完一个节点立刻推送一帧进度）"""
    my_cfg = {
    "configurable": {"thread_id": req.thread_id},
    "callbacks": get_langfuse_callbacks(),
    }

    def event_generator():
        # stream_mode="updates"：每跑完 1 个节点，立刻产出 {节点名: 本节点更新的字段}
        for event in app_graph.stream(
            {"question": req.question},
            config=my_cfg,
            stream_mode="updates",
        ):
            for node_name, node_output in event.items():
                payload = {"node": node_name}

                if node_name == "route":
                    payload["info"] = f"路由判定 -> {node_output.get('route')}"
                elif node_name == "retrieve":
                    score = node_output.get("max_score", 0.0)
                    count = len(node_output.get("documents", []))
                    payload["info"] = f"检索完成 -> Rerank最高分 {score:.4f}，保留 {count} 块"
                elif node_name == "rewrite":
                    payload["info"] = f"第 {node_output.get('retry_count')} 次改写 -> {node_output.get('current_query')}"
                elif node_name in ("generate", "general_llm"):
                    payload["info"] = "回答已生成"
                    payload["answer"] = node_output.get("answer", "")
                elif node_name == "verify":
                    payload["info"] = f"幻觉自检 -> 忠实={node_output.get('is_faithful')}"

                # SSE 国际标准帧格式：以 "data: " 开头，以两个换行 "\n\n" 结尾
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")