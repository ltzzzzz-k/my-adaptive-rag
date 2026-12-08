import json
import httpx
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

# 1. 页面基本设置
st.set_page_config(page_title="Adaptive RAG 智能助手", page_icon="🤖", layout="centered")
st.title("🤖 Adaptive RAG 知识库助手")

# 2. 初始化网页会话记忆（防止每次发消息页面重跑把历史清空）
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "web_session_1"

# 3. 左侧边栏：上传文档 + 会话设置
with st.sidebar:
    st.header("📚 知识库管理")
    uploaded_file = st.file_uploader("上传文档 (.txt / .md / .pdf)", type=["txt", "md", "pdf"])

    if uploaded_file is not None and st.button("上传并入库", type="primary"):
        with st.spinner("正在切块并向量化入库..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            try:
                res = httpx.post(f"{API_BASE}/upload", files=files, timeout=60.0)
                res.raise_for_status()
                info = res.json()
                st.success(f"入库成功！{info['filename']} 新增 {info['chunks_added']} 个文本块")
            except Exception as e:
                st.error(f"上传失败：{e}")

    st.divider()
    st.session_state.thread_id = st.text_input("会话存档号 (thread_id)", value=st.session_state.thread_id)
    if st.button("清空当前聊天记录"):
        st.session_state.messages = []
        st.rerun()

# 4. 渲染历史聊天气泡
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("steps"):
            with st.expander("查看思考与检索步骤"):
                for step in msg["steps"]:
                    st.write(step)
        st.markdown(msg["content"])

# 5. 底部聊天输入框：发请求给 /chat/stream 并实时展示 SSE 进度！
if question := st.chat_input("请输入你的问题（例如：SyncCore-X7 分机号是多少？）"):
    # 先把用户说的话画到界面并存进历史
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # 再画 AI 回复气泡，实时接收后端 SSE 流
    with st.chat_message("assistant"):
        steps = []
        final_answer = ""

        with st.status("正在思考与检索...", expanded=True) as status:
            try:
                with httpx.stream(
                    "POST",
                    f"{API_BASE}/chat/stream",
                    json={"question": question, "thread_id": st.session_state.thread_id},
                    timeout=120.0,
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]          # 切掉开头 6 个字符 "data: "
                        if data_str == "[DONE]":     # 收到昨天约定的结束暗号，退出循环！
                            break

                        event = json.loads(data_str)
                        step_text = f"**[{event['node']}]** {event.get('info', '')}"
                        steps.append(step_text)
                        st.write(step_text)

                        if "answer" in event:
                            final_answer = event["answer"]

                status.update(label="思考与核验完成", state="complete", expanded=False)
            except Exception as e:
                status.update(label="请求出错", state="error")
                final_answer = f"调用后端失败，请检查 FastAPI 是否已启动：{e}"

        st.markdown(final_answer)
        st.session_state.messages.append(
            {"role": "assistant", "content": final_answer, "steps": steps}
        )