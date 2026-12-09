FROM python:3.12-slim

WORKDIR /app

# 1. 先拷依赖清单并装包（利用 Docker 分层缓存：以后只改代码时，这层直接秒跳过！）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2. 再拷项目源码
COPY src/ ./src/
COPY eval/ ./eval/
COPY ui.py .

EXPOSE 8000

# 3. 容器内必须监听 0.0.0.0，外部浏览器才能通过端口映射访问进来
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]