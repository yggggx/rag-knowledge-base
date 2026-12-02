# RAG 知识库服务镜像。构建（在仓库根目录）：docker compose build rag
# 构建上下文是仓库根目录（requirements.txt 在根目录），本文件位于 rag-knowledge-base/ 下
FROM python:3.12-slim

# 国内网络用清华镜像站拉 Python 包；其他网络可以在构建时覆盖：--build-arg PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_INDEX_URL=${PIP_INDEX_URL}

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag-knowledge-base/app ./app
COPY rag-knowledge-base/eval ./eval
RUN mkdir -p data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/stats', timeout=4).status == 200 else 1)"

# --proxy-headers：信任前面 Nginx 传来的 X-Forwarded-For，限流才能按真实来源 IP 计数
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
