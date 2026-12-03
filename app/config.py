"""
集中读取配置。所有可变的东西（模型名、key、语料来源）都在仓库根目录的 .env 里改，
代码里不写死任何密钥。
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# 目录约定：仓库根目录 / rag-knowledge-base / app / config.py
PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_PATH = DATA_DIR / "index.json"
EMB_PATH = DATA_DIR / "embeddings.npy"

# .env 放在仓库根目录，两个项目共用一份
load_dotenv(ROOT_DIR / ".env")


def _get(name: str, default: str = "") -> str:
    value = os.getenv(name, default).strip()
    return value


def _get_dir(name: str, default: str = "") -> str:
    """目录类配置：相对路径按仓库根目录解析，而不是按进程当前工作目录（服务从哪个目录启动都不会写错地方）。"""
    value = _get(name, default)
    if value and not Path(value).expanduser().is_absolute():
        return str((ROOT_DIR / value).resolve())
    return value


class Settings:
    # ---- 模型平台 ----
    api_key: str = _get("SILICONFLOW_API_KEY")
    base_url: str = _get("LLM_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
    chat_model: str = _get("LLM_MODEL", "THUDM/GLM-4-9B-0414")
    embed_model: str = _get("EMBED_MODEL", "BAAI/bge-m3")
    rerank_model: str = _get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    vl_model: str = _get("VL_MODEL", "Qwen/Qwen3-VL-30B-A3B-Instruct")
    # 评测用模型：出题 + 当裁判。用比被测系统更强的模型，避免"自己给自己打分"
    eval_model: str = _get("EVAL_MODEL", "Qwen/Qwen3-VL-30B-A3B-Instruct")

    # ---- 语料来源 ----
    github_repo: str = _get("GITHUB_REPO", "fastapi/fastapi")
    github_docs_path: str = _get("GITHUB_DOCS_PATH", "docs/zh/docs/tutorial")
    github_issue_limit: int = int(_get("GITHUB_ISSUE_LIMIT", "100") or 100)
    github_token: str = _get("GITHUB_TOKEN")
    # 多仓库文档：'owner/repo@branch:path1,path2;owner/repo@branch:path'。按仓库压缩包下载，不占接口配额
    github_doc_repos: str = _get("GITHUB_DOC_REPOS")
    # 多仓库 issues：'owner/repo:limit;owner/repo:limit'（每 100 条消耗 1 次接口配额）
    github_issue_repos: str = _get("GITHUB_ISSUE_REPOS")
    local_docs_dir: str = _get("LOCAL_DOCS_DIR")
    # 追加语料目录（可选）：和 GitHub 语料「并集」，不像 LOCAL_DOCS_DIR 那样替换。mcp-doc-extract 抽出来的表格 Markdown 写到这里，
    # watcher 检测到文件变化就增量重建——这就是「文档抽取 MCP Server 兼作知识库上游」的落点
    extra_docs_dir: str = _get_dir("EXTRA_DOCS_DIR")

    # ---- 切分参数（父子块）----
    parent_chars: int = 1000   # 父块：给大模型当上下文
    child_chars: int = 200     # 子块：用来召回
    child_overlap: int = 50

    # ---- 检索参数 ----
    top_k_bm25: int = 20      # BM25 取 20 条
    top_k_vec: int = 20       # 向量取 20 条
    rerank_candidates: int = 20
    rerank_top_k: int = 10     # 重排先取前 10 个子块，映射回父块去重后保留前 5（避免同一父块的多个子块占满名额）
    final_top_k: int = 5      # 精排后取前 5 个父块
    cache_threshold: float = 0.95  # 语义缓存：相似度超过就算命中

    # ---- 存储（docker compose up -d 启动 PostgreSQL + Redis 后，把下面两项改成 pgvector / redis）----
    index_backend: str = _get("INDEX_BACKEND", "file")        # pgvector：向量存 PostgreSQL；file：向量存 data/embeddings.npy
    cache_backend: str = _get("CACHE_BACKEND", "memory")      # redis：语义缓存存 Redis；memory：存在进程内存里，重启即清空
    pg_dsn: str = _get("PG_DSN", "postgresql://rag:rag@127.0.0.1:5432/rag")
    redis_url: str = _get("REDIS_URL", "redis://127.0.0.1:6379/0")
    embed_dim: int = int(_get("EMBED_DIM", "1024") or 1024)   # bge-m3 输出 1024 维；换向量模型时必须同步修改
    cache_ttl: int = int(_get("CACHE_TTL", "86400") or 86400) # 缓存条目的过期时间（秒），默认 24 小时

    # ---- Langfuse 链路追踪（可选：两个 key 都填了才启用）----
    langfuse_public_key: str = _get("LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = _get("LANGFUSE_SECRET_KEY")
    langfuse_host: str = _get("LANGFUSE_HOST", "https://cloud.langfuse.com")

    # ---- 接口鉴权与限流 ----
    api_keys: str = _get("API_KEYS")                      # 多个密钥用英文逗号分隔；留空 = 不启用鉴权（仅限本机开发）
    rate_limit_chat_per_min: int = int(_get("RATE_LIMIT_CHAT_PER_MIN", "20") or 20)       # 每个调用方每分钟最多问几次
    rate_limit_search_per_min: int = int(_get("RATE_LIMIT_SEARCH_PER_MIN", "120") or 120)

    # ---- 文档更新后自动重建索引 ----
    watch_enabled: bool = _get("WATCH_ENABLED", "true").lower() in ("1", "true", "yes", "on")
    watch_interval: int = int(_get("WATCH_INTERVAL", "30") or 30)   # 多少秒检查一次文档来源

    @property
    def has_key(self) -> bool:
        return self.api_key.startswith("sk-") and len(self.api_key) > 20


settings = Settings()

STORE_HINT = (
    "存储服务没有启动或连不上。请先在仓库根目录运行：docker compose up -d，"
    "等十几秒后再试；如果暂时不用 Docker，可以在 .env 里把 INDEX_BACKEND / CACHE_BACKEND 改回 file / memory。"
)
