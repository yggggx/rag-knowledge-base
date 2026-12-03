"""
文档更新后自动重建索引。

每 WATCH_INTERVAL 秒（默认 30）检查一次文档来源有没有变化：
  - 本地文件夹（LOCAL_DOCS_DIR）：对文件的路径、修改时间、大小取指纹，任何新增 / 修改 / 删除都会改变指纹
  - GitHub 仓库：对每个仓库查询最新一次提交，带上 If-None-Match（ETag）。没有新提交时服务器返回 304，
    这类请求不计入 GitHub 接口的每小时配额
  - 追加目录（EXTRA_DOCS_DIR）：mcp-doc-extract 抽出来的表格 Markdown 写在这里，同样按文件指纹检测变化
发现变化后做一次增量重建：重新下载有变化的仓库压缩包、重新切块，内容没变的块复用已有的向量，
只给新增或修改的块算向量。所以几万个块的语料，更新一篇文档也只需要给那一篇文档的块算向量。

重建在后台任务里进行，不阻塞问答；关键词索引的重建放在线程里（见 pgvector_store._write）。
状态通过 /api/index/status 查看，也可以用 POST /api/reindex 手动触发。
"""
import asyncio
import hashlib
import time
from datetime import datetime

import httpx

from . import sources
from .config import settings
from .sources import _parse_repo_spec, local_fingerprint, load_corpus_async


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class IndexWatcher:
    def __init__(self, index, interval: int | None = None):
        self.index = index
        self.interval = interval or settings.watch_interval
        self.fingerprint: str | None = None
        self.etags: dict[str, str] = {}
        self.state: dict = {"interval_s": self.interval, "rebuilding": False, "last_check": None, "last_change": None,
                            "last_rebuild": None, "error": None}
        self._lock = asyncio.Lock()

    # ---------- 变化检测 ----------
    async def source_fingerprint(self) -> str:
        """所有语料来源的指纹：GitHub 仓库（或 LOCAL_DOCS_DIR）+ 追加目录 EXTRA_DOCS_DIR。任何一处变化都会让指纹变。"""
        parts: list[str] = []
        if settings.local_docs_dir:
            parts.append(await asyncio.to_thread(local_fingerprint, settings.local_docs_dir))
        else:
            headers = {"Accept": "application/vnd.github+json", "User-Agent": "rag-demo"}
            if settings.github_token:
                headers["Authorization"] = f"Bearer {settings.github_token}"
            async with httpx.AsyncClient(timeout=20, headers=headers, follow_redirects=True) as client:
                for repo, branch, _ in [_parse_repo_spec(s) for s in settings.github_doc_repos.split(";") if s.strip()]:
                    url = f"https://api.github.com/repos/{repo}/commits?sha={branch}&per_page=1"
                    extra = {"If-None-Match": self.etags[repo]} if repo in self.etags else {}
                    try:
                        resp = await client.get(url, headers=extra)
                    except httpx.HTTPError as exc:
                        self.state["error"] = f"{repo}: {exc!r}"[:200]
                        parts.append(f"{repo}={self.etags.get(repo, '')}")   # 查不到就沿用上次的值
                        continue
                    if resp.status_code in (200, 304):
                        self.etags[repo] = resp.headers.get("etag", "")
                        self.state["error"] = None
                    else:
                        self.state["error"] = f"{repo}: HTTP {resp.status_code}" + ("（接口配额用完，稍后自动重试）" if resp.status_code in (403, 429) else "")
                    parts.append(f"{repo}={self.etags.get(repo, '')}")
        if settings.extra_docs_dir:
            parts.append("extra=" + await asyncio.to_thread(local_fingerprint, settings.extra_docs_dir))
        return hashlib.sha1(";".join(parts).encode("utf-8")).hexdigest()

    # ---------- 重建 ----------
    async def rebuild(self, reason: str) -> dict | None:
        """增量重建。同一时间只允许一个重建在跑（手动触发和自动触发撞上时，后到的直接跳过）。"""
        if self._lock.locked():
            return None
        async with self._lock:
            self.state["rebuilding"] = True
            t0 = time.perf_counter()
            try:
                docs = await load_corpus_async(log=lambda _: None)
                # 有来源没能完整读到（比如 GitHub 接口配额用完）时，只新增 / 更新，不删除旧块：
                # 否则「这次没读到」的文档会被当成「已经删除」而从索引里清掉
                cleanup = not sources.LAST_ERRORS
                stats = await self.index.build(docs, log=lambda _: None, cleanup=cleanup)
                if sources.LAST_ERRORS:
                    self.state["error"] = "部分来源获取失败，本次未清理旧块：" + "；".join(sources.LAST_ERRORS)[:240]
                else:
                    self.state["error"] = None
            except Exception as exc:  # noqa: BLE001
                self.state["error"] = f"重建失败：{exc!r}"[:300]
                return None
            finally:
                self.state["rebuilding"] = False
            info = {"at": _now(), "reason": reason, "duration_s": round(time.perf_counter() - t0, 1), **stats,
                    "written": getattr(self.index, "persist_stats", None)}
            self.state["last_rebuild"] = info
            return info

    async def tick(self) -> dict | None:
        """检查一次；有变化就重建。返回这次重建的信息（没有变化时返回 None）。"""
        self.state["last_check"] = _now()
        fp = await self.source_fingerprint()
        if self.fingerprint is None:
            self.fingerprint = fp
            return None
        if fp == self.fingerprint:
            return None
        self.fingerprint = fp
        self.state["last_change"] = _now()
        return await self.rebuild("文档来源有更新")

    async def run(self):
        """后台循环：启动时立刻记录一次文档指纹作为基线，之后每隔一个间隔检查一次有没有变化。"""
        try:
            self.fingerprint = await self.source_fingerprint()
            self.state["last_check"] = _now()
        except Exception as exc:  # noqa: BLE001
            self.state["error"] = f"{exc!r}"[:300]
        while True:
            await asyncio.sleep(self.interval)
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001
                self.state["error"] = f"{exc!r}"[:300]
