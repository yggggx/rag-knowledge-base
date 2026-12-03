"""
语料来源。统一输出成「文档」列表，每篇文档：
    {"id": 唯一标识, "title": 标题, "url": 原文链接, "text": 正文, "kind": "doc"|"issue", "sha": 内容指纹}

抓到的东西会缓存在 data/raw/ 里，第二次运行只拉内容变了的文件——这就是「增量」的第一层。
"""
import asyncio
import base64
import hashlib
import json
import re
import tarfile
import time
from pathlib import Path

import httpx

from .config import RAW_DIR, settings

API = "https://api.github.com"


def _headers() -> dict:
    h = {"Accept": "application/vnd.github+json", "User-Agent": "rag-demo"}
    if settings.github_token:
        h["Authorization"] = f"Bearer {settings.github_token}"
    return h


def _check_rate_limit(resp: httpx.Response):
    if resp.status_code == 403 and "rate limit" in resp.text.lower():
        raise RuntimeError(
            "GitHub 匿名访问次数用完了（每小时 60 次）。两个解决办法：\n"
            "  1) 在 .env 里填 GITHUB_TOKEN（GitHub 网页 Settings -> Developer settings -> Personal access tokens，随便给个只读权限）\n"
            "  2) 等一小时再运行 python ingest.py\n"
            "  3) 完全不用 GitHub：把 .md 文件放进一个文件夹，.env 里填 LOCAL_DOCS_DIR=那个文件夹路径"
        )
    if resp.status_code == 404:
        raise RuntimeError(f"GitHub 上找不到：{resp.request.url}，检查 .env 里的 GITHUB_REPO / GITHUB_DOCS_PATH")


def clean_markdown(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<img[^>]*>", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # 图片链接对问答没用
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # [文字](链接) -> 文字，链接路径对检索是噪声
    return text.strip()


def _cache_read(key: str, sha: str) -> str | None:
    p = RAW_DIR / "docs" / f"{key}-{sha}.txt"
    return p.read_text("utf-8") if p.exists() else None


def _cache_write(key: str, sha: str, text: str):
    p = RAW_DIR / "docs" / f"{key}-{sha}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, "utf-8")


def fetch_github_docs(repo: str, docs_path: str, max_files: int | None = None) -> list[dict]:
    """通过 GitHub API 拉取一个目录下（含子目录）的所有 markdown 文档。
    匿名访问 GitHub 每小时只有 60 次请求，所以不填 token 时默认最多抓 45 个文件。"""
    max_files = max_files if max_files is not None else (120 if settings.github_token else 45)
    docs: list[dict] = []
    with httpx.Client(headers=_headers(), timeout=30, follow_redirects=True) as client:
        repo_info = client.get(f"{API}/repos/{repo}").json()
        branch = repo_info.get("default_branch", "master")
        queue = [docs_path]
        while queue and len(docs) < max_files:
            path = queue.pop(0)
            resp = client.get(f"{API}/repos/{repo}/contents/{path}", params={"ref": branch})
            _check_rate_limit(resp)
            if resp.status_code != 200:
                print(f"  跳过 {path}：HTTP {resp.status_code}")
                continue
            for entry in resp.json():
                if len(docs) >= max_files:
                    break
                if entry["type"] == "dir":
                    queue.append(entry["path"])
                elif entry["type"] == "file" and entry["name"].endswith(".md"):
                    if entry["name"].startswith("_") or "banner" in entry["name"]:
                        continue
                    sha, path = entry["sha"], entry["path"]
                    cached = _cache_read("doc", sha)
                    if cached is None:
                        r = client.get(f"{API}/repos/{repo}/contents/{path}", params={"ref": branch})
                        _check_rate_limit(r)
                        if r.status_code != 200:
                            continue
                        cached = base64.b64decode(r.json()["content"]).decode("utf-8")
                        _cache_write("doc", sha, cached)
                    docs.append(
                        {
                            "id": f"doc:{path}",
                            "title": entry["name"][:-3].replace("-", " "),
                            "url": f"https://github.com/{repo}/blob/{branch}/{path}",
                            "text": clean_markdown(cached),
                            "kind": "doc",
                            "sha": sha,
                        }
                    )
    return docs


def fetch_github_issues(repo: str, limit: int = 100) -> list[dict]:
    """拉取最近的 issue（不含 PR），标题 + 正文。

    注意：fastapi 这类仓库最近几百个 issue 里绝大多数是 PR 或空正文，按 REST 一页 100 条翻页要翻三十多页，
    很容易撞上 GitHub 的二级限流（返回 403 + 非列表响应体），结果只拿到几十条。
    所以默认走下面的 search 接口：一次请求就能拿到 100 条带正文的 issue。"""
    issues: list[dict] = []
    with httpx.Client(headers=_headers(), timeout=30) as client:
        page = 1
        while len(issues) < limit:
            resp = client.get(
                f"{API}/repos/{repo}/issues",
                params={"state": "all", "per_page": 100, "page": page, "sort": "created", "direction": "desc"},
            )
            _check_rate_limit(resp)
            items = resp.json()
            if not isinstance(items, list):
                # 二级限流等情况下返回的是 {"message": ...}，当「没有更多」处理会静默少抓，这里明确报错
                raise RuntimeError(f"{repo} issues 翻到第 {page} 页返回异常：{str(items)[:80]}")
            if not items:
                break
            for it in items:
                if "pull_request" in it or not it.get("body"):
                    continue
                body = it["body"]
                key = f"{repo.replace('/', '_')}_issue{it['number']}"
                sha = hashlib.sha1(body.encode()).hexdigest()[:10]
                _cache_write(key, sha, body)
                issues.append(
                    {
                        "id": f"issue:{repo}#{it['number']}",
                        "title": f"Issue #{it['number']}: {it['title']}",
                        "url": it["html_url"],
                        "text": clean_markdown(body),
                        "kind": "issue",
                        "sha": sha,
                    }
                )
                if len(issues) >= limit:
                    break
            if len(items) < 100:
                break
            page += 1
            time.sleep(1)  # 连续翻页太快会触发二级限流
    return issues


def fetch_github_issues_search(repo: str, limit: int = 100) -> list[dict]:
    """用搜索接口一次拿 100 条「有正文的 issue」：`repo:x/y is:issue`。

    好处是不占 core 配额（搜索配额是 10 次/分钟），一次请求就能凑够 100 条；
    坏处是搜索接口的结果排序/字段和 REST 略有差别，所以只用来补正文，不依赖它的顺序。"""
    issues: list[dict] = []
    with httpx.Client(headers=_headers(), timeout=30) as client:
        page = 1
        while len(issues) < limit and page <= 10:
            resp = client.get(
                f"{API}/search/issues",
                params={"q": f"repo:{repo} is:issue", "per_page": 100, "page": page, "sort": "created", "order": "desc"},
            )
            if resp.status_code in (403, 429):
                raise RuntimeError(f"搜索接口限流（{resp.status_code}）")
            if resp.status_code != 200:
                raise RuntimeError(f"搜索接口返回 {resp.status_code}")
            payload = resp.json()
            items = payload.get("items") or []
            if not items:
                break
            for it in items:
                if not it.get("body"):
                    continue
                body = it["body"]
                key = f"{repo.replace('/', '_')}_issue{it['number']}"
                sha = hashlib.sha1(body.encode()).hexdigest()[:10]
                _cache_write(key, sha, body)
                issues.append(
                    {
                        "id": f"issue:{repo}#{it['number']}",
                        "title": f"Issue #{it['number']}: {it['title']}",
                        "url": it["html_url"],
                        "text": clean_markdown(body),
                        "kind": "issue",
                        "sha": sha,
                    }
                )
                if len(issues) >= limit:
                    break
            if len(items) < 100:
                break
            page += 1
            time.sleep(7)  # 搜索配额 10 次/分钟
    return issues


def load_local_docs(folder: str) -> list[dict]:
    """备用方案：直接读本地文件夹里的 .md / .txt / .pdf。"""
    root = Path(folder).expanduser()
    if not root.exists():
        raise RuntimeError(f"LOCAL_DOCS_DIR 不存在：{root}")
    docs = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in (".md", ".txt", ".pdf"):
            continue
        if p.suffix.lower() == ".pdf":
            import fitz  # pymupdf

            with fitz.open(p) as pdf:
                text = "\n".join(page.get_text() for page in pdf)
        else:
            text = p.read_text("utf-8", errors="ignore")
        docs.append(
            {"id": f"local:{p.name}", "title": p.stem, "url": p.resolve().as_uri(), "text": clean_markdown(text), "kind": "doc", "sha": ""}
        )
    return docs


def _parse_repo_spec(spec: str) -> tuple[str, str, list[str]]:
    """'owner/repo@branch:path1,path2' -> ('owner/repo', 'branch', ['path1', 'path2'])。分支省略时用 master。"""
    spec = spec.strip()
    location, _, paths = spec.partition(":")
    repo, _, branch = location.partition("@")
    return repo.strip(), (branch or "master").strip(), [p.strip().strip("/") for p in paths.split(",") if p.strip()]


# ---------- 多仓库：按仓库压缩包下载（不占 GitHub 接口配额）----------
TARBALL_DIR = RAW_DIR / "tarballs"
DOC_EXTS = (".md", ".mdx", ".rst", ".txt")
MAX_DOC_BYTES = 400_000
# 最近一次 load_corpus_async 里有问题的来源（抓取失败、退回缓存等）。非空时调用方不应清理「缺失」的文档
LAST_ERRORS: list[str] = []


def _tarball_path(repo: str) -> Path:
    return TARBALL_DIR / (repo.replace("/", "__") + ".tar.gz")


async def fetch_repo_tarball(repo: str, branch: str, client: httpx.AsyncClient, force: bool = False) -> tuple[Path | None, str]:
    """下载仓库压缩包并缓存到 data/raw/tarballs/。返回 (压缩包路径, 这次下载或缓存使用的 ETag)。
    ETag 变化说明仓库有新提交，调用方据此决定是否重新解析。"""
    path = _tarball_path(repo)
    etag_path = path.with_suffix(".etag")
    url = f"https://codeload.github.com/{repo}/tar.gz/refs/heads/{branch}"
    headers = {}
    if not force and path.exists() and etag_path.exists():
        headers["If-None-Match"] = etag_path.read_text("utf-8").strip()
    try:
        resp = await client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        return (path if path.exists() else None), f"download failed: {exc!r}"
    if resp.status_code == 304 and path.exists():
        return path, "not-modified"
    if resp.status_code != 200:
        return (path if path.exists() else None), f"HTTP {resp.status_code}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    etag = resp.headers.get("etag")
    if etag:
        etag_path.write_text(etag, "utf-8")
    return path, "downloaded"


def _rst_to_markdown(text: str) -> str:
    """rst 的标题是「标题 + 下划线」，转成 Markdown 的 # 标题，切分器才能按标题切。顺带把代码块指令转成围栏。"""
    lines, out = text.splitlines(), []
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and nxt and len(set(nxt.strip())) == 1 and nxt.strip()[0] in "=-~^\"" and len(nxt.strip()) >= 3:
            level = {c: n for n, c in enumerate("=-~^\"", 1)}.get(nxt.strip()[0], 2)
            out.append("#" * min(level, 6) + " " + line.strip())
            lines[i + 1] = ""
            continue
        if re.match(r"^\s*\.\. (code-block|sourcecode)::", line) or line.strip() == ".. code-block:: python":
            out.append("```" + line.split("::")[-1].strip())
            continue
        out.append(line)
    return "\n".join(out)


def extract_repo_docs(repo: str, branch: str, paths: list[str], tarball: Path) -> list[dict]:
    """从压缩包里取出指定目录下的文档文件（.md / .mdx / .rst / .txt），不把压缩包解压到磁盘。"""
    docs: list[dict] = []
    with tarfile.open(tarball, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or member.size > MAX_DOC_BYTES:
                continue
            parts = member.name.split("/", 1)
            if len(parts) < 2:
                continue
            rel = parts[1]
            if not rel.lower().endswith(DOC_EXTS) or not any(rel.startswith(p + "/") for p in paths):
                continue
            low = rel.lower()
            # 更新日志、版本说明、贡献指南这类文件对「怎么用」的问答没有帮助，还会在检索里制造噪声
            noise = ("/includes/", "changelog", "/release/", "release_notes", "whats_new", "releases/", "contributing", "code_of_conduct")
            if any(n in low for n in noise) or low.endswith(("/readme.md", "/contributors.md")) or Path(rel).name.startswith("_template"):
                continue
            text = tar.extractfile(member).read().decode("utf-8", errors="ignore")
            if rel.lower().endswith(".rst"):
                text = _rst_to_markdown(text)
            text = clean_markdown(text).strip()
            if len(text) < 200:
                continue
            sha = hashlib.sha1(text.encode("utf-8")).hexdigest()
            title = next((m.group(1).strip() for m in re.finditer(r"^#{1,6}\s+(.+?)\s*$", text, re.M)), Path(rel).stem)
            docs.append({"id": f"doc:{repo}/{rel}", "title": f"{repo.split('/')[-1]} > {title}", "url": f"https://github.com/{repo}/blob/{branch}/{rel}",
                         "text": text, "kind": "doc", "sha": sha})
    return docs


async def load_repo_corpus(force: bool = False, log=print, concurrency: int = 4) -> tuple[list[dict], dict]:
    """下载 / 复用所有配置仓库的压缩包，抽出文档。返回 (文档列表, 每个仓库的状态)。"""
    specs = [_parse_repo_spec(s) for s in settings.github_doc_repos.split(";") if s.strip()]
    sem = asyncio.Semaphore(concurrency)
    status: dict[str, str] = {}
    docs: list[dict] = []

    async def one(repo: str, branch: str, paths: list[str]):
        async with sem:
            async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
                tarball, state = await fetch_repo_tarball(repo, branch, client, force=force)
        status[repo] = state
        if tarball is None:
            log(f"  {repo}: 压缩包下载失败且没有缓存，跳过")
            LAST_ERRORS.append(f"{repo}: 压缩包下载失败且没有缓存")
            return
        found = await asyncio.to_thread(extract_repo_docs, repo, branch, paths, tarball)
        docs.extend(found)
        log(f"  {repo}: {len(found)} 篇文档（{state}）")

    await asyncio.gather(*(one(*s) for s in specs))
    return docs, status


def parse_issue_repos() -> list[tuple[str, int]]:
    """'owner/repo:limit;owner/repo:limit' -> [(repo, limit)]。"""
    out = []
    for item in settings.github_issue_repos.split(";"):
        item = item.strip()
        if item:
            repo, _, lim = item.partition(":")
            out.append((repo.strip(), int(lim or 100)))
    return out


async def fetch_issues_all(log=print) -> list[dict]:
    """按配置抓取多个仓库的 issues（每个仓库最多 N 条，每 100 条消耗 1 次 GitHub 接口配额）。

    抓取失败（最常见的是每小时配额用完）时沿用本地缓存的上一次完整列表，并记录到 LAST_ERRORS。
    调用方看到 LAST_ERRORS 非空时，不应该把「这次没读到的文档」当成「已经删除」去清理。"""
    out: list[dict] = []
    for repo, limit in parse_issue_repos():
        cache = RAW_DIR / "issues" / (repo.replace("/", "__") + ".json")
        issues = None
        try:
            issues = await asyncio.to_thread(fetch_github_issues_search, repo, limit)
            if len(issues) < limit:
                log(f"  {repo}: 搜索接口只拿到 {len(issues)} 条，改用 REST 翻页补齐")
                rest = await asyncio.to_thread(fetch_github_issues, repo, limit)
                if len(rest) > len(issues):
                    issues = rest
        except (RuntimeError, httpx.HTTPError) as exc:
            log(f"  {repo}: 搜索接口不可用（{str(exc)[:60]}），改用 REST 翻页")
            try:
                issues = await asyncio.to_thread(fetch_github_issues, repo, limit)
            except (RuntimeError, httpx.HTTPError) as exc2:
                if cache.exists():
                    issues = json.loads(cache.read_text("utf-8"))
                    LAST_ERRORS.append(f"{repo}: issues 抓取失败（{str(exc2)[:60]}），沿用上次缓存的 {len(issues)} 条")
                    log(f"  {repo}: 接口不可用，沿用缓存的 {len(issues)} 条 issue")
                else:
                    issues = []
                    LAST_ERRORS.append(f"{repo}: issues 抓取失败且没有缓存（{str(exc2)[:60]}）")
                    log(f"  {repo}: issues 抓取失败（{str(exc2)[:80]}）")
                out.extend(issues)
                continue
        cache.parent.mkdir(parents=True, exist_ok=True)
        # 与旧缓存取并集：issue 是随时间累积的知识，旧 issue 不应因为掉出「最近 N 条」就被清出索引
        # （评测集的 gold 引用着旧 issue，清掉会让题目失效）。按 id 去重，新抓的优先；总量封顶防止无限增长。
        if cache.exists():
            try:
                old = json.loads(cache.read_text("utf-8"))
                # 旧缓存可能是旧 id 格式（issue:编号），统一成当前格式（issue:repo#编号），避免同一条 issue 以两种 id 重复入库
                for i in old:
                    m = re.match(r"^issue:(\d+)$", i.get("id", ""))
                    if m:
                        i["id"] = f"issue:{repo}#{m.group(1)}"
                fresh_ids = {i["id"] for i in issues}
                issues = issues + [i for i in old if i["id"] not in fresh_ids]
            except (json.JSONDecodeError, OSError):
                pass
        issues = issues[: max(limit * 3, 300)]
        cache.write_text(json.dumps(issues, ensure_ascii=False), "utf-8")
        out.extend(issues)
        log(f"  {repo}: {len(issues)} 条 issue")
    return out


async def load_corpus_async(log=print) -> list[dict]:
    """按配置决定语料来源。优先本地文件夹；否则是「多个仓库的文档 + 多个仓库的 issues」的并集。
    兼容旧配置：只配了 GITHUB_REPO 时，仍然只抓那一个仓库。
    调用后请检查 LAST_ERRORS：非空说明有来源没能完整读到。"""
    LAST_ERRORS.clear()
    if settings.local_docs_dir:
        docs = load_local_docs(settings.local_docs_dir)
    else:
        docs = []
        if settings.github_doc_repos:
            more, _ = await load_repo_corpus(log=log)
            docs.extend(more)
        if settings.github_repo and not settings.github_doc_repos:
            docs.extend(fetch_github_docs(settings.github_repo, settings.github_docs_path))
        if settings.github_issue_repos:
            docs.extend(await fetch_issues_all(log=log))
        elif settings.github_repo and settings.github_issue_limit:
            docs.extend(fetch_github_issues(settings.github_repo, settings.github_issue_limit))
    # 追加目录（EXTRA_DOCS_DIR）：本地文档抽取的结果等，和上面的语料取并集
    if settings.extra_docs_dir and Path(settings.extra_docs_dir).expanduser().exists():
        extra = load_local_docs(settings.extra_docs_dir)
        if extra:
            log(f"追加本地文档 {len(extra)} 篇（EXTRA_DOCS_DIR）")
        docs.extend(extra)
    return _dedupe(docs)


def load_corpus() -> list[dict]:
    """同步版：给不在事件循环里的调用方用（watcher / ingest 这类异步代码请用 load_corpus_async）。"""
    return asyncio.run(load_corpus_async(log=lambda _: None))


def _dedupe(docs: list[dict]) -> list[dict]:
    seen, unique = set(), []
    for d in docs:
        if d["id"] not in seen:
            seen.add(d["id"])
            unique.append(d)
    return unique


def local_fingerprint(folder: str) -> str:
    """本地文档目录的指纹：任何文件新增 / 修改 / 删除都会变。watcher 用它判断要不要重建索引。目录不存在返回空串。"""
    root = Path(folder).expanduser()
    if not root.exists():
        return ""
    h = hashlib.sha1()
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".md", ".txt", ".pdf", ".rst", ".mdx"):
            st = p.stat()
            h.update(f"{p.relative_to(root)}|{st.st_mtime_ns}|{st.st_size}".encode("utf-8"))
    return h.hexdigest()


async def remote_fingerprint() -> str:
    """所有仓库压缩包的 ETag 拼起来作为远程文档的指纹（只发带 If-None-Match 的请求，不占接口配额）。"""
    parts = []
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        for repo, branch, _ in [_parse_repo_spec(s) for s in settings.github_doc_repos.split(";") if s.strip()]:
            _, state = await fetch_repo_tarball(repo, branch, client)
            etag = _tarball_path(repo).with_suffix(".etag")
            parts.append(f"{repo}={etag.read_text('utf-8').strip() if etag.exists() else state}")
    return hashlib.sha1(";".join(parts).encode("utf-8")).hexdigest()
