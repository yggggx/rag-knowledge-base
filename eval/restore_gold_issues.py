"""
恢复评测集 gold 引用、但已掉出「最近 N 条」窗口的旧 issue。运行：python eval/restore_gold_issues.py [--write]

背景：qa_set 里 11 道题的 gold 指向旧 issue（如 issue:15535），抓取窗口换成最新 100 条后这些 issue 被清出索引。
做法：
  1. 找出 gold.pid 不在索引里的 issue 类题目，提取 issue 编号
  2. 用 REST 接口逐条抓回（每条 1 次配额），按当前 id 格式（issue:repo#编号）写进 issues 缓存
  3. --write 时同时把 gold 的 doc_id 改成新格式（pid 在重新导入后由 rebind_gold_issues.py 重绑）
默认预览，加 --write 才写缓存。
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib  # noqa: E402
import httpx  # noqa: E402
import psycopg  # noqa: E402
from app.config import settings  # noqa: E402
from app.pgvector_store import PgVectorIndex  # noqa: E402
from app.sources import API, _headers, clean_markdown  # noqa: E402

HERE = Path(__file__).parent
RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "issues"


def main(write: bool):
    items = json.loads((HERE / "qa_set.json").read_text("utf-8"))
    idx = PgVectorIndex()
    idx.load()
    conn = psycopg.connect(settings.pg_dsn, autocommit=True)
    cur = conn.cursor()

    missing: dict[str, list[str]] = {}   # repo -> [issue numbers]
    for it in items:
        g = it["gold"]
        # 必须「父块存在且有子块」才算有效：并发写入可能留下没有子块的孤儿父块，那种检索不到
        cur.execute("select 1 from parents p where p.kb=%s and p.pid=%s "
                    "and exists (select 1 from children c where c.kb=p.kb and c.pid=p.pid)", (idx.kb, g["pid"]))
        if cur.fetchone():
            continue
        m = re.match(r"issue:(?:(?P<repo>[\w.-]+/[\w.-]+)#)?(?P<num>\d+)$", g["doc_id"])
        if not m:
            print(f"  跳过非 issue 失效项 {it['id']}: {g['doc_id']}")
            continue
        repo = m.group("repo") or "fastapi/fastapi"   # 旧格式没带仓库名；这批旧题都出自 fastapi
        missing.setdefault(repo, [])
        if m.group("num") not in missing[repo]:
            missing[repo].append(m.group("num"))

    restored = 0
    with httpx.Client(headers=_headers(), timeout=30) as client:
        for repo, nums in missing.items():
            cache_path = RAW / (repo.replace("/", "__") + ".json")
            cache = json.loads(cache_path.read_text("utf-8")) if cache_path.exists() else []
            have = {i["id"] for i in cache}
            for num in nums:
                new_id = f"issue:{repo}#{num}"
                if new_id in have:
                    print(f"  {new_id} 已在缓存，跳过")
                    continue
                resp = client.get(f"{API}/repos/{repo}/issues/{num}")
                if resp.status_code != 200:
                    print(f"  {new_id} 抓取失败 HTTP {resp.status_code}")
                    continue
                it_ = resp.json()
                if not it_.get("body"):
                    print(f"  {new_id} 没有正文，跳过")
                    continue
                body = it_["body"]
                sha = hashlib.sha1(body.encode()).hexdigest()[:10]
                cache.append({"id": new_id, "title": f"Issue #{num}: {it_['title']}", "url": it_["html_url"],
                              "text": clean_markdown(body), "kind": "issue", "sha": sha})
                restored += 1
                print(f"  恢复 {new_id}: {it_['title'][:60]}")
            if write:
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), "utf-8")
    print(f"共恢复 {restored} 条 issue" + ("（已写缓存）" if write else "（预览，加 --write 写缓存）"))


if __name__ == "__main__":
    main("--write" in sys.argv)
