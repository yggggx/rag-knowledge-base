"""
索引：向量索引 + BM25 关键词索引，以及「按块增量重建」。

向量存储有两种后端（.env 里 INDEX_BACKEND 选择）：
  pgvector  向量存 PostgreSQL 的 pgvector 列、建 HNSW 索引，相似度在数据库里算
            （PgVectorIndex，见 pgvector_store.py）
  file      向量存 data/embeddings.npy 矩阵，相似度用 NumPy 矩阵乘法算
            （本文件里的 KnowledgeIndex，默认后端；单机、几千个块足够）

BM25 关键词索引两种后端都在进程内（rank_bm25 + jieba）。原因是中文分词在 PostgreSQL 里要另外安装
zhparser / pg_jieba 扩展，部署成本高；而关键词这一路本来就是毫秒级的，不会成为瓶颈。
所以只有向量这一路交给数据库。

增量重建：每个子块按内容 hash 记录。重建时内容没变的子块直接复用旧向量，只对新增 / 修改的块调 embedding 接口。
"""
import json
import re

from pathlib import Path

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from . import llm
from .chunker import chunk_document
from .config import EMB_PATH, INDEX_PATH, settings


def tokenize(text: str) -> list[str]:
    """中英混合分词：英文按单词，中文按 jieba。BM25 和向量检索共用同一套 query。"""
    tokens = []
    for run in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", text.lower()):
        if run[0] <= "\x7f":
            tokens.append(run)
        else:
            tokens.extend(t for t in jieba.lcut(run) if t.strip())
    return tokens


def _normalize(mat: np.ndarray) -> np.ndarray:
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)


def build_bm25(children: dict) -> tuple["BM25Okapi | None", list[str]]:
    """用子块文本建 BM25 索引。语料大时（几万个块）要花几十秒，所以调用方可以把它放到线程里跑，不阻塞问答。"""
    cid_list = list(children)
    corpus = [tokenize(children[c]["text"]) for c in cid_list]
    return (BM25Okapi(corpus) if corpus else None), cid_list


def make_index(kb: str = "main") -> "KnowledgeIndex":
    """按配置创建索引对象。after-sales-agent 的政策库直接构造 KnowledgeIndex 并指定文件路径，不受这里影响。"""
    if settings.index_backend == "pgvector":
        from .pgvector_store import PgVectorIndex

        return PgVectorIndex(kb=kb)
    return KnowledgeIndex()


class KnowledgeIndex:
    """文件后端：索引存 data/index.json，向量存 data/embeddings.npy。

    子类（比如 PgVectorIndex）只需要覆盖「存储后端接口」那四个方法，切块、增量、双路召回、
    融合、精排这些逻辑都复用这里的。"""

    def __init__(self, index_path=None, emb_path=None):
        # 默认用 data/ 下的主索引；别的项目（比如售后 Agent 的政策库）可以指定自己的路径
        self.index_path = Path(index_path) if index_path else INDEX_PATH
        self.emb_path = Path(emb_path) if emb_path else EMB_PATH
        self.parents: dict[str, dict] = {}        # pid -> 父块
        self.children: dict[str, dict] = {}      # cid -> 子块
        self.emb_rows: dict[str, int] = {}        # 子块 hash -> 矩阵行号
        self.emb: np.ndarray | None = None
        self.emb_sorted: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self.bm25: BM25Okapi | None = None
        self.cid_list: list[str] = []

    # ---------- 存储后端接口（子类按需覆盖）----------
    def load(self) -> bool:
        """把已有的索引加载进内存。没有索引时返回 False。"""
        if not (self.index_path.exists() and self.emb_path.exists()):
            return False
        payload = json.loads(self.index_path.read_text("utf-8"))
        self.parents = payload["parents"]
        self.children = payload["children"]
        self.emb_rows = payload["emb_rows"]
        self.emb = np.load(self.emb_path)
        self._rebuild_bm25()
        return True

    async def existing_vectors(self, hashes: set[str]) -> dict[str, np.ndarray]:
        """hash 对应的子块如果以前算过向量，把向量拿出来复用：hash -> 单位向量。"""
        return {h: self.emb[row] for h, row in self.emb_rows.items() if h in hashes and row < len(self.emb)}

    async def persist(self, parents: dict, children: dict, vectors: dict[str, np.ndarray], cleanup: bool = True) -> None:
        """保存一次重建的结果。vectors 是本次索引里全部子块的向量（复用的 + 新算的），都是单位向量。
        cleanup=False 表示这次读到的文档可能不完整（某个来源抓取失败），不要删除「这次没出现」的旧块。"""
        self.parents, self.children = parents, children
        self.emb_rows = {h: i for i, h in enumerate(vectors)}
        self.emb = _normalize(np.vstack(list(vectors.values()))) if vectors else np.zeros((0, 1), dtype=np.float32)
        self._rebuild_bm25()
        self.save()

    async def vector_search(self, q_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        """向量这一路的召回：返回 [(子块 cid, 余弦相似度)]，按相似度从高到低。"""
        if self.emb_sorted.shape[0] == 0:
            return []
        scores = self.emb_sorted @ q_vec
        top = np.argsort(-scores)[:k]
        return [(self.cid_list[i], float(scores[i])) for i in top]

    # ---------- 构建 ----------
    async def build(self, docs: list[dict], log=print, cleanup: bool = True) -> dict:
        """用文档列表重建索引（增量）。返回统计信息。
        cleanup=False：文档列表可能不完整（有来源抓取失败），只新增 / 更新，不删除旧块。"""
        new_parents: dict[str, dict] = {}
        new_children: dict[str, dict] = {}
        for doc in docs:
            for p in chunk_document(doc):
                new_parents[p["pid"]] = p
                for c in p["children"]:
                    new_children[c["cid"]] = {"cid": c["cid"], "hash": c["hash"], "text": c["text"], "pid": p["pid"]}

        # 1) 内容没变的子块：复用旧向量，不调接口
        vectors = await self.existing_vectors({c["hash"] for c in new_children.values()})
        reused = len(vectors)

        # 2) 新增 / 修改的子块：才调 embedding
        missing = [c for c in new_children.values() if c["hash"] not in vectors]
        stats = {
            "docs": len(docs),
            "parents": len(new_parents),
            "children": len(new_children),
            "reused": reused,
            "embedded": len(missing),
        }
        if missing:
            for i in range(0, len(missing), 64):
                batch = await llm.embed([c["text"] for c in missing[i : i + 64]], stage="index_embed")
                for c, v in zip(missing[i : i + 64], batch):
                    vectors[c["hash"]] = np.asarray(v, dtype=np.float32)
                log(f"  已向量化 {min(i + 64, len(missing))}/{len(missing)} ...")

        await self.persist(new_parents, new_children, vectors, cleanup=cleanup)
        log(
            f"  父块 {stats['parents']} 个，子块 {stats['children']} 个；"
            f"复用旧向量 {stats['reused']} 个，新计算 {stats['embedded']} 个（存储后端：{type(self).__name__}）"
        )
        return stats

    def _rebuild_bm25(self):
        self.bm25, self.cid_list = build_bm25(self.children)
        # 向量矩阵的行号是按「构建顺序」排的，和子块列表顺序不一致。
        # 这里按子块顺序重排一次，保证 self.emb_sorted 第 i 行对应 self.cid_list 第 i 个子块。
        if self.emb is not None and self.emb_rows:
            rows = [self.emb_rows[self.children[c]["hash"]] for c in self.cid_list]
            self.emb_sorted = self.emb[np.asarray(rows, dtype=int)] if rows else self.emb
        else:
            self.emb_sorted = np.zeros((0, 1), dtype=np.float32)

    # ---------- 检索 ----------
    async def _query_vector(self, query: str) -> np.ndarray:
        v = np.asarray((await llm.embed([query], stage="query_embed"))[0], dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    async def _two_stage(self, query: str, mode: str = "full", q_vec=None):
        """双路召回 + RRF 融合 + 重排。返回 (候选子块 cid 列表, 排序结果, 中间过程)。

        mode 用于评测消融（看每一步到底贡献了多少）：
          "bm25"   只用关键词检索
          "vector" 只用向量检索
          "hybrid" 双路召回 + RRF 融合，但不重排
          "full"   融合后再用 bge-reranker 精排（线上默认）
        """
        use_vec = mode in ("full", "hybrid", "vector")
        # 第一路：BM25（关键词匹配）
        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_top = np.argsort(-bm25_scores)[: settings.top_k_bm25]
        bm25_cids = [self.cid_list[i] for i in bm25_top]
        # 第二路：向量（语义匹配），由存储后端完成。调用方已经算过问题向量时直接传入，省一次 embedding 调用
        vec_hits = await self.vector_search(q_vec if q_vec is not None else await self._query_vector(query), settings.top_k_vec) if use_vec else []
        vec_top = [cid for cid, _ in vec_hits]
        vec_scores = dict(vec_hits)

        # RRF 融合：各路按排名给分，score = Σ 1/(60+rank)，不需要把两种分数归一化到同一量纲
        fused: dict[str, float] = {}
        origin: dict[str, set] = {}
        routes = [("bm25", bm25_cids)] if mode == "bm25" \
            else [("vector", vec_top)] if mode == "vector" else [("bm25", bm25_cids), ("vector", vec_top)]
        for name, ranking in routes:
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank + 1)
                origin.setdefault(cid, set()).add(name)
        candidates = sorted(fused, key=fused.get, reverse=True)[: settings.rerank_candidates]

        # 精排：cross-encoder 对 (query, 子块) 逐对打分
        if mode == "full":
            reranked = await llm.rerank(query, [self.children[c]["text"] for c in candidates], settings.rerank_top_k, stage="rerank")
        else:  # 不重排：直接按融合分排序
            reranked = [{"index": i, "score": round(fused[c], 4)} for i, c in enumerate(candidates)]

        detail = {
            "bm25": bm25_top, "vector": vec_top, "bm25_scores": bm25_scores, "vec_scores": vec_scores,
            "fused": fused, "origin": origin, "candidates": candidates, "reranked": reranked, "mode": mode,
        }
        return candidates, reranked, detail

    async def retrieve(self, query: str, mode: str = "full", q_vec=None) -> tuple[list[dict], dict]:
        """完整检索链路。子块被召回，返回它所属的父块（按父块去重）。同时返回各阶段中间结果供演示。"""
        if not self.children:
            return [], {}
        candidates, reranked, d = await self._two_stage(query, mode, q_vec)
        hits, seen = [], set()
        for r in reranked[: settings.final_top_k]:
            child = self.children[candidates[r["index"]]]
            parent = self.parents[child["pid"]]
            if parent["pid"] in seen:
                continue
            seen.add(parent["pid"])
            hits.append(
                {
                    "pid": parent["pid"],
                    "doc_id": parent["doc_id"],
                    "title": parent["title"],
                    "url": parent["url"],
                    "kind": parent["kind"],
                    "child_text": child["text"],
                    "parent_text": parent["text"],
                    "score": round(r["score"], 4),
                }
            )

        def brief(cid, extra):
            c = self.children[cid]
            return {"text": c["text"][:80].replace("\n", " "), "title": self.parents[c["pid"]]["title"], **extra}

        debug = {
            "bm25": [brief(self.cid_list[i], {"score": round(float(d["bm25_scores"][i]), 3)}) for i in d["bm25"][:6]],
            "vector": [brief(c, {"score": round(d["vec_scores"][c], 4)}) for c in d["vector"][:6]],
            "rrf": [brief(c, {"rrf": round(d["fused"][c], 4), "from": sorted(d["origin"][c])}) for c in d["candidates"][:6]],
            "reranked": [brief(candidates[r["index"]], {"score": round(r["score"], 4)}) for r in reranked],
        }
        return hits, debug

    async def search(self, query: str, final_top_k: int | None = None) -> list[dict]:
        hits, _ = await self.retrieve(query)
        return hits[: final_top_k or settings.final_top_k]

    async def search_debug(self, query: str) -> dict:
        return (await self.retrieve(query))[1]

    # ---------- 持久化（文件后端）----------
    def save(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"parents": self.parents, "children": self.children, "emb_rows": self.emb_rows}
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
        np.save(self.emb_path, self.emb)

    def stats(self) -> dict:
        docs = {p["doc_id"] for p in self.parents.values()}
        kinds = {"doc": 0, "issue": 0}
        for d in docs:
            kinds["issue" if d.startswith("issue:") else "doc"] += 1
        return {"docs": len(docs), "docs_by_kind": kinds, "parents": len(self.parents), "children": len(self.children),
                "backend": type(self).__name__}
