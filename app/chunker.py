"""
父子块切分。

为什么要切两层？
  - 子块（200 字）：短、语义集中，向量检索更准 —— 负责被「搜到」
  - 父块（1000 字）：长、上下文完整，给大模型回答用 —— 负责被「答出」
搜到子块后，把它所属的父块整体交给模型，就是简历里写的「子块召回、父块供上下文」。
"""
import hashlib
import re
from typing import Iterator

from .config import settings

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
ANCHOR_RE = re.compile(r"\s*\{\s*#[^}]*\}\s*$")  # 有些文档标题带 { #anchor } 锚点，去掉
# 中英文句子结束符，切子块时优先在这些符号后断开
BREAK_RE = re.compile(r"[。！？；\n]|(?<=[,.;:!?])\s+")


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def split_by_headings(text: str) -> list[tuple[str, str]]:
    """按 markdown 标题把一篇文档拆成若干节，返回 [(标题层级路径, 这一节的正文), ...]"""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]
    sections = []
    stack: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        level, title = len(m.group(1)), ANCHOR_RE.sub("", m.group(2)).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        body = text[m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        path = " > ".join(t for _, t in stack)
        sections.append((path, body))
    return sections


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _windows(text: str, size: int, overlap: int) -> Iterator[str]:
    """按字符数滑窗切分，优先在句子结束处断开。"""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # 在窗口后半段找一个断句点
            cut = max(text.rfind(ch, start + size // 2, end) for ch in "。！？；\n. ")
            if cut > start:
                end = cut + 1
        yield text[start:end].strip()
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)


def split_parents(heading: str, body: str, doc_title: str) -> list[str]:
    """把一节正文切成若干父块，每块不超过 parent_chars。"""
    max_chars = settings.parent_chars
    prefix = f"{doc_title} > {heading}" if heading else doc_title
    units = _paragraphs(body)
    parents: list[str] = []
    buf = ""
    for unit in units:
        if len(unit) > max_chars:  # 单段超长（大段代码）：先滑窗切
            if buf:
                parents.append(buf)
                buf = ""
            for w in _windows(unit, max_chars, 100):
                parents.append(w)
            continue
        if len(buf) + len(unit) + 1 > max_chars:
            parents.append(buf)
            buf = unit
        else:
            buf = f"{buf}\n\n{unit}" if buf else unit
    if buf:
        parents.append(buf)
    return parents


def split_children(parent_text: str, heading: str) -> list[str]:
    """把父块切成子块。子块前面拼上标题路径，向量检索时才有上下文。"""
    child_prefix = f"{heading}\n" if heading else ""
    return [child_prefix + w for w in _windows(parent_text, settings.child_chars, settings.child_overlap)]


def chunk_document(doc: dict) -> list[dict]:
    """一篇文档 -> 若干父块，每个父块带自己的子块列表。"""
    parents = []
    text = doc["text"]
    if doc["kind"] == "issue":
        sections = [("", text)]
    else:
        sections = split_by_headings(text)
    for heading, body in sections:
        if len(body.strip()) < 30:
            continue
        for i, ptext in enumerate(split_parents(heading, body, doc["title"])):
            children_texts = split_children(ptext, f"{doc['title']} > {heading}" if heading else doc["title"])
            children = [
                {"cid": content_hash(ctext), "text": ctext, "hash": content_hash(ctext)} for ctext in children_texts
            ]
            parents.append(
                {
                    "pid": content_hash(f"{doc['id']}|{heading}|{i}"),
                    "doc_id": doc["id"],
                    "title": f"{doc['title']} > {heading}" if heading else doc["title"],
                    "url": doc["url"],
                    "kind": doc["kind"],
                    "text": ptext,
                    "hash": content_hash(ptext),
                    "children": children,
                }
            )
    return parents
