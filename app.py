from __future__ import annotations

import csv
import html
import io
import json
import math
import os
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import PurePosixPath
from typing import Any

import requests
# pyrefly: ignore[missing-import]
import streamlit as st


st.set_page_config(page_title="Marginalia · Document research", page_icon="✳", layout="wide")

SUPPORTED = {".pdf", ".docx", ".pptx", ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".html", ".htm", ".xml", ".py"}
STOP_WORDS = set("a an and are as at be been but by can could did do does for from had has have he her hers him his how i if in into is it its may might more most no not of on or our she should so than that the their them then there these they this those to too up us was we were what when where which who why will with would you your".split())


@dataclass
class Passage:
    doc: str
    location: str
    text: str
    tokens: list[str]
    embedding: list[float] | None = None


def tokens(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[\w'-]+", text, flags=re.UNICODE) if len(w) > 1 and w.lower() not in STOP_WORDS]


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self.parts.append(text)


def read_file(name: str, data: bytes) -> list[tuple[str, str]]:
    """Return (location, text) units while keeping uploaded bytes in memory."""
    ext = PurePosixPath(name.replace("\\", "/")).suffix.lower()
    if ext == ".pdf":
        # pyrefly: ignore[missing-import]
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return [(f"Page {i}", page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
    if ext == ".docx":
        # pyrefly: ignore[missing-import]
        from docx import Document
        doc = Document(io.BytesIO(data))
        units = [(f"Paragraph {i}", p.text) for i, p in enumerate(doc.paragraphs, 1) if p.text.strip()]
        for ti, table in enumerate(doc.tables, 1):
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            units.append((f"Table {ti}", "\n".join(rows)))
        return units
    if ext == ".pptx":
        # pyrefly: ignore[missing-import]
        from pptx import Presentation
        pres = Presentation(io.BytesIO(data))
        units = []
        for i, slide in enumerate(pres.slides, 1):
            parts = [shape.text for shape in slide.shapes if getattr(shape, "has_text_frame", False) and shape.text.strip()]
            units.append((f"Slide {i}", "\n".join(parts)))
        return units
    text = data.decode("utf-8-sig", errors="replace")
    if ext in {".html", ".htm", ".xml"}:
        parser = TextExtractor()
        parser.feed(text)
        text = "\n".join(parser.parts)
    elif ext in {".csv", ".tsv"}:
        delimiter = "\t" if ext == ".tsv" else ","
        try:
            rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
            text = "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
        except csv.Error:
            pass
    elif ext == ".json":
        try:
            text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
        except json.JSONDecodeError:
            pass
    return [("Document", text)]


def split_units(units: list[tuple[str, str]], max_words: int = 190, overlap: int = 35) -> list[tuple[str, str]]:
    chunks = []
    for location, text in units:
        words = text.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            end = min(start + max_words, len(words))
            chunks.append((location, " ".join(words[start:end])))
            if end == len(words):
                break
            start = end - overlap
    return chunks


def build_index(files: list[tuple[str, bytes]]) -> tuple[list[Passage], dict[str, Any]]:
    passages: list[Passage] = []
    previews: dict[str, Any] = {}
    for name, raw in files:
        units = read_file(name, raw)
        previews[name] = units
        for location, body in split_units(units):
            terms = tokens(body)
            if terms:
                passages.append(Passage(name, location, body, terms))
    return passages, previews


def bm25(query_tokens: list[str], passages: list[Passage]) -> list[float]:
    if not passages:
        return []
    n = len(passages)
    avgdl = sum(len(p.tokens) for p in passages) / n or 1
    dfs = Counter(term for p in passages for term in set(p.tokens))
    scores = []
    for passage in passages:
        counts = Counter(passage.tokens)
        score = 0.0
        for term in query_tokens:
            tf, df = counts[term], dfs.get(term, 0)
            if tf:
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(passage.tokens) / avgdl))
        scores.append(score)
    return scores


def embed(text: str, key: str) -> list[float]:
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    response = requests.post(url, params={"key": key}, json={"model": "models/gemini-embedding-001", "content": {"parts": [{"text": text[:8000]}]}}, timeout=30)
    response.raise_for_status()
    return response.json()["embedding"]["values"]


def cosine(a: list[float], b: list[float]) -> float:
    denom = math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    return sum(x*y for x, y in zip(a, b)) / denom if denom else 0.0


def ask_gemini(question: str, sources: list[Passage], key: str, model: str) -> str:
    context = "\n\n".join(f"[{i}] {p.doc} — {p.location}\n{p.text}" for i, p in enumerate(sources, 1))
    prompt = ("Answer the question using only the supplied excerpts. Cite every factual claim using the source labels exactly, e.g. [1]. "
              "If the excerpts do not answer it, say so plainly.\n\nEXCERPTS:\n" + context + "\n\nQUESTION:\n" + question)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    response = requests.post(url, params={"key": key}, json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.2}}, timeout=60)
    response.raise_for_status()
    return "".join(part.get("text", "") for part in response.json()["candidates"][0]["content"]["parts"])


def upload_payload(uploads: list[Any]) -> list[tuple[str, bytes]]:
    result = []
    for item in uploads:
        name = item.name
        raw = item.getvalue()
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                for entry in archive.infolist():
                    path = PurePosixPath(entry.filename)
                    if entry.is_dir() or path.suffix.lower() not in SUPPORTED:
                        continue
                    result.append((str(path), archive.read(entry)))
        elif PurePosixPath(name).suffix.lower() in SUPPORTED:
            result.append((name, raw))
    return result


def init_state() -> None:
    for key, initial in {"passages": [], "previews": {}, "files": [], "chat": [], "embeddings_ready": False, "section_index": 0}.items():
        if key not in st.session_state:
            st.session_state[key] = initial


init_state()
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;color:#243b5a;}
.stApp {background:#f4f8fd;color:#243b5a;}
.block-container {padding-top:1.2rem;max-width:1500px;}
[data-testid="stSidebar"] {background:#e9f1fb;border-right:1px solid #d2e0f1;}
[data-testid="stSidebar"] > div:first-child {padding-top:1.2rem;}
.brand {font:600 25px 'Playfair Display',serif;color:#163d70;margin:0 0 2px;}
.brand-sub {font-size:12px;color:#6680a1;margin-bottom:18px;}
.topbar {background:#fff;border:1px solid #d4e1f0;border-radius:13px;padding:17px 20px;margin-bottom:14px;box-shadow:0 4px 16px #244b780a;}
.top-title {font:600 23px 'Playfair Display',serif;color:#183b67;}
.top-sub {font-size:12px;color:#6f83a0;margin-top:4px;}
.pill {display:inline-block;background:#edf4fc;border:1px solid #d4e2f2;color:#315b89;border-radius:20px;padding:6px 11px;font-size:11px;margin-left:5px;}
.panel {background:#fff;border:1px solid #d5e1ef;border-radius:13px;padding:16px 18px;margin:0 0 12px;box-shadow:0 3px 14px #244b7808;}
.panel-title {font:600 17px 'Playfair Display',serif;color:#24486f;margin-bottom:3px;}
.panel-sub {font-size:11px;color:#8193aa;}
.document-page {background:#fff;border:1px solid #d4e1f0;border-radius:12px;padding:25px;min-height:370px;box-shadow:0 4px 15px #244b7809;}
.document-title {font:600 18px 'Playfair Display',serif;color:#24486f;border-bottom:2px solid #5b91cc;padding-bottom:10px;margin-bottom:13px;}
.document-content {white-space:pre-wrap;line-height:1.75;font-size:13px;color:#425b7b;max-height:340px;overflow:auto;}
.assistant-panel {min-height:405px;}
.stButton button[kind="primary"] {background:#3478bd;border-color:#3478bd;color:#fff;border-radius:9px;}
.stButton button[kind="primary"]:hover {background:#245f9a;border-color:#245f9a;color:#fff;}
div[data-testid="stMetric"] {background:#eef4fb;border:1px solid #d5e1ef;padding:12px;border-radius:10px;}
div[data-testid="stMetricLabel"] {color:#607b9d;}
div[data-testid="stMetricValue"] {color:#244f80;}
div[data-testid="stExpander"] {background:#f8fbff;border:1px solid #d5e1ef;border-radius:10px;}
div[data-testid="stTextArea"] textarea, div[data-testid="stTextInput"] input {background:#fff;color:#243b5a;border-color:#cbd9e9;border-radius:9px;}
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {background:#fff;border-color:#cbd9e9;color:#243b5a;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="brand">✳ Marginalia</div><div class="brand-sub">Document Intelligence</div>', unsafe_allow_html=True)
    nav = st.radio("Workspace", ["Dashboard", "My Documents", "Search", "AI Tools", "Settings"], label_visibility="collapsed")
    st.divider()
    st.caption("WORKSPACE")
    st.selectbox("Collection", ["My Space", "Research"], label_visibility="collapsed")
    st.markdown("**Quick upload**")
    uploads = st.file_uploader("Choose files", type=[x[1:] for x in sorted(SUPPORTED)] + ["zip"], accept_multiple_files=True, label_visibility="collapsed", help="Select files or upload a ZIP archive of a folder.")
    folder_uploads = st.file_uploader("Choose a folder", type=[x[1:] for x in sorted(SUPPORTED)], accept_multiple_files="directory", label_visibility="collapsed", help="Select a folder to include supported files and nested folders.")
    all_uploads = list(uploads or []) + list(folder_uploads or [])
    if st.button("＋  Index documents", type="primary", use_container_width=True, disabled=not all_uploads):
        try:
            with st.spinner("Reading documents and building the passage index…"):
                file_data = upload_payload(all_uploads)
                passages, previews = build_index(file_data)
                st.session_state.files = file_data
                st.session_state.passages = passages
                st.session_state.previews = previews
                st.session_state.chat = []
                st.session_state.embeddings_ready = False
                st.session_state.section_index = 0
            st.success(f"Indexed {len(file_data)} files and {len(passages)} passages.")
        except Exception as exc:
            st.error(f"Could not read documents: {exc}")
    if st.session_state.files and st.button("Clear this session", use_container_width=True):
        st.session_state.files = []
        st.session_state.passages = []
        st.session_state.previews = {}
        st.session_state.chat = []
        st.session_state.embeddings_ready = False
        st.session_state.section_index = 0
        st.rerun()
    st.divider()
    st.markdown("**Gemini API key**")
    default_key = os.getenv("GEMINI_API_KEY", "")
    secret_key = ""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    if "gemini_key" not in st.session_state:
        st.session_state.gemini_key = default_key or secret_key
    key_value = st.text_input("Gemini API key", type="password", key="gemini_key", placeholder="Enter your API key", label_visibility="collapsed")
    st.caption("Key stays in this session.")

files = st.session_state.files
active_name = files[0][0] if files else ""
file_names = [name for name, _ in files]
if files and st.session_state.get("active_document") not in file_names:
    st.session_state.active_document = file_names[0]
if files:
    active_name = st.session_state.get("active_document", file_names[0])

key = st.session_state.get("gemini_key", "")
with st.container():
    head_left, head_right = st.columns([1.45, 1], vertical_alignment="center")
    with head_left:
        title = PurePosixPath(active_name).name if active_name else "Document Intelligence"
        st.markdown(f'<div class="topbar"><div class="top-title">{html.escape(title)}</div><div class="top-sub">My Space · Workspace: Research · Model: Gemini</div></div>', unsafe_allow_html=True)
    with head_right:
        key_badge = "API key ready" if key else "API key needed"
        st.markdown(f'<div style="text-align:right;margin:10px 0 22px"><span class="pill">My Space</span><span class="pill">● {key_badge}</span><span class="pill">Docs: {len(files)}</span><span class="pill">Chunks: {len(st.session_state.passages)}</span></div>', unsafe_allow_html=True)

center, assistant = st.columns([1.55, 1], gap="medium")
with center:
    st.markdown('<div class="panel"><div class="panel-title">Document preview</div><div class="panel-sub">Extracted pages, slides, and document text</div></div>', unsafe_allow_html=True)
    if files and active_name in st.session_state.previews:
        active_name = st.selectbox("Document", file_names, label_visibility="collapsed", key="active_document")
        units = st.session_state.previews[active_name]
        if units:
            section_names = [location for location, _ in units]
            idx = min(st.session_state.section_index, len(units)-1)
            nav_prev, page_label, nav_next = st.columns([1, 1.5, 1])
            with nav_prev:
                if st.button("‹  Prev", use_container_width=True, disabled=idx == 0):
                    st.session_state.section_index = max(0, idx-1)
                    st.rerun()
            with page_label:
                st.markdown(f"<div style='text-align:center;padding-top:9px;color:#58789e'>{section_names[idx]} · {idx+1} of {len(units)}</div>", unsafe_allow_html=True)
            with nav_next:
                if st.button("Next  ›", use_container_width=True, disabled=idx >= len(units)-1):
                    st.session_state.section_index = min(len(units)-1, idx+1)
                    st.rerun()
            body = units[idx][1] or "No text could be extracted from this section."
            st.markdown(f'<div class="document-page"><div class="document-title">{html.escape(PurePosixPath(active_name).name)} — {html.escape(section_names[idx])}</div><div class="document-content">{html.escape(body)}</div></div>', unsafe_allow_html=True)
            st.markdown('<div class="panel" style="margin-top:12px"><div class="panel-title">Document metadata</div></div>', unsafe_allow_html=True)
            size = next((len(data) for name, data in files if name == active_name), 0)
            meta = st.columns(4)
            with meta[0]: st.caption("SIZE"); st.write(f"{size/1024:.1f} KB")
            with meta[1]: st.caption("TYPE"); st.write(PurePosixPath(active_name).suffix.upper().lstrip("."))
            with meta[2]: st.caption("SECTIONS"); st.write(len(units))
            with meta[3]: st.caption("STATUS"); st.write("Indexed")
            with st.expander("Document processing stats"):
                st.write(f"{sum(1 for p in st.session_state.passages if p.doc == active_name)} searchable passages")
        else:
            st.info("No text could be extracted from this document.")
    else:
        st.markdown('<div class="document-page"><div class="document-title">Your document preview</div><div class="document-content">Upload one or more documents from the left sidebar, then select Index documents. Extracted pages and slides will appear here.</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel" style="margin-top:12px"><div class="panel-title">Document metadata</div><div class="panel-sub">File size · type · sections · index status</div></div>', unsafe_allow_html=True)

with assistant:
    st.markdown('<div class="panel"><div class="panel-title">Document Intelligence</div><div class="panel-sub">Marginalia Assistant · Hybrid RAG</div></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Ask a question about your documents**")
        def choose_prompt(prompt: str) -> None:
            st.session_state.assistant_question = prompt
        for prompt in ["Summarise the main ideas", "List key recommendations", "Define the key terms"]:
            st.button(prompt, use_container_width=True, on_click=choose_prompt, args=(prompt,))
        question = st.text_area("Question", placeholder="Ask Document Intelligence…", height=90, label_visibility="collapsed", key="assistant_question")
        top_k = st.selectbox("Sources", [3, 5, 8], index=1, label_visibility="collapsed", key="source_count")
        semantic = st.checkbox("Blend in semantic search", value=False, help="Gemini embeddings send passage text to Google's API.")
        if st.button("Ask Document Intelligence  ↑", type="primary", use_container_width=True, disabled=not st.session_state.passages or not question.strip()):
            passages = st.session_state.passages
            lexical = bm25(tokens(question), passages)
            ranked = lexical[:]
            if semantic and key:
                try:
                    with st.spinner("Preparing semantic search…"):
                        for p in passages:
                            if p.embedding is None:
                                p.embedding = embed(p.text, key)
                        qvec = embed(question, key)
                        sem_scores = [cosine(qvec, p.embedding or []) for p in passages]
                        lex_max = max(lexical, default=0) or 1
                        ranked = [0.55 * (score / lex_max) + 0.45 * max(value, 0) for score, value in zip(lexical, sem_scores)]
                except Exception as exc:
                    st.warning(f"Semantic search unavailable; using BM25. {exc}")
            indices = sorted(range(len(passages)), key=lambda i: ranked[i], reverse=True)[:top_k]
            sources = [passages[i] for i in indices if ranked[i] > 0]
            if not sources:
                sources = [passages[i] for i in sorted(range(len(passages)), key=lambda i: lexical[i], reverse=True)[:top_k]]
            if key:
                try:
                    answer = ask_gemini(question, sources, key, st.session_state.get("gemini_model", "gemini-2.5-flash"))
                except Exception as exc:
                    answer = "The model request failed. Here are the closest passages from your documents."
                    st.warning(f"Model request failed: {exc}")
            else:
                answer = "Add a Gemini API key in the sidebar to generate an answer. Here are the closest matching passages."
            st.session_state.chat.append({"question": question, "answer": answer, "sources": sources})
    if st.session_state.chat:
        turn = st.session_state.chat[-1]
        st.markdown('<div class="panel"><div class="panel-title">Answer</div></div>', unsafe_allow_html=True)
        st.markdown(turn["answer"])
        with st.expander(f"Sources · {len(turn['sources'])}", expanded=True):
            for i, passage in enumerate(turn["sources"], 1):
                st.markdown(f"**[{i}] {html.escape(PurePosixPath(passage.doc).name)} · {passage.location}**")
                st.write(passage.text)
    elif not st.session_state.passages:
        st.info("Add files from the sidebar and index them to start asking questions.")

if nav == "Settings":
    with st.expander("Model and privacy settings"):
        st.selectbox("Gemini model", ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"], key="gemini_model")
        st.write("Uploaded documents, passages, embeddings, and conversations stay in this active session's memory and are cleared when it ends. Gemini receives retrieved text when you request answers or enable semantic search.")

