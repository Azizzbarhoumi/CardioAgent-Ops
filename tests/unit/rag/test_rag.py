"""Unit tests for the RAG engine (pymupdf4llm tables, table-safe chunking, figure fallback, bilingual retrieval)."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

os.environ.setdefault("RAG_FORCE_HASH_EMBEDDINGS", "true")
os.environ.setdefault("QDRANT_IN_MEMORY", "true")

from rag_engine.chunking.chunker import chunk_documents
from rag_engine.chunking.splitter import chunk_text
from rag_engine.configs.settings import DEFAULT_GUIDELINES_DIR, DEFAULT_MULTILINGUAL_MODEL, RAGConfig, rag_settings
from rag_engine.ingestion.loader import Document, load_documents
from rag_engine.parsing.cleaner import clean_guideline_text
from rag_engine.parsing.figure_parser import figures_by_page_markdown, parse_pdf_figures
from rag_engine.parsing.pdf_parser import parse_pdf_to_markdown
from rag_engine.pipeline.rag_pipeline import RAGPipeline
from rag_engine.vector_store.qdrant_store import QdrantStore


def test_default_embedding_model_is_multilingual():
    cfg = RAGConfig()
    assert cfg.embedding_model_name == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert rag_settings.embedding_model == DEFAULT_MULTILINGUAL_MODEL


def test_clean_guideline_text_preserves_markdown_tables():
    raw = "Intro   text.\r\n\r\n| Class | Level | Recommendation |\n| --- | --- | --- |\n| Class I | Level B | Perform TTE |\n\nFooter."
    cleaned = clean_guideline_text(raw)
    assert "| Class | Level | Recommendation |" in cleaned
    assert "| Class I | Level B | Perform TTE |" in cleaned


def test_table_safe_chunking_keeps_markdown_table_intact():
    prose_before = " ".join(f"Clinical sentence {i}." for i in range(25))
    table = (
        "| Recommendation | Class | Level |\n"
        "| --- | --- | --- |\n"
        "| Transthoracic echocardiography for severe AS | I | B |\n"
        "| Surgical AVR in symptomatic severe AS | I | B |\n"
        "| Heart Team evaluation for TAVI vs SAVR | I | C |"
    )
    prose_after = " ".join(f"Follow-up note {i}." for i in range(25))
    full_text = f"{prose_before}\n\n{table}\n\n{prose_after}"

    chunks = chunk_text(full_text, chunk_size=260, chunk_overlap=40)
    assert len(chunks) >= 3
    table_chunks = [c for c in chunks if "| Recommendation | Class | Level |" in c]
    assert len(table_chunks) == 1
    # Every single row of the table must stay together in that chunk
    assert table in table_chunks[0]


def test_load_guidelines_falls_back_to_builtin_esc(tmp_path: Path):
    docs = load_documents(tmp_path)
    assert len(docs) >= 3
    assert any("systolic" in d.text.lower() for d in docs)


def test_load_real_esc_pdfs_preserves_tables_and_utf8_accents():
    assert DEFAULT_GUIDELINES_DIR.is_dir()
    pdf_2022 = DEFAULT_GUIDELINES_DIR / "ESC 2022.pdf"
    pdf_2025 = DEFAULT_GUIDELINES_DIR / "ESC 2025.pdf"
    assert pdf_2022.is_file()
    assert pdf_2025.is_file()

    docs = load_documents(DEFAULT_GUIDELINES_DIR)
    sources = {doc.source for doc in docs}
    assert {"ESC 2022.pdf", "ESC 2025.pdf"}.issubset(sources)

    text_by_source = {doc.source: doc.text for doc in docs}
    assert "é" in text_by_source["ESC 2022.pdf"]
    # ESC 2025 guidelines contain Markdown tables extracted by pymupdf4llm
    assert "|" in text_by_source["ESC 2025.pdf"]


def test_figure_parser_fallback_when_vlm_disabled_or_offline(monkeypatch: pytest.MonkeyPatch):
    pdf_2025 = DEFAULT_GUIDELINES_DIR / "ESC 2025.pdf"
    assert pdf_2025.is_file()

    # 1. Disabled VLM parsing -> returns caption-only ExtractedFigure entries cleanly
    monkeypatch.setenv("ENABLE_VLM_PARSING", "false")
    figs = parse_pdf_figures(pdf_2025, enable_vlm=False, max_figures=3)
    assert len(figs) >= 1
    assert figs[0].vlm_markdown is None
    assert "Figure" in figs[0].to_markdown()

    # 2. Enabled VLM parsing with unreachable Ollama -> falls back gracefully without raising
    def fail_post(*args, **kwargs):
        raise httpx.ConnectError("Ollama offline")

    monkeypatch.setattr("rag_engine.parsing.figure_parser.httpx.Client.post", fail_post)
    figs_offline = parse_pdf_figures(
        pdf_2025,
        enable_vlm=True,
        ollama_base_url="http://127.0.0.1:59998",
        max_figures=2,
    )
    assert len(figs_offline) >= 1
    assert figs_offline[0].vlm_markdown is None
    assert figs_offline[0].caption

    # 3. Page markdown helper returns valid Markdown blocks
    by_page = figures_by_page_markdown(pdf_2025, enable_vlm=False)
    assert len(by_page) >= 1


def test_chunk_documents_preserves_metadata():
    docs = [Document(text="A" * 600, source="esc.md", doc_id="doc1", metadata={"topic": "systolic"})]
    chunks = chunk_documents(docs, chunk_size=250, chunk_overlap=50)
    assert len(chunks) >= 3
    assert chunks[0].source == "esc.md"
    assert chunks[0].metadata["topic"] == "systolic"


def test_rag_pipeline_real_pdfs_english_and_french_queries():
    store = QdrantStore(host=":memory:", collection_name="test_real_pdfs_bilingual")
    pipeline = RAGPipeline(guidelines_dir=DEFAULT_GUIDELINES_DIR, store=store)
    count = pipeline.index_guidelines(recreate_collection=True)
    assert count >= 20

    en_results = pipeline.query("systolic murmur aortic stenosis echocardiography")
    assert len(en_results) == 3
    assert all(0.0 <= item.score <= 1.0 for item in en_results)
    assert {item.source for item in en_results} & {"ESC 2022.pdf", "ESC 2025.pdf"}

    fr_results = pipeline.query("souffle cardiaque rétrécissement aortique ETT")
    assert len(fr_results) == 3
    assert all(0.0 <= item.score <= 1.0 for item in fr_results)
    fr_text = " ".join(item.text.lower() for item in fr_results)
    assert any(term in fr_text for term in ("aorti", "ett", "valve", "valvul", "systol"))
