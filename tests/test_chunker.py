from src.ingestion.chunker import _extract_section_hint, _sliding_window, chunk_document
from src.ingestion.loader import RawDocument


def test_extract_section_hint_numbered():
    assert _extract_section_hint("3.2 Transaction monitoring must ...") == "Section 3.2"


def test_extract_section_hint_no_number():
    assert _extract_section_hint("This is unstructured text.") == "General"


def test_sliding_window_short_text_returns_single_chunk():
    text = "one two three four five"
    result = _sliding_window(text, chunk_size=10, overlap=2)
    assert result == [text]


def test_sliding_window_creates_overlap():
    text = " ".join(f"word{i}" for i in range(20))
    result = _sliding_window(text, chunk_size=10, overlap=5)
    assert len(result) > 1
    # overlap check: last few words of chunk 1 should appear in chunk 2
    first_words = result[0].split()[-5:]
    second_words = result[1].split()[:5]
    assert first_words == second_words


def test_chunk_document_preserves_doc_id_and_source():
    doc = RawDocument(
        doc_id="aml_policy",
        source_path="/tmp/aml_policy.txt",
        text="1. Purpose\nThis is the purpose section.",
    )
    chunks = chunk_document(doc, chunk_size=500, overlap=50)
    assert len(chunks) >= 1
    assert all(c.doc_id == "aml_policy" for c in chunks)
    assert all(c.source_path == "/tmp/aml_policy.txt" for c in chunks)
    assert chunks[0].chunk_id == "aml_policy::chunk_1"
