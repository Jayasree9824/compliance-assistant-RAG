from pathlib import Path

from src.ingestion.loader import load_documents


def test_load_documents_reads_sample_policies():
    data_dir = Path(__file__).resolve().parent.parent / "data" / "sample_policies"
    docs = list(load_documents(data_dir))
    doc_ids = {d.doc_id for d in docs}

    assert "aml_policy" in doc_ids
    assert "kyc_policy" in doc_ids
    assert "model_risk_policy" in doc_ids
    assert all(len(d.text) > 0 for d in docs)


def test_load_documents_missing_directory_raises():
    try:
        list(load_documents(Path("/nonexistent/path/for/testing")))
        assert False, "expected FileNotFoundError"
    except FileNotFoundError:
        pass
