import numpy as np
import pytest

from src.chunking import build_child_chunks, build_chunks
from src.embeddings import embed_corpus
from src.vector_index import NumpyIndex


def test_child_chunks_carry_job_identity(rows):
    # Bug 2: each child must say which job and company it is from.
    for chunk in build_child_chunks(0, rows[0]):
        assert chunk.text.startswith("J1 | Product Manager | Acme")


def test_empty_fields_are_left_out(rows):
    parents, _ = build_chunks(rows)
    assert "nan" not in parents[4].text.lower()
    assert "Skills Required" not in parents[4].text


def test_job_without_children_still_retrievable(retriever):
    # Bug 5: J5 has no child chunks; it used to crash Retriever([]).
    hits = retriever.retrieve("UI/UX Designer Hooli", allowed_rows=np.array([4]))
    assert [h.row_id for h in hits] == [4]
    assert "Hooli" in hits[0].evidence[0]


def test_allowed_rows_restricts_results(retriever):
    hits = retriever.retrieve("product manager", allowed_rows=np.array([1, 2]))
    assert {h.row_id for h in hits} <= {1, 2}


def test_best_match_ranks_first(retriever):
    hits = retriever.retrieve("backend APIs python django")
    assert hits[0].row_id == 2


def test_index_handles_k_larger_than_data():
    index = NumpyIndex(np.eye(3, dtype=np.float32))
    assert len(index.search(np.array([1, 0, 0], dtype=np.float32), top_k=10)) == 3
    assert index.search(np.array([1, 0, 0], dtype=np.float32), top_k=2, allowed=np.array([], dtype=int)) == []
    with pytest.raises(ValueError):
        index.search(np.array([1, 0, 0], dtype=np.float32), top_k=0)


def test_corpus_embeddings_are_cached(tmp_path, embedder):
    class CountingEmbedder:
        model_id = "counting"
        calls = 0

        def embed(self, texts):
            CountingEmbedder.calls += 1
            return embedder.embed(texts)

        def __init__(self):
            pass

    e = CountingEmbedder()
    first = embed_corpus(e, ["a b", "c d"], str(tmp_path))
    second = embed_corpus(e, ["a b", "c d"], str(tmp_path))
    assert CountingEmbedder.calls == 1
    assert np.allclose(first, second)
