import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from document_processor import split_into_chunks


def test_splits_long_text_with_overlap():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = split_into_chunks(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert chunks[0].split()[-1] in chunks[1].split()


def test_empty_text_returns_empty_list():
    assert split_into_chunks("   ") == []


def test_invalid_chunk_size_raises():
    with pytest.raises(ValueError):
        split_into_chunks("hello", chunk_size=0)


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        split_into_chunks("hello", chunk_size=10, overlap=10)
