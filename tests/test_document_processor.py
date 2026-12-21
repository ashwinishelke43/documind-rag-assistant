from document_processor import split_into_chunks


def test_split_into_chunks_keeps_all_words():
    words = " ".join(f"word{i}" for i in range(1200))
    chunks = split_into_chunks(words, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert chunks[0].startswith("word0")
    assert chunks[-1].endswith("word1199")


def test_split_into_chunks_invalid_size():
    try:
        split_into_chunks("hello world", chunk_size=0)
        assert False, "Expected ValueError"
    except ValueError:
        assert True


def test_split_into_chunks_invalid_overlap():
    try:
        split_into_chunks("hello world", chunk_size=10, overlap=10)
        assert False, "Expected ValueError"
    except ValueError:
        assert True
