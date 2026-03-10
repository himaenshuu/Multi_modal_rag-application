from services.chunker import (
    split_text_recursive,
    parse_and_chunk_code,
    parse_and_chunk_raw_text,
)


def test_split_text_recursive():
    sample_text = "Paragraph 1 is here.\n\nParagraph 2 is right here.\n\nParagraph 3 is also here."
    chunks = split_text_recursive(sample_text, chunk_size=30, chunk_overlap=5)
    assert len(chunks) >= 3
    assert any("Paragraph 1" in c for c in chunks)


def test_parse_and_chunk_code():
    code_text = (
        "def process_data(x: int) -> int:\n"
        "    return x * 2\n\n"
        "class ModelPipeline:\n"
        "    def run(self):\n"
        "        pass\n"
    )
    chunks = parse_and_chunk_code(code_text.encode("utf-8"), "pipeline.py")
    assert len(chunks) >= 1
    assert chunks[0]["modality"] == "code"
    assert chunks[0]["file_path"] == "pipeline.py"


def test_parse_and_chunk_raw_text():
    text = "Hello world! This is a simple document test."
    chunks = parse_and_chunk_raw_text(text, "test.txt", "pdf")
    assert len(chunks) == 1
    assert chunks[0]["content"] == text
    assert chunks[0]["source_title"] == "test.txt"
