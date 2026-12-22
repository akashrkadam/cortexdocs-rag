from pathlib import Path
from unittest.mock import patch, MagicMock

from src.ingestion import load_pdf_pages


def create_mock_pdf(pages):
    reader = MagicMock()
    reader.pages = []

    for content in pages:
        page = MagicMock()
        page.extract_text.return_value = content
        reader.pages.append(page)

    return reader


def test_load_pdf_pages_success(tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.touch()

    reader = create_mock_pdf([
        "First page content",
        "Second page content"
    ])

    with patch("src.ingestion.PdfReader", return_value=reader):
        result = load_pdf_pages(tmp_path)

    assert len(result) == 2
    assert result[0]["text"] == "First page content"
    assert result[0]["metadata"]["source"] == "sample.pdf"
    assert result[0]["metadata"]["page"] == 1
    assert result[0]["metadata"]["document_id"] == "sample"


def test_empty_pages_are_skipped(tmp_path):
    (tmp_path / "sample.pdf").touch()

    reader = create_mock_pdf([
        "Valid content",
        "",
        "   ",
        "Another valid page"
    ])

    with patch("src.ingestion.PdfReader", return_value=reader):
        result = load_pdf_pages(tmp_path)

    assert len(result) == 2
    assert result[0]["metadata"]["page"] == 1
    assert result[1]["metadata"]["page"] == 4


def test_multiple_pdf_files(tmp_path):
    (tmp_path / "b.pdf").touch()
    (tmp_path / "a.pdf").touch()

    def mock_reader(path):
        return create_mock_pdf([Path(path).name])

    with patch(
        "src.ingestion.PdfReader",
        side_effect=mock_reader
    ):
        result = load_pdf_pages(tmp_path)

    assert len(result) == 2
    assert result[0]["metadata"]["source"] == "a.pdf"
    assert result[1]["metadata"]["source"] == "b.pdf"


def test_empty_directory(tmp_path):
    result = load_pdf_pages(tmp_path)

    assert result == []