import io

import pytest
from PIL import Image
from pypdf import PdfWriter

from backend.app.utils import file_utils


def test_image_exact_dimension_and_pixel_boundaries(tmp_path, monkeypatch):
    image_path = tmp_path / "bounded.png"
    Image.new("RGB", (8, 8)).save(image_path)
    monkeypatch.setattr(file_utils, "MAX_IMAGE_WIDTH", 8)
    monkeypatch.setattr(file_utils, "MAX_IMAGE_HEIGHT", 8)
    monkeypatch.setattr(file_utils, "MAX_IMAGE_PIXELS", 64)
    file_utils._validate_image_dimensions(str(image_path))
    monkeypatch.setattr(file_utils, "MAX_IMAGE_PIXELS", 63)
    with pytest.raises(ValueError, match="pixel count"):
        file_utils._validate_image_dimensions(str(image_path))


def test_pdf_page_count_and_render_workload_limits(tmp_path, monkeypatch):
    pdf = PdfWriter()
    pdf.add_blank_page(width=100, height=100)
    pdf.add_blank_page(width=100, height=100)
    path = tmp_path / "two-pages.pdf"
    with path.open("wb") as stream:
        pdf.write(stream)
    monkeypatch.setattr(file_utils, "MAX_PDF_PAGES", 1)
    with pytest.raises(ValueError, match="page count"):
        file_utils._validate_pdf_page_count(str(path))
    monkeypatch.setattr(file_utils, "MAX_PDF_PAGES", 2)
    monkeypatch.setattr(file_utils, "MAX_TOTAL_PROCESSING_PIXELS", 100)
    with pytest.raises(ValueError, match="workload"):
        file_utils._validate_pdf_page_count(str(path))


def test_malformed_pdf_is_rejected_without_rendering(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7 broken")
    with pytest.raises(ValueError, match="Invalid or unreadable PDF"):
        file_utils._validate_pdf_page_count(str(path))

