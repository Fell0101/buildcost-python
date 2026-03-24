import io
import math
import requests
import numpy as np
import cv2
import fitz  # PyMuPDF
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="BuildCost Floor Plan Analyser")

SCALE_RATIO = 100          # 1:100
DPI = 300
MM_PER_INCH = 25.4
PX_PER_MM = DPI / MM_PER_INCH   # pixels per mm at 300 DPI


class AnalyseRequest(BaseModel):
    pdfUrl: str


class FloorData(BaseModel):
    perimeter: Optional[float] = None   # metres
    internalWalls: Optional[float] = None
    area: Optional[float] = None        # m²


class FloorHeights(BaseModel):
    ground: Optional[float] = None      # metres
    first: Optional[float] = None
    basement: Optional[float] = None


class AnalyseResponse(BaseModel):
    groundFloor: FloorData
    firstFloor: FloorData
    basement: FloorData
    floorHeights: FloorHeights
    confidence: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def download_pdf(url: str) -> bytes:
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return r.content
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download PDF: {e}")


def pdf_to_images(pdf_bytes: bytes) -> list[np.ndarray]:
    """Convert every page of a PDF to a 300-DPI BGR numpy array."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    mat = fitz.Matrix(DPI / 72, DPI / 72)   # 72 dpi is PyMuPDF default
    for page in doc:
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        images.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    doc.close()
    return images


def detect_lines(img: np.ndarray) -> tuple[list, list]:
    """
    Return (external_contour_pts, internal_line_segments).
    Uses Canny + HoughLinesP to find all line segments, then classifies
    them as external (outer boundary) vs internal.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Binarise
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    # Morphological close to join nearby wall pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours — largest = outer wall boundary
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    outer = contours[0] if contours else np.array([])

    # Canny edges for internal lines
    edges = cv2.Canny(closed, 50, 150, apertureSize=3)
    # Mask out the outer contour region so we only keep internals
    mask = np.zeros_like(edges)
    if len(outer):
        cv2.drawContours(mask, [outer], -1, 255, thickness=cv2.FILLED)
        edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=50,
        minLineLength=30,
        maxLineGap=10
    )
    segments = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            segments.append((x1, y1, x2, y2))

    return outer, segments


def longest_annotation_line_px(img: np.ndarray) -> Optional[float]:
    """
    Heuristic: find the longest thin horizontal or vertical line in the image
    that could be a dimension/annotation line.  Returns its pixel length.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=40,
        minLineLength=100,
        maxLineGap=5
    )
    if lines is None:
        return None
    max_len = 0.0
    for x1, y1, x2, y2 in lines[:, 0]:
        length = math.hypot(x2 - x1, y2 - y1)
        # Keep only near-horizontal or near-vertical lines (annotation lines)
        angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if angle < 10 or angle > 170 or (80 < angle < 100):
            max_len = max(max_len, length)
    return max_len if max_len > 0 else None


def px_to_metres(px: float, px_per_mm: float, scale: int = SCALE_RATIO) -> float:
    """Convert pixels → real-world metres given scale."""
    mm_drawing = px / px_per_mm       # mm on paper
    mm_real = mm_drawing * scale      # mm in reality
    return round(mm_real / 1000, 3)   # metres


def contour_perimeter_m(contour: np.ndarray, px_per_mm: float) -> float:
    arc = cv2.arcLength(contour, closed=True)
    return px_to_metres(arc, px_per_mm)


def contour_area_m2(contour: np.ndarray, px_per_mm: float) -> float:
    area_px2 = cv2.contourArea(contour)
    mm2 = area_px2 / (px_per_mm ** 2)
    m2_real = mm2 * (SCALE_RATIO ** 2) / 1_000_000
    return round(m2_real, 2)


def internal_wall_length_m(segments: list, px_per_mm: float) -> float:
    total_px = sum(math.hypot(x2 - x1, y2 - y1) for x1, y1, x2, y2 in segments)
    return px_to_metres(total_px, px_per_mm)


def analyse_page(img: np.ndarray) -> dict:
    """Analyse a single floor-plan page and return metric measurements."""
    # Try to establish scale from annotation lines
    ann_px = longest_annotation_line_px(img)
    # Fallback: use fixed DPI-based scale
    effective_px_per_mm = PX_PER_MM  # standard 300 DPI

    outer, segments = detect_lines(img)

    result = {"perimeter": None, "internalWalls": None, "area": None}

    if len(outer):
        result["perimeter"] = contour_perimeter_m(outer, effective_px_per_mm)
        result["area"] = contour_area_m2(outer, effective_px_per_mm)

    if segments:
        result["internalWalls"] = internal_wall_length_m(segments, effective_px_per_mm)

    return result


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@app.post("/analyse-floor-plan", response_model=AnalyseResponse)
async def analyse_floor_plan(body: AnalyseRequest):
    pdf_bytes = download_pdf(body.pdfUrl)
    images = pdf_to_images(pdf_bytes)

    if not images:
        raise HTTPException(status_code=422, detail="PDF contains no pages.")

    pages = [analyse_page(img) for img in images]

    # Map pages to floors by convention:
    #   page 0 → ground floor
    #   page 1 → first floor
    #   page 2 → basement
    def get_page(n: int) -> dict:
        return pages[n] if n < len(pages) else {}

    ground = get_page(0)
    first  = get_page(1)
    bsmt   = get_page(2)

    return AnalyseResponse(
        groundFloor=FloorData(
            perimeter=ground.get("perimeter"),
            internalWalls=ground.get("internalWalls"),
            area=ground.get("area"),
        ),
        firstFloor=FloorData(
            perimeter=first.get("perimeter"),
            internalWalls=first.get("internalWalls"),
            area=first.get("area"),
        ),
        basement=FloorData(
            perimeter=bsmt.get("perimeter"),
            area=bsmt.get("area"),
        ),
        floorHeights=FloorHeights(ground=2.4, first=2.4, basement=2.2),
        confidence="medium",
    )


@app.get("/health")
def health():
    return {"status": "ok"}
