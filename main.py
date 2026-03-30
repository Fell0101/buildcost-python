import gc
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
DPI = 150                  # Reduced from 300 to cut memory usage ~75%
MM_PER_INCH = 25.4
PX_PER_MM = DPI / MM_PER_INCH   # pixels per mm at 150 DPI  (~5.9 px/mm)
MAX_PAGES = 3              # Only process first 3 pages

# Wall detection thresholds
# Architectural walls are ≥ 0.5 mm on paper; annotation/furniture lines are ≤ 0.2 mm.
# At 150 DPI, 0.3 mm ≈ 1.8 px — use 3 px erosion kernel to strip thin lines.
MIN_WALL_THICKNESS_PX = 3

# Minimum wall segment to count: 500 mm real-world at 1:100 = 5 mm on paper.
# At 150 DPI: 5 mm × PX_PER_MM ≈ 30 px.
MIN_WALL_LENGTH_PX = int(5 * PX_PER_MM)   # ~30 px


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


def detect_lines(gray: np.ndarray) -> tuple[list, list]:
    """
    Return (external_contour_pts, internal_wall_segments).
    Accepts a grayscale (single-channel) image.

    Strategy:
    1. Binarise (invert: walls become white).
    2. Erode with MIN_WALL_THICKNESS_PX kernel — thin annotation/furniture lines
       (< 3 px wide) disappear entirely; thick wall pixels survive.
    3. Dilate back to restore wall body.
    4. Morphological close to join fragmented wall segments.
    5. Largest external contour = building outer boundary (external walls).
    6. HoughLinesP inside that boundary with MIN_WALL_LENGTH_PX minimum =
       internal walls only; segments < 500 mm real-world are discarded.
    """
    # Step 1: binarise — dark lines on white paper → white lines on black
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    # Step 2: erode to strip thin lines (annotations, furniture, dimension lines)
    wall_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (MIN_WALL_THICKNESS_PX, MIN_WALL_THICKNESS_PX)
    )
    thick_only = cv2.erode(thresh, wall_kernel, iterations=1)

    # Step 3: dilate back to restore approximate wall shape
    wall_mask = cv2.dilate(thick_only, wall_kernel, iterations=2)

    # Step 4: morphological close to bridge small gaps in wall lines
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(wall_mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)

    # Step 5: external contour — largest connected region = building footprint
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    outer = contours[0] if contours else np.array([])

    # Step 6: detect internal wall segments (Hough on thick-line edges, inside boundary)
    edges = cv2.Canny(wall_mask, 50, 150, apertureSize=3)
    if len(outer):
        mask = np.zeros_like(edges)
        cv2.drawContours(mask, [outer], -1, 255, thickness=cv2.FILLED)
        edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=40,
        minLineLength=MIN_WALL_LENGTH_PX,   # discard segments < 500 mm real-world
        maxLineGap=15,
    )
    segments = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            if math.hypot(x2 - x1, y2 - y1) >= MIN_WALL_LENGTH_PX:
                segments.append((x1, y1, x2, y2))

    return outer, segments


def longest_annotation_line_px(gray: np.ndarray) -> Optional[float]:
    """
    Heuristic: find the longest thin horizontal or vertical line (dimension/annotation).
    Accepts a grayscale (single-channel) image.
    """
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=40,
        minLineLength=100,
        maxLineGap=5,
    )
    if lines is None:
        return None
    max_len = 0.0
    for x1, y1, x2, y2 in lines[:, 0]:
        length = math.hypot(x2 - x1, y2 - y1)
        angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if angle < 10 or angle > 170 or (80 < angle < 100):
            max_len = max(max_len, length)
    return max_len if max_len > 0 else None


def px_to_metres(px: float, px_per_mm: float, scale: int = SCALE_RATIO) -> float:
    """Convert pixels → real-world metres given scale."""
    mm_drawing = px / px_per_mm
    mm_real = mm_drawing * scale
    return round(mm_real / 1000, 3)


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


def analyse_page(gray: np.ndarray) -> dict:
    """Analyse a single floor-plan page (grayscale) and return metric measurements."""
    effective_px_per_mm = PX_PER_MM  # 150 DPI scale

    outer, segments = detect_lines(gray)

    result = {"perimeter": None, "internalWalls": None, "area": None}

    if len(outer):
        result["perimeter"] = contour_perimeter_m(outer, effective_px_per_mm)
        result["area"] = contour_area_m2(outer, effective_px_per_mm)

    if segments:
        result["internalWalls"] = internal_wall_length_m(segments, effective_px_per_mm)

    return result


def analyse_pdf_pages(pdf_bytes: bytes) -> list[dict]:
    """
    Convert first MAX_PAGES pages of a PDF to grayscale and analyse each immediately,
    releasing image memory after each page to stay within Railway 512 MB limit.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    mat = fitz.Matrix(DPI / 72, DPI / 72)
    results = []
    page_count = min(len(doc), MAX_PAGES)

    for page_num in range(page_count):
        page = doc[page_num]
        # Render as grayscale — ~66% less memory than RGB
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)

        result = analyse_page(img)
        results.append(result)

        # Release page image memory immediately
        del img
        del pix
        gc.collect()

    doc.close()
    return results


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@app.post("/analyse-floor-plan", response_model=AnalyseResponse)
async def analyse_floor_plan(body: AnalyseRequest):
    pdf_bytes = download_pdf(body.pdfUrl)
    pages = analyse_pdf_pages(pdf_bytes)

    if not pages:
        raise HTTPException(status_code=422, detail="PDF contains no pages.")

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
