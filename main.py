import gc
import math
import requests
from collections import defaultdict
from typing import Optional
import fitz  # PyMuPDF
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="BuildCost Floor Plan Analyser")

# ---------------------------------------------------------------------------
# Scale constants  (PyMuPDF coordinates are in points: 1 pt = 1/72 inch)
# ---------------------------------------------------------------------------
SCALE_RATIO = 100               # drawing scale 1:100
PT_PER_MM   = 72.0 / 25.4      # ≈ 2.835 pt per mm


def real_mm_to_pt(mm: float) -> float:
    """Real-world mm → paper pt at 1:100 scale."""
    return (mm / SCALE_RATIO) * PT_PER_MM


def pt_to_real_m(pt: float) -> float:
    """Paper pt → real-world metres at 1:100 scale."""
    return round(pt / PT_PER_MM * SCALE_RATIO / 1000, 3)


def pt2_to_real_m2(pt2: float) -> float:
    """Paper pt² → real-world m² at 1:100 scale."""
    return round(pt2 / (PT_PER_MM ** 2) * (SCALE_RATIO ** 2) / 1_000_000, 2)


# Segment length thresholds (real-world mm converted to paper pt)
MIN_WALL_PT      = real_mm_to_pt(500)   # ≈ 14.2 pt  — structural walls only
MIN_KEEP_PT      = real_mm_to_pt(100)   # ≈  2.8 pt  — discard arrows / hatch
FURNITURE_MIN_PT = real_mm_to_pt(500)   # ≈ 14.2 pt  — furniture rect lower bound
FURNITURE_MAX_PT = real_mm_to_pt(2500)  # ≈ 70.9 pt  — furniture rect upper bound

ORTHO_TOL_PT     = 1.5    # max off-axis deviation (pt) for H/V classification
SNAP_TOL_PT      = 2.0    # endpoint-snapping radius (pt) for connectivity graph
MAX_PAGES        = 3

# Dimension annotation detection thresholds
ARROW_MAX_PT     = 15.0   # max tick-mark length in pt (≈ 5.3 mm paper)
ENDPOINT_RADIUS  = 3.0    # pt — search radius near line endpoints for tick marks
TEXT_SEARCH_PT   = 50.0   # pt — radius to find dimension text near annotation lines

PAGE_LOCATION_NAMES = ["ground_floor", "first_floor", "basement"]


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------

class AnalyseRequest(BaseModel):
    pdfUrl: str


class FloorData(BaseModel):
    perimeter: Optional[float] = None     # linear metres
    internalWalls: Optional[float] = None # linear metres
    area: Optional[float] = None          # m²


class FloorHeights(BaseModel):
    ground: Optional[float] = None        # metres
    first: Optional[float] = None
    basement: Optional[float] = None


class DimensionAnnotation(BaseModel):
    value: int
    unit: str
    location: str


class AnalyseResponse(BaseModel):
    groundFloor: FloorData
    firstFloor: FloorData
    basement: FloorData
    floorHeights: FloorHeights
    dimensionAnnotations: list[DimensionAnnotation]
    annotationsFound: bool
    confidence: str


# ---------------------------------------------------------------------------
# Segment extraction
# ---------------------------------------------------------------------------

# Type alias: (x1, y1, x2, y2, length_pt)
Seg = tuple[float, float, float, float, float]


def _ortho_seg(x1: float, y1: float, x2: float, y2: float) -> Optional[Seg]:
    """Return a Seg if the line is axis-aligned and long enough, else None."""
    dx, dy = abs(x2 - x1), abs(y2 - y1)
    length = math.hypot(dx, dy)
    if length < MIN_KEEP_PT:
        return None
    if dx > ORTHO_TOL_PT and dy > ORTHO_TOL_PT:
        return None  # diagonal — skip
    return (x1, y1, x2, y2, length)


def _is_black_line(color) -> bool:
    """
    Return True only for lines whose stroke colour is close to black.
    Accepts a PyMuPDF colour tuple (r, g, b) with values in [0, 1], or None.

    Pass:   all channels < 0.4  (near-black, dark grey)
    Reject: blue  — R < 0.3, G < 0.3, B > 0.5
    Reject: red   — R > 0.5, G < 0.3, B < 0.3
    Reject: None  (no stroke colour — treat as non-structural)
    """
    if color is None:
        return False
    # Expect a 3-tuple; handle greyscale scalar too
    if isinstance(color, (int, float)):
        return color < 0.4
    r, g, b = color[0], color[1], color[2]
    return r < 0.4 and g < 0.4 and b < 0.4


def extract_ortho_segments(page) -> list[Seg]:
    """Extract all horizontal and vertical line segments from page drawings,
    keeping only near-black strokes (filters out blue/red annotation colours)."""
    segs: list[Seg] = []
    for drawing in page.get_drawings():
        if not _is_black_line(drawing.get('color')):
            continue
        for item in drawing['items']:
            if item[0] == 'l':                      # explicit line segment
                p1, p2 = item[1], item[2]
                s = _ortho_seg(p1.x, p1.y, p2.x, p2.y)
                if s:
                    segs.append(s)
            elif item[0] == 're':                   # axis-aligned rectangle
                r = item[1]
                for coords in [
                    (r.x0, r.y0, r.x1, r.y0),      # top edge
                    (r.x0, r.y1, r.x1, r.y1),      # bottom edge
                    (r.x0, r.y0, r.x0, r.y1),      # left edge
                    (r.x1, r.y0, r.x1, r.y1),      # right edge
                ]:
                    s = _ortho_seg(*coords)
                    if s:
                        segs.append(s)
    return segs


# ---------------------------------------------------------------------------
# Dimension annotation detection
# ---------------------------------------------------------------------------

def _extract_all_line_segs(page) -> list[Seg]:
    """Extract ALL line segments (including diagonals) from drawings."""
    segs: list[Seg] = []
    for drawing in page.get_drawings():
        for item in drawing['items']:
            if item[0] == 'l':
                p1, p2 = item[1], item[2]
                length = math.hypot(p2.x - p1.x, p2.y - p1.y)
                if length > 0.1:
                    segs.append((p1.x, p1.y, p2.x, p2.y, length))
    return segs


def _is_diagonal_tick(x1: float, y1: float, x2: float, y2: float,
                      length: float) -> bool:
    """
    True if the line is short and diagonal at ~45° — characteristic of
    dimension-line tick marks / arrowheads.
    """
    if length >= ARROW_MAX_PT:
        return False
    dx, dy = abs(x2 - x1), abs(y2 - y1)
    # Both components must be significant (not axis-aligned)
    if dx < 0.5 or dy < 0.5:
        return False
    angle = math.degrees(math.atan2(dy, dx))
    # Tick marks typically sit at 30°–60° or 120°–150°
    return (30.0 <= angle <= 60.0) or (120.0 <= angle <= 150.0)


def _has_tick_near_endpoint(x1: float, y1: float, x2: float, y2: float,
                             tick_segs: list[Seg],
                             radius: float = ENDPOINT_RADIUS) -> bool:
    """Return True if either endpoint of a segment has a tick mark within *radius* pt."""
    for ex, ey in [(x1, y1), (x2, y2)]:
        for tx1, ty1, tx2, ty2, _ in tick_segs:
            for tx, ty in [(tx1, ty1), (tx2, ty2)]:
                if math.hypot(tx - ex, ty - ey) <= radius:
                    return True
    return False


def find_dimension_annotations(
        page, ortho_segs: list[Seg], location: str
) -> tuple[set[int], list[dict]]:
    """
    Identify dimension (annotation) lines among *ortho_segs* and extract
    nearby numeric text values.

    Returns:
        dim_indices  — set of indices into ortho_segs that are annotation lines
        annotations  — list of {"value": int, "unit": "mm", "location": str}
    """
    all_segs = _extract_all_line_segs(page)
    tick_segs = [s for s in all_segs if _is_diagonal_tick(*s)]

    dim_indices: set[int] = set()
    dim_line_segs: list[Seg] = []

    for i, seg in enumerate(ortho_segs):
        x1, y1, x2, y2, _ = seg
        if _has_tick_near_endpoint(x1, y1, x2, y2, tick_segs):
            dim_indices.add(i)
            dim_line_segs.append(seg)

    if not dim_line_segs:
        return dim_indices, []

    # Extract numeric text near dimension lines
    annotations: list[dict] = []
    seen_values: set[tuple] = set()   # deduplicate (value, approx_pos)

    try:
        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:      # 0 = text block
                continue
            for line_block in block.get("lines", []):
                for span in line_block.get("spans", []):
                    raw = span.get("text", "").strip()
                    # Accept plain integers only (e.g. "3600", "5100")
                    if not raw.isdigit():
                        continue
                    value = int(raw)
                    if value < 100 or value > 100_000:   # plausible mm range
                        continue
                    bbox = span.get("bbox")
                    if not bbox:
                        continue
                    tx = (bbox[0] + bbox[2]) / 2
                    ty = (bbox[1] + bbox[3]) / 2

                    # Check distance to the midpoint of each dimension line
                    for dx1, dy1, dx2, dy2, _ in dim_line_segs:
                        mx = (dx1 + dx2) / 2
                        my = (dy1 + dy2) / 2
                        if math.hypot(tx - mx, ty - my) <= TEXT_SEARCH_PT:
                            key = (value, round(tx / 5), round(ty / 5))
                            if key not in seen_values:
                                seen_values.add(key)
                                annotations.append({
                                    "value": value,
                                    "unit": "mm",
                                    "location": location,
                                })
                            break
    except Exception:
        pass

    return dim_indices, annotations


# ---------------------------------------------------------------------------
# Furniture rectangle detection
# ---------------------------------------------------------------------------

def detect_furniture_rects(page) -> list[tuple[float, float, float, float]]:
    """
    Return (x0, y0, x1, y1) for every closed rectangle whose real-world
    dimensions fall within [500 mm, 2500 mm] on both axes — these are
    furniture outlines and should be excluded from wall counts.
    """
    furniture: list[tuple[float, float, float, float]] = []
    for drawing in page.get_drawings():
        for item in drawing['items']:
            if item[0] == 're':
                r = item[1]
                w = abs(r.x1 - r.x0)
                h = abs(r.y1 - r.y0)
                if (FURNITURE_MIN_PT <= w <= FURNITURE_MAX_PT and
                        FURNITURE_MIN_PT <= h <= FURNITURE_MAX_PT):
                    furniture.append((r.x0, r.y0, r.x1, r.y1))
    return furniture


def seg_in_furniture(seg: Seg,
                     furniture: list[tuple[float, float, float, float]],
                     margin: float = 1.0) -> bool:
    """True if the segment lies entirely within any furniture bounding box."""
    x1, y1, x2, y2, _ = seg
    sx0, sx1 = min(x1, x2) - margin, max(x1, x2) + margin
    sy0, sy1 = min(y1, y2) - margin, max(y1, y2) + margin
    for fx0, fy0, fx1, fy1 in furniture:
        if fx0 <= sx0 and sx1 <= fx1 and fy0 <= sy0 and sy1 <= fy1:
            return True
    return False


# ---------------------------------------------------------------------------
# Connectivity graph
# ---------------------------------------------------------------------------

SnapKey = tuple[int, int]


def _snap(x: float, y: float) -> SnapKey:
    return (round(x / SNAP_TOL_PT), round(y / SNAP_TOL_PT))


def build_graph(segs: list[Seg]) -> tuple[dict, dict]:
    """
    Build node-coordinate map and adjacency list.
    Returns (coords: {SnapKey: (x,y)}, adj: {SnapKey: [SnapKey]}).
    """
    coords: dict[SnapKey, tuple[float, float]] = {}
    adj: dict[SnapKey, list[SnapKey]] = defaultdict(list)
    for x1, y1, x2, y2, _ in segs:
        k1, k2 = _snap(x1, y1), _snap(x2, y2)
        if k1 == k2:
            continue
        coords.setdefault(k1, (x1, y1))
        coords.setdefault(k2, (x2, y2))
        adj[k1].append(k2)
        adj[k2].append(k1)
    return coords, adj


def connected_components(adj: dict) -> list[set]:
    """Return all connected components via BFS."""
    visited: set[SnapKey] = set()
    components: list[set[SnapKey]] = []
    for start in adj:
        if start in visited:
            continue
        comp: set[SnapKey] = set()
        queue = [start]
        while queue:
            n = queue.pop()
            if n in visited:
                continue
            visited.add(n)
            comp.add(n)
            queue.extend(adj[n])
        components.append(comp)
    return components


# ---------------------------------------------------------------------------
# Polygon tracing (planar right-hand rule)
# ---------------------------------------------------------------------------

def trace_polygon(start: SnapKey,
                  sub_adj: dict[SnapKey, list[SnapKey]],
                  coords: dict[SnapKey, tuple[float, float]]
                  ) -> list[tuple[float, float]]:
    """
    Walk the graph clockwise from *start*, always taking the most clockwise
    turn at each junction.  Returns the polygon vertices on success, [] if
    no closed loop is found within len(coords)+5 steps.
    """
    path: list[SnapKey] = [start]
    prev: Optional[SnapKey] = None
    current = start

    for _ in range(len(coords) + 5):
        neighbors = [n for n in sub_adj.get(current, []) if n != prev]
        if not neighbors:
            break

        if len(neighbors) == 1:
            nxt = neighbors[0]
        else:
            cx, cy = coords[current]
            if prev is not None:
                px, py = coords[prev]
                in_angle = math.atan2(cy - py, cx - px)
            else:
                in_angle = math.atan2(-1.0, 0.0)  # default: heading up

            def _cw_key(n: SnapKey) -> float:
                nx, ny = coords[n]
                a = math.atan2(ny - cy, nx - cx)
                rel = (a - in_angle + math.pi) % (2 * math.pi) - math.pi
                return rel  # most negative ⟹ most clockwise

            nxt = min(neighbors, key=_cw_key)

        if nxt == start and len(path) >= 3:
            return [coords[k] for k in path]
        if nxt in path:
            break

        prev, current = current, nxt
        path.append(current)

    return []


def polygon_area(pts: list[tuple[float, float]]) -> float:
    """Shoelace formula — area in pt²."""
    n = len(pts)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1]
    return abs(area) / 2


def polygon_perimeter(pts: list[tuple[float, float]]) -> float:
    """Sum of edge lengths in pt."""
    n = len(pts)
    return sum(
        math.hypot(pts[(i + 1) % n][0] - pts[i][0],
                   pts[(i + 1) % n][1] - pts[i][1])
        for i in range(n)
    )


# ---------------------------------------------------------------------------
# Per-page analysis
# ---------------------------------------------------------------------------

def analyse_page(page, location: str = "ground_floor") -> dict:
    """
    Extract vector drawings from a PyMuPDF page and return:
      perimeter (m), internalWalls (m), area (m²),
      dimensionAnnotations (list), annotationsFound (bool).
    """
    # 1. Extract all H/V segments
    all_segs = extract_ortho_segments(page)

    # 2. Detect and remove dimension annotation lines from wall candidates
    dim_indices, annotations = find_dimension_annotations(page, all_segs, location)
    clean_segs = [s for i, s in enumerate(all_segs) if i not in dim_indices]

    # 3. Keep only segments ≥ 500 mm real-world for wall analysis
    wall_segs = [s for s in clean_segs if s[4] >= MIN_WALL_PT]

    if not wall_segs:
        return {
            "perimeter": None, "internalWalls": None, "area": None,
            "dimensionAnnotations": annotations,
            "annotationsFound": len(annotations) > 0,
        }

    # 4. Detect furniture to exclude from internal-wall count
    furniture = detect_furniture_rects(page)

    # 5. Build graph and find connected components
    coords, adj = build_graph(wall_segs)
    components = connected_components(adj)
    if not components:
        return {
            "perimeter": None, "internalWalls": None, "area": None,
            "dimensionAnnotations": annotations,
            "annotationsFound": len(annotations) > 0,
        }

    # 6. Largest component (by node count) = outer-wall contour
    outer_comp = max(components, key=len)

    # 7. Trace the outer polygon
    outer_nodes = outer_comp & set(coords.keys())
    start = min(outer_nodes, key=lambda k: (coords[k][0], coords[k][1]))
    sub_adj: dict[SnapKey, list[SnapKey]] = {
        n: [nb for nb in adj[n] if nb in outer_comp]
        for n in outer_comp
    }
    outer_pts = trace_polygon(start, sub_adj, coords)

    result: dict = {
        "perimeter": None, "internalWalls": None, "area": None,
        "dimensionAnnotations": annotations,
        "annotationsFound": len(annotations) > 0,
    }

    if len(outer_pts) >= 3:
        result["perimeter"] = pt_to_real_m(polygon_perimeter(outer_pts))
        result["area"]      = pt2_to_real_m2(polygon_area(outer_pts))
    else:
        # Fallback: axis-aligned bounding box of the outer component
        pts_xy = [coords[k] for k in outer_nodes if k in coords]
        if pts_xy:
            xs = [p[0] for p in pts_xy]
            ys = [p[1] for p in pts_xy]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            result["perimeter"] = pt_to_real_m(2 * (w + h))
            result["area"]      = pt2_to_real_m2(w * h)

    # 8. Internal walls: segments not in outer component, not in furniture
    inner_segs = [
        s for s in wall_segs
        if _snap(s[0], s[1]) not in outer_comp
        and _snap(s[2], s[3]) not in outer_comp
        and not seg_in_furniture(s, furniture)
    ]
    if inner_segs:
        result["internalWalls"] = pt_to_real_m(sum(s[4] for s in inner_segs))

    return result


# ---------------------------------------------------------------------------
# PDF driver
# ---------------------------------------------------------------------------

def download_pdf(url: str) -> bytes:
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return r.content
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download PDF: {e}")


def analyse_pdf_pages(pdf_bytes: bytes) -> list[dict]:
    """Analyse the first MAX_PAGES pages of a PDF using vector drawings."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    results = []
    for page_num in range(min(len(doc), MAX_PAGES)):
        location = PAGE_LOCATION_NAMES[page_num] if page_num < len(PAGE_LOCATION_NAMES) else f"page_{page_num}"
        results.append(analyse_page(doc[page_num], location=location))
        gc.collect()
    doc.close()
    return results


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/analyse-floor-plan", response_model=AnalyseResponse)
async def analyse_floor_plan(body: AnalyseRequest):
    pdf_bytes = download_pdf(body.pdfUrl)
    pages = analyse_pdf_pages(pdf_bytes)

    if not pages:
        raise HTTPException(status_code=422, detail="PDF contains no pages.")

    def get_page(n: int) -> dict:
        return pages[n] if n < len(pages) else {}

    ground = get_page(0)
    first  = get_page(1)
    bsmt   = get_page(2)

    # Collect all annotations across pages
    all_annotations: list[DimensionAnnotation] = []
    for page_data in pages:
        for ann in page_data.get("dimensionAnnotations", []):
            all_annotations.append(DimensionAnnotation(**ann))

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
            internalWalls=bsmt.get("internalWalls"),
            area=bsmt.get("area"),
        ),
        floorHeights=FloorHeights(ground=2.4, first=2.4, basement=2.2),
        dimensionAnnotations=all_annotations,
        annotationsFound=len(all_annotations) > 0,
        confidence="medium",
    )


@app.get("/health")
def health():
    return {"status": "ok"}
