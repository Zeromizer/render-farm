"""Print-size stills from a HyperFrames composition, in ONE capture.

HyperFrames clamps a composition's data-width/data-height to 4096 px
(MAX_VIEWPORT_DIMENSION in its compositionViewport.ts), so a poster for print
(1.5 m x 1.2 m at 150 dpi = 8858 x 7087) cannot be laid out at its final pixel
size. Builders worked round it by cutting the poster into tiles, rendering each
as its own still and stitching them, and every tile came back to the operator
as a separate "version".

`hyperframes snapshot --zoom x,y,w,h --zoom-scale N` does not have that cap: it
raises the page's deviceScaleFactor to N and screenshots the region, so the
layout is untouched and every vector (type, CSS, SVG) is rasterised at N x
density, and a bitmap shows its own pixels up to its native size. So the
composition stays at its design size (for example the reference's 1402 x 1122)
and the worker captures the whole frame at the scale that reaches the print
size. A sub-pixel rounding difference is fixed with a lanczos resize of at most
a few pixels, and the PNG gets a pHYs chunk so print software reads the dpi.

params.print (output_kind "still" only):
  width, height   final pixels (each 64-16384, at most 150 MP in total)
  dpi             optional, 30-1200: written into the PNG as pHYs
The aspect must match the composition's to within 1 %: the still is never
stretched. Lay the composition out at the poster's shape.
"""
import re
import struct
import zlib

MAX_SIDE = 16384          # Chrome's compositor texture limit
MAX_PIXELS = 150_000_000  # ~600 MB of RGBA in the browser
MAX_DESIGN_SIDE = 4096    # HyperFrames' own viewport clamp
ASPECT_TOLERANCE = 0.01

_ROOT_TAG = re.compile(r"<[a-zA-Z][^>]*\bdata-composition-id\b[^>]*>", re.S)


def _attr(tag, name):
    m = re.search(r"\b" + name + r"\s*=\s*[\"']?\s*(\d+)", tag)
    return int(m.group(1)) if m else None


def composition_size(html):
    """(width, height) of the first element carrying data-composition-id AND
    both sizes, the way HyperFrames finds its root. None when there is none."""
    for m in _ROOT_TAG.finditer(html):
        w, h = _attr(m.group(0), "data-width"), _attr(m.group(0), "data-height")
        if w and h:
            return w, h
    return None


def parse_spec(raw):
    """Validate params.print. Returns {width, height, dpi} or raises ValueError."""
    if not isinstance(raw, dict):
        raise ValueError("print must be an object {width, height, dpi?}")

    def whole(key, lo, hi):
        v = raw.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not lo <= v <= hi:
            raise ValueError(f"print.{key} must be a whole number {lo}-{hi}")
        return int(v)

    width, height = whole("width", 64, MAX_SIDE), whole("height", 64, MAX_SIDE)
    if width * height > MAX_PIXELS:
        raise ValueError(f"print is {width}x{height} = {width * height / 1e6:.0f} MP; the limit is {MAX_PIXELS // 1_000_000} MP")
    dpi = raw.get("dpi")
    if dpi is not None:
        if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or not 30 <= dpi <= 1200:
            raise ValueError("print.dpi must be 30-1200")
        dpi = float(dpi)
    return {"width": width, "height": height, "dpi": dpi}


def plan(spec, comp):
    """The zoom arguments for one capture of the whole composition at print size.

    Returns (zoom_args, scale). Raises ValueError when the shapes differ or the
    composition is bigger than HyperFrames will lay out."""
    if not comp:
        raise ValueError("print needs the entry's root element to carry data-composition-id, data-width and data-height")
    cw, ch = comp
    if cw > MAX_DESIGN_SIDE or ch > MAX_DESIGN_SIDE:
        raise ValueError(f"the composition is {cw}x{ch}; HyperFrames lays out at most {MAX_DESIGN_SIDE} px a side. "
                         "Lay it out at a design size (for example the reference's own pixels) and let print scale it")
    want = (spec["width"] / spec["height"]) / (cw / ch)
    if abs(want - 1) > ASPECT_TOLERANCE:
        raise ValueError(f"print {spec['width']}x{spec['height']} is not the shape of the composition {cw}x{ch} "
                         f"({abs(want - 1) * 100:.1f}% off); the still is never stretched. Lay the composition out at the print's shape")
    # Cover the target on both axes, so the fix-up below only ever shrinks.
    scale = max(spec["width"] / cw, spec["height"] / ch)
    return ["--zoom", f"0,0,{cw},{ch}", "--zoom-scale", f"{scale:.6f}"], scale


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise RuntimeError(f"not a PNG: {path}")
    return struct.unpack(">II", head[16:24])


def set_dpi(path, dpi):
    """Write (or replace) the pHYs chunk: pixels per metre on both axes."""
    ppm = int(round(dpi / 0.0254))
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"not a PNG: {path}")
    body = struct.pack(">IIB", ppm, ppm, 1)
    phys = struct.pack(">I", len(body)) + b"pHYs" + body + struct.pack(">I", zlib.crc32(b"pHYs" + body) & 0xFFFFFFFF)
    out, pos, placed = [data[:8]], 8, False
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        end = pos + 12 + length
        if kind != b"pHYs":
            out.append(data[pos:end])
        if kind == b"IHDR" and not placed:
            out.append(phys)
            placed = True
        pos = end
    with open(path, "wb") as f:
        f.write(b"".join(out))


def read_dpi(path):
    """dpi from pHYs, or None. For tests and the job log."""
    with open(path, "rb") as f:
        data = f.read()
    pos = 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        if data[pos + 4:pos + 8] == b"pHYs":
            ppm, _, unit = struct.unpack(">IIB", data[pos + 8:pos + 17])
            return ppm * 0.0254 if unit == 1 else None
        pos += 12 + length
    return None
