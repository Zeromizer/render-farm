"""plate_restore: put the dealer's real plate / badge artwork back onto a generated car clip, on the frames where
the car is parked or settling slowly. No AI model, CPU only (OpenCV + numpy), a minute or two per clip.

Why this and not fix_lettering (H3 redraw): H3 redraws the letters, so it can misspell and boil; this copies the
artwork exactly and holds it pixel-still while the car is still. It cannot follow a fast, small or blurred plate
(Ole 911 approach clip: it locked onto the road), so it only works on the run of frames around a still anchor and
leaves every other frame as the clip drew it, with a short cross-fade where the fix starts or ends.

Built on Product Text Restore (ptr_core.py, vendored, MIT): its per-shot erase of the clip's melted print and its
print transfer with the clip's own softness. Its tracking is NOT used beyond the anchor frame: it fits the pose on
the clip's own garbled letters, which re-draw every frame, so a parked plate jittered 1-2 px and doubled
("SSTEP WGN", Kah Motor 2026-12-03). Measured fixes, in order (all in this file):
  1. anchor pose      ptr_core.track on a few frames around the anchor, seeded by the agent's box (clip px)
  2. outline lock     every frame registered straight to the anchor on the plate OUTLINE + bumper, letters masked
                      (ECC homography); a frame that did not move takes the anchor pose exactly (snap)
  3. run              the unbroken run of frames around the anchor that locked, are >= min_plate_px wide and move
                      slowly; everything outside is left as the clip drew it
  4. path repair      frames whose corners leave the car's smooth path (a failed fit) are rebuilt from good
                      neighbours and ECC-refined against the nearest one; rebuilt frames at the run's ends dropped
  5. alignment check  the plate's own edges must sit where the anchor's did, relative to the pose, within align_px:
                      the run is cut at the first frame that fails (a print offset from the real plate = doubling)
  6. render           ptr_core.render, "print only", art strokes thickened so ~1 px lines survive (scaled to the
                      plate's size), restore area inset from the plate edge (no bumper smear), on a crop
  7. fade             original -> fixed over fade frames where the run starts / ends inside the clip
  8. checks + proof   stillness (a still plate must not change more than the clip's own), report, proof sheet

Usage: python restore.py <spec.json>. Spec:
  clip, out, proof, report             paths
  anchor_frame                         default -1 (last frame)
  elements: [{name, art, box: [x0,y0,x1,y1] in CLIP pixels on the anchor frame, reads}]
  options (all optional): see DEFAULTS
Prints PHASE / PROGRESS lines for the runner.
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "extract"))
import ptr_core as core  # noqa: E402

DEFAULTS = {
    "min_plate_px": 60.0,      # plate width (frame px) below which letters cannot hold detail: refuse / end the run
    "anchor_window": 10,       # frames each side of the anchor searched for the anchor pose
    "min_pose_iou": 0.7,       # the artwork match must cover the plate's own edges this well, else use the edges
    "lock_pad": 0.3,           # outline-lock window = plate grown by this share of its width
    "lock_inner": 0.04,        # letters mask = plate shrunk by this share per side
    "lock_min_cc": 0.85,
    "snap_px": 0.3,
    "max_speed": 0.15,         # plate centre motion per frame, as a share of the plate width
    "repair_win": 10, "repair_k": 2.0, "repair_rel": 0.04, "repair_min_px": 1.5,
    "refine_min_cc": 0.9, "refine_max_move": 4.0,
    "align_px": 2.5,           # max shift of the plate's own edges vs the anchor, frame px (or align_rel x width);
    "align_rel": 0.05,         # cut at two frames in a row over it, or one over twice it. A doubled print is a
                               # half-letter off (~6 px on a 70 px plate); one blurred frame can read 2.4 px (Freed)
    "align_min_strength": 0.4,  # a side's edge weaker than this share of its anchor strength counts as off
    "bold_at_80px": 4.0,       # art stroke growth (px at 1200 px art width) for an 80 px wide plate
    "inset": 0.04,             # restore area inset from the art's edges, share of its shorter side
    "margin": 0.0,             # ptr_core's own margin (0 = its default +3% for a given mask). NOT 0.001: with the
                               # inset that made its softness read the plate border as 14.9 px of blur (synthetic test)
    "soften": 1.0,
    "area": "print only",
    "fade": 8,
    "min_run_warn": 12,
    "min_art_gain": 0.05,      # the fixed plate must read more like the artwork than the clip's did, by this much
    "lettering_inside": 0.9,   # lettering-only artwork: share of its match that must lie inside the plate
    "no_lettering_match": 0.15,  # the clip reads under this like the artwork: no lettering there to repair
    "min_art_match": 0.65,     # ... and at least this much (gradient correlation, straightened plate). Calibrated on
                               # 4 plates (2026-12-03): Kah Motor Freed/STEP WGN/HR-V clean at 0.73/0.82/0.92
                               # (+0.11/+0.09/+0.07); Ole 911 doubled at 0.55 (+0.03). Revisit with more clips.
    "crf": 14,
}
ART_W = 1200


def emit(kind, msg):
    print(f"{kind} {msg}", flush=True)


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------ video I/O
def ffmpeg_tool(name):
    try:
        from common import find_ffmpeg_tool
        return find_ffmpeg_tool(name)
    except Exception:  # noqa: BLE001 - tests run without the worker tree
        import shutil
        return shutil.which(name) or name


def probe_rate(path):
    """Exact frame rate as a string ffmpeg accepts ('24/1', '30000/1001')."""
    try:
        out = subprocess.run([ffmpeg_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=r_frame_rate", "-of", "csv=p=0", path], capture_output=True, text=True, timeout=60)
        r = out.stdout.strip().split("\n")[0]
        if "/" in r and float(r.split("/")[0]) > 0:
            return r
    except Exception:  # noqa: BLE001
        pass
    fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) or 24.0
    return f"{fps:.6f}"


def read_clip(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames)


def write_clip(frames, rate, src, out, crf):
    """Raw RGB frames + the source's audio, exact frame count (-frames:v, never -shortest: it dropped a frame)."""
    n, h, w = frames.shape[:3]
    cmd = [ffmpeg_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", rate, "-i", "-",
           "-i", src, "-map", "0:v:0", "-map", "1:a?", "-frames:v", str(n),
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-c:a", "copy",
           "-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed writing the output clip")


# ------------------------------------------------------------------------------------------------ helpers
def plate_face(img, min_area=0.2, max_area=0.92, min_rect=0.88):
    """In a PHOTO of a plate (bumper, frame or grille around it), the plate's face: the largest four-sided region
    that is plate-shaped, fills its rectangle and has the car around it (touches the image border on at most one
    side). Returns its corners (tl, tr, br, bl) in image px, or None when the image already is the plate.
    Live jobs 12-04/12-08 (Titan, Car Regency Odyssey) passed dealer photos of the plate on the car; the whole photo
    was taken as the plate face, so its letters could not line up (match 0.35)."""
    h, w = img.shape[:2]
    s = 800.0 / max(h, w)
    g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    gh, gw = g.shape
    e = cv2.dilate(cv2.Canny(g, 40, 120), np.ones((3, 3), np.uint8))
    _, t = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tol = 0.01 * max(gw, gh)
    best = None
    for m in (255 - e, t, 255 - t):                       # regions between edges; bright face; dark face
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((max(3, gw // 60),) * 2, np.uint8))
        for c in cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            hull = cv2.convexHull(c)
            a = cv2.contourArea(hull)
            if not (min_area * gw * gh <= a <= max_area * gw * gh):
                continue
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(hull)
            if rw * rh <= 0 or a / (rw * rh) < min_rect or not 1.4 <= max(rw, rh) / max(1e-3, min(rw, rh)) <= 8:
                continue
            x, y, bw, bh = cv2.boundingRect(hull)
            if (x <= tol) + (y <= tol) + (x + bw >= gw - tol) + (y + bh >= gh - tol) > 1:
                continue
            q = None
            peri = cv2.arcLength(hull, True)
            for eps in (0.01, 0.02, 0.03, 0.05):
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if len(ap) == 4:
                    q = ap.reshape(4, 2).astype(np.float32)
                    break
            if q is None:
                q = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.float32)
            if best is None or a > best[0]:
                best = (a, q)
    if best is None:
        return None
    q = best[1] / s
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(1))), 0)
    if q[1, 0] < q[3, 0]:
        q = q[[0, 3, 2, 1]]
    return q


def load_art(path, info=None):
    """The artwork as float RGB at most ART_W wide, its mask (alpha, else all ones) and its source width. A photo
    of the plate on a car is cropped to the plate's face first (info["cropped_from_photo"] = the corners)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"cannot read the artwork {os.path.basename(path)}")
    alpha = None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[..., 3].astype(np.float32) / 255.0
        img = img[..., :3]
    if alpha is None or alpha.min() > 0.99:               # cut-out artwork (real alpha) is the plate by definition
        q = plate_face(img)
        if q is not None:
            fw_ = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
            fh_ = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
            M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [fw_, 0], [fw_, fh_], [0, fh_]]))
            img = cv2.warpPerspective(img, M, (fw_, fh_), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            alpha = None
            if info is not None:
                info["cropped_from_photo"] = np.round(q, 1).tolist()
    src_w = img.shape[1]
    if img.shape[1] > ART_W:
        s = ART_W / img.shape[1]
        size = (ART_W, max(8, round(img.shape[0] * s)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mask = (alpha > 0.5).astype(np.float32) if alpha is not None else np.ones(rgb.shape[:2], np.float32)
    return rgb, mask, src_w


def quad_of(H, quad):
    return core._project(H, quad).astype(np.float64)


def width_of(q):
    return float(np.linalg.norm(q[1] - q[0]))


def iou_box(q, box):
    x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
    ix = max(0.0, min(x1, box[2]) - max(x0, box[0]))
    iy = max(0.0, min(y1, box[3]) - max(y0, box[1]))
    inter = ix * iy
    union = (x1 - x0) * (y1 - y0) + (box[2] - box[0]) * (box[3] - box[1]) - inter
    return inter / union if union > 0 else 0.0


def gray(f):
    return cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY)


def window_ecc(fa, fb, H_a, H_guess, quad, pad, inner, motion, min_cc):
    """Pose in frame b from the pose H_a in frame a: ECC (motion) on the plate outline + surroundings with the
    lettering masked, in a window around both poses, seeded by H_guess. Returns (H_b, cc) or (None, cc)."""
    fh, fw = fa.shape[:2]
    qa = quad_of(H_a, quad).astype(np.float32)
    qg = quad_of(H_guess, quad).astype(np.float32)
    w = width_of(qa)
    x0 = int(max(0, min(qa[:, 0].min(), qg[:, 0].min()) - pad * w))
    y0 = int(max(0, min(qa[:, 1].min(), qg[:, 1].min()) - pad * w))
    x1 = int(min(fw, max(qa[:, 0].max(), qg[:, 0].max()) + pad * w))
    y1 = int(min(fh, max(qa[:, 1].max(), qg[:, 1].max()) + pad * w))
    if x1 - x0 < 16 or y1 - y0 < 8:
        return None, 0.0
    up = max(1.0, 240.0 / max(1, x1 - x0))
    S = np.array([[up, 0, -x0 * up], [0, up, -y0 * up], [0, 0, 1.0]])
    size = (int(round((x1 - x0) * up)), int(round((y1 - y0) * up)))

    def win(f):
        return cv2.GaussianBlur(cv2.warpPerspective(gray(f), S, size, flags=cv2.INTER_CUBIC), (0, 0), 1.0)
    c = qa.mean(axis=0)
    m = np.full((size[1], size[0]), 255, np.uint8)
    cv2.fillConvexPoly(m, np.round(core._project(S, c + (qa - c) * (1 - 2 * inner))).astype(np.int32), 0)
    G = S @ H_guess @ np.linalg.inv(H_a) @ np.linalg.inv(S)
    G = G / G[2, 2]
    init = (G if motion == cv2.MOTION_HOMOGRAPHY else G[:2]).astype(np.float32)
    try:
        cc, W = cv2.findTransformECC(win(fa), win(fb), init, motion,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), m, 5)
    except cv2.error:
        return None, 0.0
    if cc < min_cc:
        return None, float(cc)
    W = W.astype(np.float64)
    if W.shape[0] == 2:
        W = np.vstack([W, [0, 0, 1]])
    return core._norm(np.linalg.inv(S) @ W @ S @ H_a), float(cc)


# ------------------------------------------------------------------------------------------------ steps
def anchor_pose(frames, art, mask, anchor, box, o, lettering=False):
    """ptr_core.track on a few frames around the anchor, seeded by the agent's box; the pose at the anchor.
    lettering=True: art is only the lettering (trim_to_lettering), so the match must sit INSIDE the plate rather than
    cover it, and there is no plate-edge fallback."""
    n = len(frames)
    a0, a1 = max(0, anchor - int(o["anchor_window"])), min(n, anchor + int(o["anchor_window"]) + 1)
    sub = frames[a0:a1].astype(np.float32) / 255.0
    try:
        trk = core.track(sub, art, track_mask=mask, regions={anchor - a0: tuple(float(v) for v in box)},
                         split_shots=False, log=lambda *_: None, progress=lambda *_: None)
    except Exception as e:  # noqa: BLE001
        raise LookupError(f"the artwork was not found in the box on frame {anchor}: {e}") from e
    quad = np.asarray(trk["quad"], np.float32)
    H = trk["H"][anchor - a0]
    edges = edge_rect(frames[anchor], box)
    ref_rect = edges if edges is not None else box
    if H is not None and iou_box(quad_of(H, quad), ref_rect) >= float(o["min_pose_iou"]):
        return H, quad, float(trk["conf"][anchor - a0] or 0.0), "artwork match"
    if lettering:
        if H is not None and inside_share(quad_of(H, quad), ref_rect) >= float(o["lettering_inside"]):
            return H, quad, float(trk["conf"][anchor - a0] or 0.0), "lettering match"
        raise LookupError(f"the artwork's lettering was not found inside the plate on frame {anchor}")
    # The artwork match did not cover the plate (letters too garbled to match): take the plate's own edges.
    if edges is None:
        raise LookupError(f"the artwork was not found on the plate in the box on frame {anchor}, and the plate's own "
                          "edges are too faint to use; check the box is around the whole plate, in clip pixels on "
                          "that frame. If the clip shows no plate there (a bare panel or an empty bracket), "
                          "restore_lettering cannot add one: use patch_clip")
    ah, aw = art.shape[:2]
    src = np.float32([[0, 0], [aw, 0], [aw, ah], [0, ah]])
    x0, y0, x1, y1 = edges
    dst = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    q = np.float32([[0, 0], [aw, 0], [aw, ah], [0, ah]])
    return core._norm(cv2.getPerspectiveTransform(src, dst).astype(np.float64)), q, 0.9, "plate edges"


def inside_share(q, rect, pad=0.1):
    """Share of quad q's area inside rect (grown by pad of its size), 0 when q covers under a fifth of the rect."""
    x0, y0, x1, y1 = rect
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    r = np.float32([[x0 - px, y0 - py], [x1 + px, y0 - py], [x1 + px, y1 + py], [x0 - px, y1 + py]])
    q = np.float32(q)
    aq = abs(cv2.contourArea(q))
    if aq <= 0 or aq < 0.2 * (x1 - x0) * (y1 - y0):
        return 0.0
    inter, _ = cv2.intersectConvexConvex(cv2.convexHull(q), r)
    return float(inter) / aq


def trim_to_lettering(art, mask, thr=0.24):
    """The artwork cut down to its lettering (ink against the plate's own colour) with a small margin, for a clip
    whose plate Seedance drew in other proportions: the Titan plate (12-04) is 5:1 on the dealer's photo and 3.4:1 in
    the clip with the logo drawn larger, so the whole face pinned to the clip's plate put the letters at the wrong
    size, while the lettering alone lines up with the clip's letters. None when there is nothing to trim."""
    if mask.min() < 0.5:
        return None
    g = cv2.cvtColor((np.clip(art, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    ink = (np.abs(g - float(np.median(g))) > thr).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(ink)
    if len(xs) < 50:
        return None
    h, w = g.shape
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    mx, my = int(0.06 * (x1 - x0)), int(0.2 * (y1 - y0))
    x0, x1, y0, y1 = max(0, x0 - mx), min(w, x1 + mx + 1), max(0, y0 - my), min(h, y1 + my + 1)
    if (x1 - x0) > 0.85 * w and (y1 - y0) > 0.85 * h:
        return None
    return art[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy(), [x0, y0, x1, y1]


def edge_rect(frame, box):
    """The plate's own rectangle near the agent's box: each side moved to the strongest edge within 15% of the
    box size (profiles over the middle 60% of the other axis, so corners and letters weigh little). None when a
    side has no clear edge."""
    g = cv2.GaussianBlur(gray(frame).astype(np.float32), (0, 0), 0.8)
    fh, fw = g.shape
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    ry = slice(int(max(0, y0 + 0.2 * h)), int(min(fh, y1 - 0.2 * h)))
    rx = slice(int(max(0, x0 + 0.2 * w)), int(min(fw, x1 - 0.2 * w)))
    px = gx[ry].mean(axis=0)
    py = gy[:, rx].mean(axis=1)
    out, found = [], 0
    for prof, c, size in ((px, x0, w), (px, x1, w), (py, y0, h), (py, y1, h)):
        lo, hi = int(max(0, c - 0.15 * size)), int(min(len(prof) - 1, c + 0.15 * size))
        seg = prof[lo:hi + 1]
        if len(seg) < 3 or seg.max() < 3.0 * (np.median(prof) + 1e-3):
            out.append(float(c))                   # no clear edge on this side (a plate on a black grille): keep it
            continue
        found += 1
        i = int(np.argmax(seg))
        d = 0.0
        if 0 < i < len(seg) - 1:
            a, b, cc = seg[i - 1], seg[i], seg[i + 1]
            den = a - 2 * b + cc
            d = float((a - cc) / (2 * den)) if den != 0 else 0.0
        out.append(lo + i + d + 0.5)
    if found < 2:
        return None
    x0, x1, y0, y1 = out
    if x1 - x0 < 0.6 * w or y1 - y0 < 0.6 * h:
        return None
    return [x0, y0, x1, y1]


def outline_lock(frames, Ha, quad, anchor, o):
    """Every frame registered straight to the anchor (homography on the outline, letters masked), seeded by the
    last frame that locked. Frames that did not move take the anchor pose exactly. Returns H list (None = lost)."""
    n = len(frames)
    H = [None] * n
    H[anchor] = Ha
    qa = quad_of(Ha, quad)
    for step in (-1, 1):
        prev = Ha
        t = anchor + step
        while 0 <= t < n:
            Ht, _ = window_ecc(frames[anchor], frames[t], Ha, prev, quad, o["lock_pad"], o["lock_inner"],
                               cv2.MOTION_HOMOGRAPHY, o["lock_min_cc"])
            if Ht is not None:
                if np.abs(quad_of(Ht, quad) - qa).max() < float(o["snap_px"]):
                    Ht = Ha
                H[t] = Ht
                prev = Ht
            else:
                break                     # the run is unbroken by construction: stop at the first lost frame
            t += step
    return H


def cut_run(H, quad, anchor, frame_shape, o):
    """Trim to the unbroken run around the anchor where the plate is wide enough, fully in the picture and slow."""
    n = len(H)
    fh, fw = frame_shape
    minw = float(o["min_plate_px"])
    vmax = float(o["max_speed"])
    keep = [False] * n

    def ok(t, prev):
        if H[t] is None:
            return False
        q = quad_of(H[t], quad)
        w = width_of(q)
        if w < minw or q[:, 0].min() < 1 or q[:, 1].min() < 1 or q[:, 0].max() > fw - 2 or q[:, 1].max() > fh - 2:
            return False
        if prev is not None:
            if np.linalg.norm(q.mean(0) - quad_of(H[prev], quad).mean(0)) > vmax * w:
                return False
        return True
    keep[anchor] = ok(anchor, None)
    if not keep[anchor]:
        return [None] * n, "the plate is too small or not fully in the picture on the anchor frame"
    for step in (-1, 1):
        t = anchor + step
        while 0 <= t < n and ok(t, t - step):
            keep[t] = True
            t += step
    return [H[t] if keep[t] else None for t in range(n)], None


def repair_path(H, quad, o):
    """Frames whose corners leave the local quadratic path by more than a car bounces are rebuilt from good
    neighbours (k x local scatter, at least rel x width / min_px). Returns (H, rebuilt [(t, dev)])."""
    win, k, rel, min_px = int(o["repair_win"]), float(o["repair_k"]), float(o["repair_rel"]), float(o["repair_min_px"])
    H = list(H)
    n = len(H)
    idx = [t for t in range(n) if H[t] is not None]
    if len(idx) < 6:
        return H, []
    P = np.full((n, 8), np.nan)
    for t in idx:
        P[t] = quad_of(H[t], quad).reshape(-1)
    width = float(np.nanmedian(np.linalg.norm(P[:, 2:4] - P[:, 0:2], axis=1)))
    bad = np.zeros(n, bool)
    for _ in range(3):
        new_bad = bad.copy()
        for t in idx:
            nb = [s for s in range(max(0, t - win), min(n, t + win + 1)) if s != t and not bad[s] and np.isfinite(P[s, 0])]
            if len(nb) < 4:
                continue
            x = np.array(nb, np.float64) - t
            A = np.stack([np.ones_like(x), x, x * x], 1) if len(nb) >= 6 else np.stack([np.ones_like(x), x], 1)
            coef, *_ = np.linalg.lstsq(A, P[nb], rcond=None)
            scat = 1.4826 * np.median(np.abs(A @ coef - P[nb]), axis=0)
            thr = np.maximum(max(min_px, rel * width), k * scat)
            new_bad[t] = bool(np.any(np.abs(P[t] - coef[0]) > thr))
        if np.array_equal(new_bad, bad):
            break
        bad = new_bad
    rebuilt = []
    for t in np.where(bad)[0]:
        nb = [s for s in range(max(0, t - 2 * win), min(n, t + 2 * win + 1)) if not bad[s] and np.isfinite(P[s, 0])]
        if len(nb) < 3:
            H[t] = None
            continue
        x = np.array(nb, np.float64) - t
        deg = 2 if len(nb) >= 6 else 1
        A = np.stack([x ** d for d in range(deg + 1)], 1)
        coef, *_ = np.linalg.lstsq(A, P[nb], rcond=None)
        H[t] = core._norm(cv2.getPerspectiveTransform(np.asarray(quad, np.float32),
                                                      coef[0].reshape(4, 2).astype(np.float32)).astype(np.float64))
        rebuilt.append((int(t), round(float(np.abs(P[t] - coef[0]).max()), 1)))
    return H, rebuilt


def finish_rebuilt(frames, H, quad, rebuilt, o):
    """Rebuilt frames at the run's ends are dropped (extrapolated); inside, ECC-refined (affine) against the
    nearest good neighbour and kept as interpolated if that does not match clearly."""
    H = list(H)
    rb = {t for t, _ in rebuilt}
    good = [t for t in range(len(H)) if H[t] is not None and t not in rb]
    out = {"dropped": [], "refined": [], "interpolated": []}
    if not good:
        return H, out
    for t in sorted(rb):
        if H[t] is None:
            continue
        if t < good[0] or t > good[-1]:
            H[t] = None
            out["dropped"].append(t)
            continue
        s = min(good, key=lambda g: abs(g - t))
        Hn, cc = window_ecc(frames[s], frames[t], H[s], H[t], quad, 0.3, o["lock_inner"], cv2.MOTION_AFFINE,
                            o["refine_min_cc"])
        if Hn is not None and np.abs(quad_of(Hn, quad) - quad_of(H[t], quad)).max() <= float(o["refine_max_move"]):
            H[t] = Hn
            out["refined"].append(t)
        else:
            out["interpolated"].append(t)
    return H, out


def contiguous(H, anchor):
    n = len(H)
    if H[anchor] is None:
        return [None] * n
    s = e = anchor
    while s - 1 >= 0 and H[s - 1] is not None:
        s -= 1
    while e + 1 < n and H[e + 1] is not None:
        e += 1
    return [H[t] if s <= t <= e else None for t in range(n)]


# --- alignment: the plate's own edges vs the anchor, in the plate's straightened frame
ALIGN_W = 200
ALIGN_MARGIN = 0.25


def _edge_offsets(frame, H, art_shape):
    """Signed position of the plate's own border on each side (left, right, top, bottom) relative to the art's
    edge, in straightened px, plus each side's edge strength. The search reaches 8% outside and 3% inside the edge,
    so letters (which start >= 5% inside on every plate seen) are not taken for the border."""
    ah, aw = art_shape
    s = ALIGN_W / aw
    Wc, Hc = ALIGN_W, max(8, round(ah * s))
    mx, my = round(ALIGN_MARGIN * Wc), round(ALIGN_MARGIN * Hc)
    T = np.array([[s, 0, mx], [0, s, my], [0, 0, 1.0]])
    g = cv2.warpPerspective(gray(frame).astype(np.float32), T @ np.linalg.inv(H), (Wc + 2 * mx, Hc + 2 * my),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    rows = slice(my + int(0.2 * Hc), my + int(0.8 * Hc))
    cols = slice(mx + int(0.2 * Wc), mx + int(0.8 * Wc))
    px = np.abs(gx[rows]).mean(axis=0)
    py = np.abs(gy[:, cols]).mean(axis=1)
    out = []
    for prof, edge, size, inward in ((px, mx, Wc, 1), (px, mx + Wc, Wc, -1), (py, my, Hc, 1), (py, my + Hc, Hc, -1)):
        if inward > 0:                         # inside lies at larger coordinates (left, top)
            lo, hi = edge - int(0.08 * size), edge + int(0.03 * size)
        else:                                  # inside lies at smaller coordinates (right, bottom)
            lo, hi = edge - int(0.03 * size), edge + int(0.08 * size)
        lo, hi = max(0, lo), min(len(prof) - 1, hi)
        seg = prof[lo:hi + 1]
        if len(seg) < 3:
            out.append((0.0, 0.0))
            continue
        i = int(np.argmax(seg))
        # sub-pixel peak
        if 0 < i < len(seg) - 1:
            a, b, c = seg[i - 1], seg[i], seg[i + 1]
            d = (a - c) / (2 * (a - 2 * b + c)) if (a - 2 * b + c) != 0 else 0.0
        else:
            d = 0.0
        strength = float(seg[i] / (np.median(prof) + 1e-3))
        out.append((float(lo + i + d - edge), strength))
    return out


def snap_to_edges(frame, H, art_shape, min_strength=2.0, max_shift=0.08):
    """Move each side of the artwork onto the plate's own edge (keeping the perspective): the artwork's border IS
    the plate's border, while a pose fitted on letters can be a few % off in size when the clip draws its letters
    smaller or wider (synthetic test: 114 px placed on a 120 px plate -> doubled letters). Sides with no clear edge
    stay. Returns (H, shifts in straightened px or None per side)."""
    ah, aw = art_shape
    s = ALIGN_W / aw
    Wc, Hc = ALIGN_W, max(8, round(ah * s))
    offs = _edge_offsets(frame, H, art_shape)
    lim = (max_shift * Wc, max_shift * Wc, max_shift * Hc, max_shift * Hc)
    d = [o if st >= min_strength and abs(o) <= lm else None for (o, st), lm in zip(offs, lim)]
    if all(v is None for v in d):
        return H, d
    l, r, t, b = [(v or 0.0) / s for v in d]               # in artwork px
    src = np.float32([[0, 0], [aw, 0], [aw, ah], [0, ah]])
    new = np.float32([[l, t], [aw + r, t], [aw + r, ah + b], [l, ah + b]])
    dst = core._project(H, new).astype(np.float32)
    return core._norm(cv2.getPerspectiveTransform(src, dst).astype(np.float64)), d


def alignment(frames, H, anchor, art_shape, quad, o):
    """Cut the run at the first frame (outward from the anchor) whose plate edges moved, against the pose, more than
    align_px from where they sat on the anchor frame. A print offset from the real plate is exactly this."""
    ref = _edge_offsets(frames[anchor], H[anchor], art_shape)
    sides = [i for i, (_, st) in enumerate(ref) if st >= 2.0]
    info = {"measurable_sides": [("left", "right", "top", "bottom")[i] for i in sides], "max_px": 0.0}
    H = list(H)
    n = len(H)
    if not sides:
        # Nothing to check the placement against: keep only the parked frames (pose = the anchor's within 1 px),
        # where a misplacement cannot creep in.
        qa = quad_of(H[anchor], quad)
        info["skipped"] = "the plate's own edges are too faint to measure: parked frames only"
        for step in (-1, 1):
            t, cut = anchor + step, False
            while 0 <= t < n:
                if cut or H[t] is None or np.abs(quad_of(H[t], quad) - qa).max() > 1.0:
                    cut = True
                    H[t] = None
                t += step
        return H, info
    for step in (-1, 1):
        t = anchor + step
        over = []
        while 0 <= t < n and H[t] is not None:
            cur = _edge_offsets(frames[t], H[t], art_shape)
            w = width_of(quad_of(H[t], quad))
            frame_per_straight = w / ALIGN_W
            dev = max(abs(cur[i][0] - ref[i][0]) for i in sides) * frame_per_straight
            info["max_px"] = max(info["max_px"], round(dev, 2))
            limit = max(float(o["align_px"]), float(o["align_rel"]) * w)
            # A side whose edge has faded to a fraction of its anchor strength is not where the pose puts it: on a
            # plain car body the search then lands near the expected spot by chance (PC synthetic run: a pose
            # stretched 39 px on the left read 0.3-10 px off, at strength 0.2-1.2 against the anchor's 7.9).
            faded = [("left", "right", "top", "bottom")[i] for i in sides
                     if cur[i][1] < float(o["align_min_strength"]) * ref[i][1]]
            if faded:
                info.setdefault("faded", []).append({"frame": t, "sides": faded})
                dev = max(dev, limit * 1.01)
            if dev > limit:
                over.append(t)
                if dev > 2 * limit or len(over) >= 2:
                    first = over[0]
                    info.setdefault("cut_at", []).append({"frame": first, "px": round(dev, 2), "limit": round(limit, 2)})
                    u = first
                    while 0 <= u < n:
                        H[u] = None
                        u += step
                    break
            else:
                over = []
            t += step
    return H, info


def bold_art(art, plate_w, o):
    """Thicken the art's light strokes so ~1 px lines survive the shrink (Kah Motor: r=4 at 1200 px for a ~80 px
    plate read right; r=8 choked 'e:' and '2.0'; r=14 broke the print into blobs). Scales with 1/plate width."""
    r = float(o["bold_at_80px"]) * (art.shape[1] / ART_W) * (80.0 / max(plate_w, 1.0))
    r = int(round(min(r, 6.0 * art.shape[1] / ART_W)))
    if r < 1:
        return art, 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    if float(np.median(art)) > 0.5:          # dark letters on a light plate: grow the dark strokes
        return cv2.erode(art, k), -r
    return cv2.dilate(art, k), r


def render_run(frames, out, art, mask, H, quad, o, logf, rart=None, r=0):
    """ptr_core.render on a crop around the plate's path, over the run only; writes into `out`."""
    n = len(frames)
    run = [t for t in range(n) if H[t] is not None]
    s, e = run[0], run[-1]
    Q = [quad_of(H[t], quad) for t in run]
    wmax = max(width_of(q) for q in Q)
    pad = int(max(24, 0.8 * wmax))
    fh, fw = frames.shape[1:3]
    x0 = int(max(0, min(q[:, 0].min() for q in Q) - pad))
    y0 = int(max(0, min(q[:, 1].min() for q in Q) - pad))
    x1 = int(min(fw, max(q[:, 0].max() for q in Q) + pad))
    y1 = int(min(fh, max(q[:, 1].max() for q in Q) + pad))
    Tc = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    crop = np.ascontiguousarray(out[s:e + 1, y0:y1, x0:x1])
    before = crop.copy()
    m = e - s + 1
    trk = {"H": [Tc @ H[t] for t in range(s, e + 1)], "conf": [0.95] * m, "quad": quad, "min_confidence": 0.35,
           "shots": [(0, m)], "track_mask": mask, "track_mask_auto": False, "dup_of": list(range(m)),
           "frame_shape": (y1 - y0, x1 - x0), "ref_shape": art.shape[:2]}
    ah, aw = art.shape[:2]
    inset = int(round(float(o["inset"]) * min(ah, aw)))
    rmask = np.zeros((ah, aw), np.float32)
    rmask[inset:ah - inset, inset:aw - inset] = 1.0
    rmask *= mask
    plate_w = float(np.median([width_of(q) for q in Q]))
    if rart is None:
        rart, r = bold_art(art, plate_w, o)
    notes = []
    res, _, _ = core.render(crop, rart, trk, restore_mask=rmask, margin=float(o["margin"]), soften=float(o["soften"]),
                            area=o["area"], keep_alphas=False, log=notes.append, progress=lambda *_: None)
    soft = next((x.split("around the print ")[1] for x in notes if "softness of the clip" in x), None)
    if res.dtype != np.uint8:
        res = np.clip(np.round(res * 255.0), 0, 255).astype(np.uint8)
    faded = fade(before, res, s, e, int(o["fade"]), n)    # from the crop as it was before THIS element
    out[s:e + 1, y0:y1, x0:x1] = res
    logf(f"  rendered frames {s}-{e} on a {x1 - x0}x{y1 - y0} crop, strokes {r:+d}px, plate ~{plate_w:.0f}px, "
         f"softness {soft}")
    return (s, e), (x0, y0, x1, y1), r, faded, before, soft


def fade(before, after, s, e, nf, n):
    """Cross-fade before -> after over nf frames where the run starts / ends inside the clip (no snap).
    before/after: the crop over frames s..e, index 0 = frame s; `after` is changed in place."""
    done = set()
    for k in range(nf):
        wgt = (k + 1) / (nf + 1)
        for t in ([s + k] if s > 0 else []) + ([e - k] if e < n - 1 else []):
            if s <= t <= e:
                i = t - s
                b = before[i].astype(np.float32)
                after[i] = np.clip(np.round(b + wgt * (after[i].astype(np.float32) - b)), 0, 255).astype(np.uint8)
                done.add(t)
    return sorted(done)


def art_match(frame, H, art):
    """How much the plate in `frame` reads like the artwork: gradient correlation of the plate straightened to
    240 px wide against the artwork at that size (both lightly blurred). 1 = identical structure."""
    ah, aw = art.shape[:2]
    w, h = 240, max(8, round(240 * ah / aw))
    S = np.diag([w / aw, h / ah, 1.0])
    g = cv2.warpPerspective(gray(frame).astype(np.float32) / 255.0, S @ np.linalg.inv(H), (w, h),
                            flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.resize(cv2.cvtColor((art * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (w, h),
                   interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    def grad(x):
        x = cv2.GaussianBlur(x, (0, 0), 1.0)
        return np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))
    p, q = grad(g), grad(a)
    p, q = p - p.mean(), q - q.mean()
    d = float(np.sqrt((p * p).sum() * (q * q).sum()))
    return float((p * q).sum() / d) if d > 1e-9 else 0.0


def stillness(orig, out, H, quad, skip=()):
    """On frames where the clip's own plate does not change, the fixed plate must not change either (cross-fade
    frames, which change on purpose, are skipped)."""
    skip = set(skip) | {t + 1 for t in skip}
    run = [t for t in range(len(H)) if H[t] is not None and t not in skip]
    bad, checked = [], 0
    for t in run[1:]:
        if H[t - 1] is None:
            continue
        q = quad_of(H[t], quad)
        x0, y0 = np.floor(q.min(0)).astype(int)
        x1, y1 = np.ceil(q.max(0)).astype(int)
        x0, y0 = max(0, x0), max(0, y0)
        a = np.abs(gray(orig[t])[y0:y1, x0:x1].astype(np.float32) - gray(orig[t - 1])[y0:y1, x0:x1]).mean()
        if a >= 0.6:
            continue
        checked += 1
        b = np.abs(gray(out[t])[y0:y1, x0:x1].astype(np.float32) - gray(out[t - 1])[y0:y1, x0:x1]).mean()
        if b > a + 0.6:
            bad.append({"frame": t, "fixed": round(float(b), 2), "clip": round(float(a), 2)})
    return {"still_frames_checked": checked, "changed_while_still": bad}


# ------------------------------------------------------------------------------------------------ proof sheet
def proof_sheet(orig, out, results, path):
    tiles_rows = []
    TW = 240
    for r in results:
        if not r.get("run"):
            continue
        s, e = r["run"]
        Hs = r["_H"]
        quad = r["_quad"]
        picks = [t for t in range(max(s - 2, 0), min(s + 6, e + 1))] if s > 0 else []
        picks += [int(x) for x in np.linspace(s, e, 6)]
        seen, row_imgs = set(), []
        for t in picks:
            if t in seen:
                continue
            seen.add(t)
            tt = min(max(t, s), e)
            q = quad_of(Hs[tt], quad)
            c = q.mean(0)
            hw = max(40.0, 1.2 * width_of(q))
            hh = hw * 0.5
            M = np.float32([[TW / (2 * hw), 0, -(c[0] - hw) * TW / (2 * hw)], [0, (TW // 2) / (2 * hh), -(c[1] - hh) * (TW // 2) / (2 * hh)]])
            pair = []
            for src, lab in ((orig, "clip"), (out, "fixed")):
                z = cv2.warpAffine(src[t], M, (TW, TW // 2), flags=cv2.INTER_CUBIC)
                z = cv2.cvtColor(z, cv2.COLOR_RGB2BGR)
                cv2.rectangle(z, (0, 0), (TW, 16), (0, 0, 0), -1)
                cv2.putText(z, f"{r['name']} f{t} {lab}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
                pair.append(z)
            row_imgs.append(np.concatenate(pair, axis=0))
        if row_imgs:
            tiles_rows.append(np.concatenate(row_imgs, axis=1))
    if not tiles_rows:
        return False
    wmax = max(r.shape[1] for r in tiles_rows)
    sheet = np.concatenate([np.pad(r, ((0, 6), (0, wmax - r.shape[1]), (0, 0))) for r in tiles_rows], axis=0)
    cv2.imwrite(path, sheet)
    return True


# ------------------------------------------------------------------------------------------------ main
def restore(spec):
    o = dict(DEFAULTS)
    o.update(spec.get("options") or {})
    emit("PHASE", "reading clip")
    orig = read_clip(spec["clip"])
    n, fh, fw = orig.shape[:3]
    anchor = int(spec.get("anchor_frame", -1))
    anchor = n + anchor if anchor < 0 else anchor
    if not 0 <= anchor < n:
        raise RuntimeError(f"anchor_frame {spec.get('anchor_frame')} is outside the clip's {n} frames")
    out = orig.copy()
    results, warnings = [], []
    els = spec["elements"]
    for i, el in enumerate(els):
        name = el["name"]
        r = {"name": name, "reads": el.get("reads"), "run": None}
        results.append(r)
        emit("PHASE", f"{name}: finding the plate")
        box = [float(v) for v in el["box"]]
        if not (0 <= box[0] < box[2] <= fw + 1 and 0 <= box[1] < box[3] <= fh + 1):
            r["error"] = (f"box {box} is outside the clip ({fw}x{fh}); boxes are in CLIP pixels on the anchor frame "
                          f"{anchor}, not in the artwork's or a reference photo's pixels")
            continue
        if box[2] - box[0] < float(o["min_plate_px"]):
            r["error"] = (f"too small: the box is {box[2] - box[0]:.0f} px wide, under {o['min_plate_px']:.0f} px; "
                          "lettering this small cannot hold detail. Fix the still and generate the shot again.")
            continue
        art_info = {}
        art, mask, src_w = load_art(el["art"], art_info)
        if art_info:
            r.setdefault("artwork", {})["cropped_from_photo"] = art_info["cropped_from_photo"]
            log(f"  {name}: the artwork is a photo of the plate on a car; cropped to the plate face")
        try:
            Ha, quad, conf, pose_from = anchor_pose(orig, art, mask, anchor, box, o)
            err = None
        except LookupError as e:
            Ha, pose_from, err = None, None, e
        if pose_from != "artwork match":
            # The whole artwork did not line up with the clip's letters: try its lettering alone.
            t = trim_to_lettering(art, mask)
            if t is not None:
                try:
                    Ha, quad, conf, pose_from = anchor_pose(orig, t[0], t[1], anchor, box, o, lettering=True)
                    art, mask = t[0], t[1]
                    r.setdefault("artwork", {})["trimmed_to_lettering"] = t[2]
                    log(f"  {name}: the whole artwork did not line up; using its lettering alone")
                except LookupError:
                    pass
        if Ha is None:
            r["error"] = str(err)
            continue
        # Measured, not applied: Seedance can draw the plate's rectangle a few px wider than the artwork while its
        # letters sit right (Kah Motor HR-V: -4/+3 px). Stretching the artwork to the rectangle moved the new letters
        # off the old ones and left their stems showing ("IHR-V"); the artwork match lines up the letters themselves.
        _, snapped = snap_to_edges(orig[anchor], Ha, art.shape[:2])
        quad = np.float32([[0, 0], [art.shape[1], 0], [art.shape[1], art.shape[0]], [0, art.shape[0]]])
        qa = quad_of(Ha, quad)
        wa = width_of(qa)
        r["anchor"] = {"frame": anchor, "plate_px": round(wa, 1), "fit": round(conf, 3), "pose_from": pose_from,
                       "plate_edges_vs_art": [None if v is None else round(v, 2) for v in snapped]}
        if src_w < 3 * wa:
            warnings.append(f"{name}: the artwork is only {src_w} px wide for a {wa:.0f} px plate; if its letters look "
                            "soft in the proof sheet, a sharper artwork is needed")
        emit("PHASE", f"{name}: following the plate")
        H = outline_lock(orig, Ha, quad, anchor, o)
        H, why = cut_run(H, quad, anchor, (fh, fw), o)
        if why:
            r["error"] = why
            continue
        H, rebuilt = repair_path(H, quad, o)
        H, fin = finish_rebuilt(orig, H, quad, rebuilt, o)
        H = contiguous(H, anchor)
        H, align = alignment(orig, H, anchor, art.shape[:2], quad, o)
        H = contiguous(H, anchor)
        run = [t for t in range(n) if H[t] is not None]
        r.update({"repaired": [t for t, _ in rebuilt], "repair": fin, "alignment": align})
        if not run:
            r["error"] = "no frame could be followed around the anchor"
            continue
        emit("PHASE", f"{name}: putting the artwork on")
        rart, bold = bold_art(art, float(np.median([width_of(quad_of(H[t], quad)) for t in run])), o)
        span, box_c, bold, faded, before, soft = render_run(orig, out, art, mask, H, quad, o, log, rart, bold)
        r["softness"] = soft
        # scored against the artwork as it was put on (thickened strokes), so the thickening is not counted against it
        m0, m1 = art_match(orig[anchor], H[anchor], rart), art_match(out[anchor], H[anchor], rart)
        r["art_match"] = {"clip": round(m0, 3), "fixed": round(m1, 3)}
        if m1 < max(float(o["min_art_match"]), m0 + float(o["min_art_gain"])):
            bx0, by0, bx1, by1 = box_c
            out[span[0]:span[1] + 1, by0:by1, bx0:bx1] = before
            if m0 < float(o["no_lettering_match"]):
                r["error"] = (f"no lettering like the artwork in the box (the clip reads {m0:.2f} like it): the clip "
                              "shows no plate, a blank plate or an empty bracket there, or the box or artwork is off. "
                              "restore_lettering only repairs lettering already on a plate; to put a plate where "
                              "there is none, use patch_clip. Left as it was")
            else:
                r["error"] = (f"the artwork did not go on cleanly (reads {m1:.2f} like the artwork against the clip's "
                              f"own {m0:.2f}); the clip's lettering may be too different from the artwork. Left as it "
                              "was: use fix_lettering")
            continue
        r.update({"run": list(span), "frames_fixed": len(run), "faded": faded, "bold_px": bold,
                  "corners": {t: np.round(quad_of(H[t], quad), 2).tolist() for t in run},
                  "_H": H, "_quad": quad})
        if len(run) < int(o["min_run_warn"]):
            warnings.append(f"{name}: only {len(run)} frames fixed ({span[0]}-{span[1]}); the rest of the clip keeps "
                            "its own lettering")
        if align.get("cut_at"):
            warnings.append(f"{name}: stopped at frame {align['cut_at'][0]['frame']} where the plate moved against the "
                            "artwork; frames beyond keep the clip's own lettering")
        emit("PROGRESS", str(int(10 + 75 * (i + 1) / len(els))))
    fixed = [r for r in results if r.get("run")]
    for r in fixed:
        r["checks"] = stillness(orig, out, r["_H"], r["_quad"], r.get("faded", ()))
        if r["checks"]["changed_while_still"]:
            warnings.append(f"{r['name']}: the fixed plate changes on {len(r['checks']['changed_while_still'])} frames "
                            "where the clip's own plate is still")
    report = {"frames": n, "size": [fw, fh], "anchor_frame": anchor, "elements": [], "warnings": warnings}
    for r in results:
        report["elements"].append({k: v for k, v in r.items() if not k.startswith("_")})
    if not fixed:
        with open(spec["report"], "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        reasons = "; ".join(f"{r['name']}: {r.get('error')}" for r in results)
        raise RuntimeError(f"nothing fixed. {reasons}")
    emit("PHASE", "encoding")
    write_clip(out, probe_rate(spec["clip"]), spec["clip"], spec["out"], int(o["crf"]))
    if spec.get("proof"):
        report["proof"] = proof_sheet(orig, out, fixed, spec["proof"])
    with open(spec["report"], "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    emit("PROGRESS", "100")
    for r in report["elements"]:
        log(f"{r['name']}: " + (f"fixed frames {r['run'][0]}-{r['run'][1]}" if r.get("run") else f"NOT fixed: {r.get('error')}"))
    return report


def main(path):
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    restore(spec)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
