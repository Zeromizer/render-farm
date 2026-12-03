"""Test harness for Product Text Restore (ptr_core.py, MIT, github.com/Mantux775/ComfyUI-and-side-Projects)
on number-plate clips. Runs the tool's own track -> render per plate (the same calls its two ComfyUI nodes make),
then builds review material against earlier fixes of the same clip.

params.args = [<job json>, <out dir>]. Job JSON:
  {"cases": [{"name": "ole",
              "src": "spikes/ptr_test/in/ole_src.mp4",
              "plates": [{"name": "ole", "ref": "spikes/ptr_test/in/ole_plate_art.png",
                          "box_frame": 90, "box": [455, 625, 630, 700]}],
              "compare": [{"label": "shipped", "path": "spikes/ptr_test/in/ole_prev_repair2.mp4"}],
              "render": {"soften": 1.0}}]}
Outputs per case in <out>/<case>/: ptr.mp4, track_preview.mp4, compare_<plate>.mp4, sheet_<plate>.png,
compare_full.mp4, metrics.json.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ptr_core as core  # noqa: E402


def log(*a):
    print(*a, flush=True)


def heartbeat(stop):
    t0 = time.time()
    while not stop.wait(10):
        log(f"... still working ({time.time() - t0:.0f} s)")


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def read_rgb(path, n=None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if n is not None:
        while len(out) < n:
            out.append(out[-1])
        out = out[:n]
    return np.stack(out), fps


def write_mp4(frames_rgb_u8, fps, path, crf=12):
    h, w = frames_rgb_u8[0].shape[:2]
    cmd = [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames_rgb_u8:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def load_ref(path, max_w=1200):
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, round(h * max_w / w)), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def u8(x):
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8) if x.dtype != np.uint8 else x


# ------------------------------------------------------------------------------------------------------ metrics
RECT_W = 240


def rectify(frame_u8, H, ref_shape):
    rh, rw = ref_shape
    rh_s = max(8, round(rh * RECT_W / rw))
    S = np.diag([RECT_W / rw, rh_s / rh, 1.0])
    M = S @ np.linalg.inv(H)
    g = cv2.cvtColor(frame_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return cv2.warpPerspective(g, M, (RECT_W, rh_s), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def grad(g):
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def plate_metrics(clips, trk, ref):
    """Per clip: legibility = gradient NCC of the rectified plate vs the reference (higher = reads like the art);
    shimmer = mean |frame-to-frame change| of the rectified plate (lower = steadier). Rectified with the tool's
    own track, which favours the tool a little: its print sits exactly where its track says."""
    rg = cv2.cvtColor(u8(ref), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    rh_s = max(8, round(ref.shape[0] * RECT_W / ref.shape[1]))
    rgs = cv2.resize(rg, (RECT_W, rh_s), interpolation=cv2.INTER_AREA)
    g_ref = grad(rgs)
    valid = [t for t, H in enumerate(trk["H"]) if H is not None]
    out = {"frames_tracked": len(valid), "frames_total": len(trk["H"])}
    if not valid:
        return out
    q = [core._project(trk["H"][t], trk["quad"]) for t in valid]
    widths = [float(np.linalg.norm(p[1] - p[0])) for p in q]
    out["plate_width_px"] = {"min": round(min(widths), 1), "median": round(float(np.median(widths)), 1),
                             "max": round(max(widths), 1)}
    out["tracked_range"] = [valid[0], valid[-1]]
    for label, frames in clips.items():
        leg, shim, prev = [], [], None
        per = {}
        for t in valid:
            r = rectify(frames[t], trk["H"][t], ref.shape[:2])
            leg.append(ncc(grad(r), g_ref))
            per[t] = round(leg[-1], 3)
            if prev is not None and prev[0] == t - 1:
                shim.append(float(np.abs(r - prev[1]).mean() * 255.0))
            prev = (t, r)
        out[label] = {"legibility_mean": round(float(np.mean(leg)), 3),
                      "legibility_p10": round(float(np.percentile(leg, 10)), 3),
                      "shimmer_mean": round(float(np.mean(shim)), 2) if shim else None,
                      "shimmer_p95": round(float(np.percentile(shim, 95)), 2) if shim else None,
                      "per_frame_legibility": per}
    return out


# ------------------------------------------------------------------------------------------------------ review media
def centres(trk, n):
    c = np.full((n, 2), np.nan)
    w = np.full(n, np.nan)
    for t, H in enumerate(trk["H"]):
        if H is not None:
            p = core._project(H, trk["quad"])
            c[t] = p.mean(axis=0)
            w[t] = np.linalg.norm(p[1] - p[0])
    ok = np.where(np.isfinite(c[:, 0]))[0]
    if not len(ok):
        return None, None
    for k in range(2):
        c[:, k] = np.interp(np.arange(n), ok, c[ok, k])
    w = np.interp(np.arange(n), ok, w[ok])
    ker = np.ones(9) / 9.0
    pad = lambda a: np.pad(a, 4, mode="edge")  # noqa: E731
    c = np.stack([np.convolve(pad(c[:, k]), ker, "valid") for k in range(2)], axis=1)
    w = np.convolve(pad(w), ker, "valid")
    return c, w


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def zoom_video(clips, trk, n, fps, path, sheet_path, panel=420):
    c, w = centres(trk, n)
    if c is None:
        return
    fh, fw = next(iter(clips.values())).shape[1:3]
    frames = []
    for t in range(n):
        half_w = max(60.0, 1.6 * w[t])
        half_h = half_w * 0.5
        x0, y0 = c[t][0] - half_w, c[t][1] - half_h
        M = np.float32([[panel / (2 * half_w), 0, -x0 * panel / (2 * half_w)],
                        [0, (panel // 2) / (2 * half_h), -y0 * (panel // 2) / (2 * half_h)]])
        row = []
        for lab, fr in clips.items():
            z = cv2.warpAffine(fr[t], M, (panel, panel // 2), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT)
            row.append(label(z, f"{lab}  f{t}"))
        frames.append(np.concatenate(row, axis=1))
    write_mp4(frames, fps, path, crf=14)
    valid = [t for t, H in enumerate(trk["H"]) if H is not None]
    picks = sorted(set(int(x) for x in np.linspace(valid[0], valid[-1], 6)))
    cv2.imwrite(sheet_path, cv2.cvtColor(np.concatenate([frames[t] for t in picks], axis=0), cv2.COLOR_RGB2BGR))


# ------------------------------------------------------------------------------------------------------ outline lock
def outline_lock(frames, trk, args):
    """Replace the tool's per-frame pose (fitted on the clip's own, garbled, re-drawn letters) by a pose from the
    plate's OUTLINE and the bumper around it, with the lettering masked out. Every frame is registered straight to the
    anchor frame (ECC homography, nothing chained, nothing smoothed), seeded by the previous frame's result.
    A frame whose window did not move (corner shift < snap px) takes the anchor pose exactly, so a parked car's
    plate is pixel-still like the clip. frames: float32 0..1 (window of the clip). Returns (trk, info)."""
    pad = float(args.get("pad", 0.45))          # window = plate quad grown by this share of its width
    inner = float(args.get("inner", 0.04))      # letters mask = plate quad shrunk by this share (keeps the edges)
    snap = float(args.get("snap", 0.3))
    min_cc = float(args.get("min_cc", 0.85))
    n = len(frames)
    Hs = list(trk["H"])
    conf = list(trk["conf"])
    valid = [t for t in range(n) if Hs[t] is not None]
    if not valid:
        return trk, {"error": "no pose to start from"}
    anchor = int(args["anchor"]) if "anchor" in args else max(valid, key=lambda t: conf[t])
    if anchor < 0:
        anchor = n + anchor
    if Hs[anchor] is None:
        anchor = max(valid, key=lambda t: conf[t])
    Ha = Hs[anchor]
    qa = core._project(Ha, trk["quad"]).astype(np.float32)
    w = float(np.linalg.norm(qa[1] - qa[0]))
    x0, y0 = qa[:, 0].min() - pad * w, qa[:, 1].min() - pad * w
    x1, y1 = qa[:, 0].max() + pad * w, qa[:, 1].max() + pad * w
    fh, fw = frames.shape[1:3]
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(fw, x1)), int(min(fh, y1))
    up = max(1.0, 240.0 / max(1, x1 - x0))     # work at >= 240 px wide for sub-pixel ECC
    S = np.array([[up, 0, -x0 * up], [0, up, -y0 * up], [0, 0, 1.0]])
    size = (int(round((x1 - x0) * up)), int(round((y1 - y0) * up)))

    def win(t):
        g = cv2.cvtColor(np.ascontiguousarray(frames[t]), cv2.COLOR_RGB2GRAY)
        g = cv2.warpPerspective(g, S, size, flags=cv2.INTER_CUBIC)
        return cv2.GaussianBlur(g, (0, 0), 1.0)

    c = qa.mean(axis=0)
    q_in = (c + (qa - c) * (1.0 - 2 * inner)).astype(np.float32)
    m = np.full((size[1], size[0]), 255, np.uint8)
    cv2.fillConvexPoly(m, np.round(core._project(S, q_in)).astype(np.int32), 0)   # hide the lettering
    T = win(anchor)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
    W = {anchor: np.eye(3, dtype=np.float32)}
    ccs, snapped, fallback = {}, 0, []
    for step in (1, -1):
        prev = anchor
        t = anchor + step
        while 0 <= t < n:
            init = W[prev].copy()
            try:
                cc, Wt = cv2.findTransformECC(T, win(t), init, cv2.MOTION_HOMOGRAPHY, crit, m, 5)
            except cv2.error:
                cc, Wt = 0.0, None
            if Wt is None or cc < min_cc:
                fallback.append(t)
                W[t] = None
            else:
                W[t] = Wt
                ccs[t] = round(float(cc), 4)
                prev = t
            t += step
    Sinv = np.linalg.inv(S)
    out_H = [None] * n
    for t in range(n):
        if W.get(t) is None:
            # the outline could not be followed: keep the tool's own pose, or (drop_fallback) leave the clip's plate
            out_H[t] = None if args.get("drop_fallback") else Hs[t]
            if out_H[t] is None:
                conf[t] = 0.0
            continue
        Wt = W[t].astype(np.float64)               # maps template (anchor window) coords -> frame-t window coords
        dev = np.abs(core._project(Wt, core._project(S, qa)) - core._project(S, qa)).max() / up
        if dev < snap:
            out_H[t] = Ha
            snapped += 1
        else:
            out_H[t] = core._norm(Sinv @ Wt @ S @ Ha)
        conf[t] = max(conf[t], conf[anchor] if t != anchor else conf[t])
    trk = dict(trk)
    trk["H"], trk["conf"] = out_H, conf
    info = {"anchor": anchor, "window": [x0, y0, x1, y1], "snapped": snapped, "fallback_frames": fallback,
            "cc_min": min(ccs.values()) if ccs else None}
    log(f"   outline lock: anchor {anchor}, {snapped} frames snapped still, {len(fallback)} fell back, "
        f"cc min {info['cc_min']}")
    return trk, info


# ------------------------------------------------------------------------------------------------------ path repair
def repair_path(trk, args):
    """Catch frames whose plate corners leave the car's smooth path (a failed fit: wrong size or a jump) and rebuild
    them from the good frames around them. Not a smoother: a frame stays as found unless a corner sits further from
    the robust local path than a car can bounce (max(min_px, rel x plate width, k x the local scatter))."""
    win = int(args.get("win", 7))            # frames each side for the local path
    min_px = float(args.get("min_px", 1.5))
    rel = float(args.get("rel", 0.03))
    k = float(args.get("k", 4.0))
    H = list(trk["H"])
    n = len(H)
    quad = trk["quad"]
    idx = [t for t in range(n) if H[t] is not None]
    if len(idx) < 6:
        return trk, {"repaired": []}
    P = np.full((n, 8), np.nan)
    for t in idx:
        P[t] = core._project(H[t], quad).reshape(-1)
    width = np.nanmedian(np.linalg.norm(P[:, 2:4] - P[:, 0:2], axis=1))
    bad = np.zeros(n, bool)
    for _ in range(3):                        # a run of bad frames is peeled from its edges inwards
        new_bad = bad.copy()
        for t in idx:
            nb = [s for s in range(max(0, t - win), min(n, t + win + 1))
                  if s != t and not bad[s] and np.isfinite(P[s, 0])]
            if len(nb) < 4:
                continue
            x = np.array(nb, np.float64) - t
            A = np.stack([np.ones_like(x), x, x * x], 1) if len(nb) >= 6 else np.stack([np.ones_like(x), x], 1)
            coef, *_ = np.linalg.lstsq(A, P[nb], rcond=None)
            res_nb = np.abs(A @ coef - P[nb])
            scat = 1.4826 * np.median(res_nb, axis=0)
            pred = coef[0]
            thr = np.maximum(max(min_px, rel * width), k * scat)
            new_bad[t] = bool(np.any(np.abs(P[t] - pred) > thr))
        if np.array_equal(new_bad, bad):
            break
        bad = new_bad
    repaired = []
    for t in np.where(bad)[0]:
        nb = [s for s in range(max(0, t - 2 * win), min(n, t + 2 * win + 1))
              if not bad[s] and np.isfinite(P[s, 0])]
        if len(nb) < 3:
            H[t] = None                           # no good frames near it: leave the clip's own plate here
            repaired.append((int(t), "dropped"))
            continue
        x = np.array(nb, np.float64) - t
        deg = 2 if len(nb) >= 6 else 1
        A = np.stack([x ** d for d in range(deg + 1)], 1)
        coef, *_ = np.linalg.lstsq(A, P[nb], rcond=None)
        q = coef[0].reshape(4, 2).astype(np.float32)
        H[t] = core._norm(cv2.getPerspectiveTransform(np.asarray(quad, np.float32), q).astype(np.float64))
        repaired.append((int(t), round(float(np.abs(P[t] - coef[0]).max()), 1)))
    trk = dict(trk)
    trk["H"] = H
    log(f"   path repair: {len(repaired)} frames rebuilt: {repaired}")
    return trk, {"repaired": repaired}


def finish_rebuilt(frames, trk, repaired, args):
    """After repair_path: a rebuilt frame at the start or end of the plate's run (no good frame on one side, so its
    pose was extrapolated) is dropped: the clip's own plate stays there and the print starts a frame later.
    A rebuilt frame inside the run is fine-tuned against its nearest good neighbour: ECC (affine) on the plate's
    outline and the bumper with the lettering masked, seeded by the interpolated pose; kept only if it lands close
    to that pose (max_move px) with a clear match (min_cc)."""
    pad = float(args.get("pad", 0.3))
    inner = float(args.get("inner", 0.04))
    max_move = float(args.get("max_move", 4.0))
    min_cc = float(args.get("min_cc", 0.9))
    H = list(trk["H"])
    conf = list(trk["conf"])
    quad = np.asarray(trk["quad"], np.float32)
    n = len(H)
    rebuilt = {t for t, d in repaired if d != "dropped"}
    good = [t for t in range(n) if H[t] is not None and t not in rebuilt]
    if not good:
        return trk, {}
    first, last = good[0], good[-1]
    dropped, refined, kept = [], [], []
    fh, fw = frames.shape[1:3]
    for t in sorted(rebuilt):
        if t < first or t > last:
            H[t] = None
            conf[t] = 0.0
            dropped.append(t)
            continue
        s = min(good, key=lambda g: abs(g - t))
        qs = core._project(H[s], quad).astype(np.float32)
        qt = core._project(H[t], quad).astype(np.float32)
        w = float(np.linalg.norm(qs[1] - qs[0]))
        x0 = int(max(0, min(qs[:, 0].min(), qt[:, 0].min()) - pad * w))
        y0 = int(max(0, min(qs[:, 1].min(), qt[:, 1].min()) - pad * w))
        x1 = int(min(fw, max(qs[:, 0].max(), qt[:, 0].max()) + pad * w))
        y1 = int(min(fh, max(qs[:, 1].max(), qt[:, 1].max()) + pad * w))
        up = max(1.0, 240.0 / max(1, x1 - x0))
        S = np.array([[up, 0, -x0 * up], [0, up, -y0 * up], [0, 0, 1.0]])
        size = (int(round((x1 - x0) * up)), int(round((y1 - y0) * up)))
        win = lambda f: cv2.GaussianBlur(cv2.warpPerspective(   # noqa: E731
            cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY), S, size, flags=cv2.INTER_CUBIC), (0, 0), 1.0)
        c = qs.mean(axis=0)
        m = np.full((size[1], size[0]), 255, np.uint8)
        cv2.fillConvexPoly(m, np.round(core._project(S, c + (qs - c) * (1 - 2 * inner))).astype(np.int32), 0)
        G = S @ H[t] @ np.linalg.inv(H[s]) @ np.linalg.inv(S)   # interpolated motion s -> t, window coords
        init = (G / G[2, 2])[:2].astype(np.float32)
        try:
            cc, A = cv2.findTransformECC(win(frames[s]), win(frames[t]), init, cv2.MOTION_AFFINE,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), m, 5)
        except cv2.error:
            cc, A = 0.0, None
        if A is not None and cc >= min_cc:
            Hn = core._norm(np.linalg.inv(S) @ np.vstack([A.astype(np.float64), [0, 0, 1]]) @ S @ H[s])
            move = float(np.abs(core._project(Hn, quad) - qt).max())
            if move <= max_move:
                H[t] = Hn
                refined.append((int(t), round(float(cc), 3), round(move, 1)))
                continue
        kept.append(int(t))
    trk = dict(trk)
    trk["H"], trk["conf"] = H, conf
    log(f"   rebuilt frames: dropped at run ends {dropped}, refined {refined}, kept as interpolated {kept}")
    return trk, {"dropped_ends": dropped, "refined": refined, "kept_interp": kept}


def neighbour_ecc(f_s, f_t, H_s, H_guess, quad, pad=0.3, inner=0.04):
    """Pose in frame t from the pose in neighbour frame s: affine ECC on the plate outline + bumper (lettering
    masked), window around both poses, seeded by H_guess. Returns (H_t, cc) or (None, 0)."""
    fh, fw = f_s.shape[:2]
    qs = core._project(H_s, quad).astype(np.float32)
    qg = core._project(H_guess, quad).astype(np.float32)
    w = float(np.linalg.norm(qs[1] - qs[0]))
    x0 = int(max(0, min(qs[:, 0].min(), qg[:, 0].min()) - pad * w))
    y0 = int(max(0, min(qs[:, 1].min(), qg[:, 1].min()) - pad * w))
    x1 = int(min(fw, max(qs[:, 0].max(), qg[:, 0].max()) + pad * w))
    y1 = int(min(fh, max(qs[:, 1].max(), qg[:, 1].max()) + pad * w))
    if x1 - x0 < 16 or y1 - y0 < 8:
        return None, 0.0
    up = max(1.0, 240.0 / max(1, x1 - x0))
    S = np.array([[up, 0, -x0 * up], [0, up, -y0 * up], [0, 0, 1.0]])
    size = (int(round((x1 - x0) * up)), int(round((y1 - y0) * up)))

    def win(f):
        g = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY)
        return cv2.GaussianBlur(cv2.warpPerspective(g, S, size, flags=cv2.INTER_CUBIC), (0, 0), 1.0)
    c = qs.mean(axis=0)
    m = np.full((size[1], size[0]), 255, np.uint8)
    cv2.fillConvexPoly(m, np.round(core._project(S, c + (qs - c) * (1 - 2 * inner))).astype(np.int32), 0)
    G = S @ H_guess @ np.linalg.inv(H_s) @ np.linalg.inv(S)
    init = (G / G[2, 2])[:2].astype(np.float32)
    try:
        cc, A = cv2.findTransformECC(win(f_s), win(f_t), init, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), m, 5)
    except cv2.error:
        return None, 0.0
    return core._norm(np.linalg.inv(S) @ np.vstack([A.astype(np.float64), [0, 0, 1]]) @ S @ H_s), float(cc)


def extend_chain(frames, trk, args):
    """Frames the anchor lock could not follow (fast drive-in): follow the plate frame to frame outwards from the
    nearest locked frame, seeded by the last step's motion. Stops at the first frame that does not match clearly
    (min_cc) or whose plate leaves the picture; path repair runs afterwards as the safety net."""
    min_cc = float(args.get("min_cc", 0.9))
    H = list(trk["H"])
    conf = list(trk["conf"])
    quad = np.asarray(trk["quad"], np.float32)
    n = len(H)
    fh, fw = frames.shape[1:3]
    have = [t for t in range(n) if H[t] is not None]
    if not have:
        return trk, {"extended": []}
    cmax = max(conf[t] for t in have)
    added = []
    for step in (-1, 1):
        start = have[0] if step < 0 else have[-1]
        t = start + step
        while 0 <= t < n and H[t] is None:
            s = t - step
            vel = (H[s] @ np.linalg.inv(H[s - step])) if 0 <= s - step < n and H[s - step] is not None else np.eye(3)
            Ht, cc = neighbour_ecc(frames[s], frames[t], H[s], vel @ H[s], quad)
            if Ht is None or cc < min_cc:
                break
            q = core._project(Ht, quad)
            if q[:, 0].min() < 1 or q[:, 1].min() < 1 or q[:, 0].max() > fw - 2 or q[:, 1].max() > fh - 2:
                break
            H[t] = Ht
            conf[t] = cmax
            added.append((int(t), round(cc, 3)))
            t += step
    # gaps inside the run (dropped frames between locked ones): fill from the earlier side
    for t in range(1, n - 1):
        if H[t] is None and H[t - 1] is not None and any(H[u] is not None for u in range(t + 1, n)):
            Ht, cc = neighbour_ecc(frames[t - 1], frames[t], H[t - 1], H[t - 1], quad)
            if Ht is not None and cc >= min_cc:
                H[t], conf[t] = Ht, cmax
                added.append((int(t), round(cc, 3)))
    trk = dict(trk)
    trk["H"], trk["conf"] = H, conf
    log(f"   extend: {len(added)} frames followed frame to frame: {[t for t, _ in added]}")
    return trk, {"extended": added}


# ------------------------------------------------------------------------------------------------------ main
def run_case(case, root, out_dir):
    name = case["name"]
    od = os.path.join(out_dir, name)
    os.makedirs(od, exist_ok=True)
    src_u8, fps = read_rgb(os.path.join(root, case["src"]))
    n = len(src_u8)
    log(f"== {name}: {n} frames {src_u8.shape[2]}x{src_u8.shape[1]} @ {fps}")
    frames = src_u8.astype(np.float32) / 255.0
    cur = frames.copy()
    rkw = {"soften": 1.0}
    rkw.update(case.get("render", {}))
    tracks = {}
    report = {"case": name, "render_args": rkw, "plates": {}}
    for i, p in enumerate(case["plates"]):
        ref = load_ref(os.path.join(root, p["ref"]))
        mask = np.ones(ref.shape[:2], np.float32)   # plate art: the whole image is the plate
        a, b = p.get("frames", [0, n])
        regions = {int(p["box_frame"]) - a: tuple(float(v) for v in p["box"])} if p.get("box") else None
        t0 = time.time()
        log(f"-- track {p['name']} (ref {ref.shape[1]}x{ref.shape[0]}, frames {a}-{b - 1}, box {p.get('box')}, "
            f"corners {p.get('start_corners', '')!r})")
        try:
            trk = core.track(frames[a:b], ref, track_mask=mask, regions=regions,
                             min_confidence=p.get("min_fit", 0.35), start_corners=p.get("start_corners", ""),
                             start_frame=int(p.get("start_frame", a)) - a, split_shots=p.get("split_shots", True),
                             log=log, progress=lambda d, t: None)
        except Exception as e:  # noqa: BLE001
            log(f"   TRACK FAILED: {e}")
            report["plates"][p["name"]] = {"error": f"track: {e}"}
            continue
        lock_info = None
        if p.get("lock") == "outline":
            trk, lock_info = outline_lock(frames[a:b], trk, p.get("lock_args", {}))
            if p.get("extend"):
                trk, ext = extend_chain(frames[a:b], trk, p.get("extend_args", {}))
                lock_info.update(ext)
        if p.get("repair"):
            trk, rep = repair_path(trk, p.get("repair_args", {}))
            lock_info = dict(lock_info or {}, **rep)
            trk, fin = finish_rebuilt(frames[a:b], trk, rep["repaired"], p.get("finish_args", {}))
            lock_info.update(fin)
        t1 = time.time()
        log(f"-- apply {p['name']}")
        stats = {}
        pkw = dict(rkw)
        pkw.update(p.get("render", {}))
        rref = ref
        if p.get("bold"):                          # thicken light strokes so ~1 px lines survive the shrink
            k = int(p["bold"])
            rref = cv2.dilate(ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        rmask = None
        if p.get("inset"):                         # keep the replaced area inside the plate's own edge
            ih, iw = ref.shape[:2]
            e = int(round(float(p["inset"]) * min(ih, iw)))
            rmask = np.zeros((ih, iw), np.float32)
            rmask[e:ih - e, e:iw - e] = 1.0
            pkw.setdefault("margin", 0.001)
        try:
            res, _, _ = core.render(cur[a:b], rref, trk, restore_mask=rmask, log=log,
                                    progress=lambda d, t: None, keep_alphas=False, stats=stats, **pkw)
        except Exception as e:  # noqa: BLE001
            log(f"   APPLY FAILED: {e}")
            report["plates"][p["name"]] = {"error": f"render: {e}"}
            continue
        nf = int(p.get("fade_in", 0))
        starts = [t for t in range(len(res)) if trk["H"][t] is not None and (t == 0 or trk["H"][t - 1] is None)]
        if nf > 0 and starts:                      # cross-fade original -> fixed where the fix starts (no snap)
            for f0 in starts:
                for k in range(nf):
                    t = f0 + k
                    if t >= len(res) or trk["H"][t] is None:
                        break
                    wgt = (k + 1) / (nf + 1)
                    res[t] = cur[a + t] + wgt * (res[t] - cur[a + t])
            log(f"   fade-in over {nf} frames from {[a + f for f in starts]}")
        cur[a:b] = res
        del res
        trk = dict(trk)
        trk["H"] = [None] * a + list(trk["H"]) + [None] * (n - b)
        trk["conf"] = [0.0] * a + list(trk["conf"]) + [0.0] * (n - b)
        tracks[p["name"]] = (trk, ref)
        report["plates"][p["name"]] = {"track_s": round(t1 - t0, 1), "apply_s": round(time.time() - t1, 1),
                                       "restored": stats.get("restored"), "render_args": pkw, "lock": lock_info,
                                       "corners": {t: np.round(core._project(H, trk["quad"]), 2).tolist()
                                                   for t, H in enumerate(trk["H"]) if H is not None}}
        log(f"   done in {time.time() - t0:.0f} s")
        print(f"PROGRESS {int(10 + 60 * (i + 1) / len(case['plates']))}", flush=True)
    out_u8 = u8(cur)
    del cur
    write_mp4(out_u8, fps, os.path.join(od, "ptr.mp4"))
    prev = src_u8.copy()
    for pn, (trk, ref) in tracks.items():
        prev = np.stack([u8(core.draw_track_frame(prev[t].astype(np.float32) / 255.0, trk, t)) for t in range(n)])
    write_mp4(prev, fps, os.path.join(od, "track_preview.mp4"), crf=18)
    del prev
    clips = {"original": src_u8, "ptr (new tool)": out_u8}
    for c in case.get("compare", []):
        clips[c["label"]] = read_rgb(os.path.join(root, c["path"]), n)[0]
    for pn, (trk, ref) in tracks.items():
        m = plate_metrics(clips, trk, ref)
        report["plates"][pn]["metrics"] = m
        zoom_video(clips, trk, n, fps, os.path.join(od, f"compare_{pn}.mp4"), os.path.join(od, f"sheet_{pn}.png"))
        log(f"   {pn}: " + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per_frame_legibility'}
                                       if isinstance(v, dict) and "legibility_mean" in v else v
                                       for k, v in m.items()}))
    half = [cv2.resize(np.concatenate([src_u8[t], out_u8[t]], axis=1), None, fx=0.5, fy=0.5,
                       interpolation=cv2.INTER_AREA) for t in range(n)]
    write_mp4(half, fps, os.path.join(od, "compare_full.mp4"), crf=16)
    with open(os.path.join(od, "metrics.json"), "w") as f:
        json.dump(report, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def main():
    job_path, out_dir = sys.argv[1], sys.argv[2]
    root = os.getcwd()
    with open(os.path.join(root, job_path) if not os.path.isabs(job_path) else job_path) as f:
        job = json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    log(f"opencv {cv2.__version__}, numpy {np.__version__}")
    print("PROGRESS 5", flush=True)
    try:
        for case in job["cases"]:
            run_case(case, root, out_dir)
    finally:
        stop.set()
    print("PROGRESS 100", flush=True)


if __name__ == "__main__":
    main()
