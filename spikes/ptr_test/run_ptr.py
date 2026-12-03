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
        t1 = time.time()
        log(f"-- apply {p['name']}")
        stats = {}
        try:
            res, _, _ = core.render(cur[a:b], ref, trk, log=log, progress=lambda d, t: None, keep_alphas=False,
                                    stats=stats, **rkw)
        except Exception as e:  # noqa: BLE001
            log(f"   APPLY FAILED: {e}")
            report["plates"][p["name"]] = {"error": f"render: {e}"}
            continue
        cur[a:b] = res
        del res
        trk = dict(trk)
        trk["H"] = [None] * a + list(trk["H"]) + [None] * (n - b)
        trk["conf"] = [0.0] * a + list(trk["conf"]) + [0.0] * (n - b)
        tracks[p["name"]] = (trk, ref)
        report["plates"][p["name"]] = {"track_s": round(t1 - t0, 1), "apply_s": round(time.time() - t1, 1),
                                       "restored": stats.get("restored")}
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
