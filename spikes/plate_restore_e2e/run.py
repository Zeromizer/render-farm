"""Regression for the plate_restore engine on real clips, through the farm's python engine (before the engine is
deployed): runs worker/plate_restore/restore.py per case and builds plate-zoom compares against earlier fixes.

params.args = [<job json>, <out dir>]. Job: {"cases": [{"name", "clip", "anchor_frame", "elements": [{name, art, box,
reads}], "compare": [{"label", "path"}], "expect": "fixed" | "refused", "expect_error": text every refusal must contain}]}
"""
import json
import os
import sys
import threading
import time
import traceback

import cv2
import numpy as np

ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, "worker", "plate_restore"))
sys.path.insert(0, os.path.join(ROOT, "worker", "extract"))
import restore  # noqa: E402


def log(*a):
    print(*a, flush=True)


def heartbeat(stop):
    t0 = time.time()
    while not stop.wait(10):
        log(f"... still working ({time.time() - t0:.0f} s)")


def zoom(clips, corners, n, rate, path, panel=360):
    """Side-by-side plate zoom following the engine's corners (held at the nearest fixed frame outside the run)."""
    ts = sorted(int(t) for t in corners)
    cs = {int(t): np.array(q).mean(0) for t, q in corners.items()}
    ws = {int(t): float(np.linalg.norm(np.array(q)[1] - np.array(q)[0])) for t, q in corners.items()}
    frames = []
    for t in range(n):
        k = min(ts, key=lambda u: abs(u - t))
        c, w = cs[k], ws[k]
        hw = max(50.0, 1.3 * w)
        hh = hw * 0.5
        M = np.float32([[panel / (2 * hw), 0, -(c[0] - hw) * panel / (2 * hw)],
                        [0, (panel // 2) / (2 * hh), -(c[1] - hh) * (panel // 2) / (2 * hh)]])
        row = []
        for lab, fr in clips:
            z = cv2.warpAffine(fr[min(t, len(fr) - 1)], M, (panel, panel // 2), flags=cv2.INTER_CUBIC)
            cv2.rectangle(z, (0, 0), (panel, 18), (0, 0, 0), -1)
            tag = "" if ts[0] <= t <= ts[-1] else "  (as drawn)"
            cv2.putText(z, f"{lab} f{t}{tag if lab == 'engine' else ''}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 255), 1, cv2.LINE_AA)
            row.append(z)
        frames.append(np.concatenate(row, axis=1))
    _write(frames, rate, path)


def _write(frames, rate, path):
    import subprocess
    h, w = frames[0].shape[:2]
    p = subprocess.Popen([restore.ffmpeg_tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w}x{h}", "-framerate", rate, "-i", "-", "-c:v", "libx264", "-crf", "16",
                          "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def run_case(c, out_dir):
    od = os.path.join(out_dir, c["name"])
    os.makedirs(od, exist_ok=True)
    spec = {"clip": os.path.join(ROOT, c["clip"]), "out": os.path.join(od, "restored.mp4"),
            "proof": os.path.join(od, "proof.png"), "report": os.path.join(od, "report.json"),
            "anchor_frame": c.get("anchor_frame", -1), "options": c.get("options", {}),
            "elements": [dict(e, art=os.path.join(ROOT, e["art"])) for e in c["elements"]]}
    t0 = time.time()
    try:
        rep = restore.restore(spec)
        outcome = "fixed"
    except RuntimeError as e:
        log(f"   refused: {e}")
        rep = json.load(open(spec["report"])) if os.path.exists(spec["report"]) else {"error": str(e)}
        outcome = "refused"
    secs = round(time.time() - t0, 1)
    summary = {"case": c["name"], "outcome": outcome, "expected": c.get("expect"), "seconds": secs,
               "pass": outcome == c.get("expect", outcome)}
    if c.get("expect_error"):                         # every element's refusal must say this
        errs = [e.get("error") or "" for e in rep.get("elements", [])] or [rep.get("error") or ""]
        summary["pass"] = summary["pass"] and all(c["expect_error"] in m for m in errs)
    for e in rep.get("elements", []):
        summary[e["name"]] = {k: e.get(k) for k in ("run", "frames_fixed", "error", "art_match", "softness", "artwork",
                                                    "anchor", "repaired", "repair", "alignment", "checks", "bold_px")}
    summary["warnings"] = rep.get("warnings")
    log(json.dumps(summary, indent=1))
    with open(os.path.join(od, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    if outcome == "fixed":
        orig = restore.read_clip(spec["clip"])
        out = restore.read_clip(spec["out"])
        rate = restore.probe_rate(spec["clip"])
        clips = [("clip", orig), ("engine", out)]
        for cmp in c.get("compare", []):
            clips.append((cmp["label"], restore.read_clip(os.path.join(ROOT, cmp["path"]))))
        for e in rep["elements"]:
            if e.get("corners"):
                zoom(clips, e["corners"], len(orig), rate, os.path.join(od, f"compare_{e['name']}.mp4"))
    return summary


def main():
    job = json.load(open(os.path.join(ROOT, sys.argv[1])))
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    log(f"opencv {cv2.__version__}")
    results = []
    try:
        for i, c in enumerate(job["cases"]):
            log(f"== {c['name']}")
            try:
                results.append(run_case(c, out_dir))
            except Exception:  # noqa: BLE001
                log(traceback.format_exc())
                results.append({"case": c["name"], "outcome": "crashed", "pass": False})
            print(f"PROGRESS {int(100 * (i + 1) / len(job['cases']))}", flush=True)
    finally:
        stop.set()
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    log("RESULTS " + json.dumps([{k: r.get(k) for k in ("case", "outcome", "expected", "pass")} for r in results]))


if __name__ == "__main__":
    main()
