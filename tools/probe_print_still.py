"""Farm proof for print-size stills (worker/runners/print_still.py).

Run as a python-engine farm job on this branch. It builds a 1402x1122
HyperFrames composition (a full-size 8858x7087 bitmap behind small live type,
the shape of the Harmony stock-list poster), then calls the REAL
hyperframes._snapshot twice: plain (the composition's own pixels) and with
print {8858, 7087, 150 dpi}. Writes out/report.json plus the print PNG and two
100 % crops of the same small type, so sharpness can be compared by eye.
"""
import json
import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "worker"))

from runners import hyperframes as hf, print_still  # noqa: E402

W, H = 1402, 1122
TARGET = {"width": 8858, "height": 7087, "dpi": 150}
VER = os.environ.get("PROBE_HF_VERSION", "0.8.155")
OUT = os.path.join(REPO, "out")
WORK = os.path.join(os.environ.get("RENDER_WORK_DIR") or os.path.join(REPO, ".probe"), "probe")


class Beat:
    progress = 0


def log(line):
    print(hf._clean(str(line)).encode("ascii", "replace").decode("ascii"), flush=True)


def ffmpeg():
    d = hf._ffmpeg_dir()
    return os.path.join(d, "ffmpeg.exe") if d and os.path.exists(os.path.join(d, "ffmpeg.exe")) else "ffmpeg"


def build_project(proj):
    os.makedirs(os.path.join(proj, "assets"), exist_ok=True)
    # A full-resolution bitmap with fine detail, like the upscaled festive background.
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={TARGET['width']}x{TARGET['height']}:rate=1",
                    "-frames:v", "1", os.path.join(proj, "assets", "bg.png")], check=True)
    rows = "".join(f"<tr><td>BYD Seal Dynamic (FL) #{i}</td><td>Aurora White</td><td>LGXCE4CB0S{i:07d}</td></tr>" for i in range(1, 24))
    html = f"""<!doctype html>
<html><head><meta charset="UTF-8" />
<meta name="viewport" content="width={W}, height={H}" />
<script src="https://cdn.jsdelivr.net/npm/gsap@3.14.2/dist/gsap.min.js"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
html, body {{ width:{W}px; height:{H}px; overflow:hidden; background:#06224f; font-family: Arial, sans-serif; }}
#root {{ position:relative; width:{W}px; height:{H}px; overflow:hidden; }}
#bg {{ position:absolute; inset:0; width:100%; height:100%; object-fit:cover; }}
#panel {{ position:absolute; left:60px; top:240px; width:640px; background:#fff; border-radius:8px; }}
#panel th {{ background:#0b3a85; color:#fff; font-size:18px; padding:8px; text-align:left; }}
#panel td {{ font-size:12px; padding:4px 8px; color:#111; border-bottom:1px solid #dde; }}
#title {{ position:absolute; left:60px; top:60px; color:#fff; font-size:64px; font-weight:700; letter-spacing:2px; }}
#hair {{ position:absolute; right:60px; top:260px; width:500px; height:500px;
         background: repeating-linear-gradient(90deg,#fff 0 1px,#000 1px 2px); }}
</style></head>
<body>
<div id="root" data-composition-id="main" data-start="0" data-duration="1" data-width="{W}" data-height="{H}">
  <img id="bg" src="assets/bg.png" />
  <div id="title">DRIVE A BETTER TOMORROW</div>
  <table id="panel"><tr><th>Model</th><th>Colour</th><th>Chassis No.</th></tr>{rows}</table>
  <div id="hair"></div>
</div>
<script>
window.__timelines = window.__timelines || {{}};
const tl = gsap.timeline({{ paused: true }});
tl.to("#title", {{ opacity: 1, duration: 1 }}, 0);
window.__timelines["main"] = tl;
</script>
</body></html>"""
    with open(os.path.join(proj, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(proj, "package.json"), "w", encoding="utf-8") as f:
        json.dump({"name": "probe", "private": True, "type": "module",
                   "scripts": {"render": f"npx --yes hyperframes@{VER} render"}}, f)


def crop(src, dst, scale_to=None, x=0.05, y=0.24, w=0.12, h=0.12):
    """The same region of the poster (fractions), at the print's pixels."""
    tw, th = TARGET["width"], TARGET["height"]
    vf = (f"scale={tw}:{th}:flags=lanczos," if scale_to else "") + f"crop={int(tw*w)}:{int(th*h)}:{int(tw*x)}:{int(th*y)}"
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", src, "-vf", vf, "-frames:v", "1", dst], check=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    proj = os.path.join(WORK, "proj")
    build_project(proj)
    print("PROGRESS 10", flush=True)
    cli = [hf._npx(), "--yes", f"hyperframes@{VER}"]
    run_kw = {"cancel_check": lambda: False, "timeout_seconds": 1200}
    hf._ensure_browser(cli, proj, log, dict(run_kw, on_line=log))
    report = {"hyperframes": VER, "composition": [W, H], "target": TARGET}

    for name, params in [("plain", {"output_kind": "still", "at": 0}),
                         ("print", {"output_kind": "still", "at": 0, "print": TARGET})]:
        wd = os.path.join(WORK, name)
        os.makedirs(wd, exist_ok=True)
        t0 = time.time()
        try:
            path, ext, ctype = hf._snapshot(cli, proj, "index.html", params, wd, wd, Beat(), log, run_kw)
            report[name] = {"ok": True, "seconds": round(time.time() - t0, 1), "size": print_still.png_size(path),
                            "dpi": print_still.read_dpi(path), "bytes": os.path.getsize(path)}
            crop(path, os.path.join(OUT, f"crop_{name}.png"), scale_to=(name == "plain"))
            if name == "print":
                os.replace(path, os.path.join(OUT, "print_8858x7087.png"))
        except Exception as e:  # noqa: BLE001 - the report is the point
            report[name] = {"ok": False, "seconds": round(time.time() - t0, 1), "error": repr(e)[:2000]}
        log(f"{name}: {json.dumps(report[name])}")
        print("PROGRESS 55" if name == "plain" else "PROGRESS 95", flush=True)

    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
