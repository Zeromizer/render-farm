"""plate_restore runner: put the dealer's real plate / badge artwork back onto a generated car clip where the car is
parked or settling slowly (worker/plate_restore/restore.py has the why and the pixel work). CPU only: light lane.

params (jsonb):
  plate_restore:
    org_id / job_id   uuids, scoping and logging only
    source            {bucket, path}  the clip to fix
    anchor_frame      a frame where the car holds still with the plate large and clear (default -1 = last frame)
    elements          1-4 of {name, art: {bucket, path}, box: [x0, y0, x1, y1], reads}
                      art   = clean artwork of the plate / badge (PNG with transparency for a cut-out badge)
                      box   = around the whole plate on the ANCHOR frame, in CLIP pixels
                      reads = what it says (for the report and proof sheet)
    options           optional overrides of restore.DEFAULTS (min_plate_px, fade, align_px, ...)

Output: the fixed clip at outputs/<job_id>.mp4 like every engine, plus outputs/<job_id>-proof.png (clip over fixed,
zoomed on each plate where the fix starts and across its run) and outputs/<job_id>-plate.json (per element: the
frames fixed, repairs, the alignment and stillness checks, warnings). Fails with every element's reason when none
could be fixed (too small, not found in the box, not followed).
"""
import json
import os

import db
import proc
from venvs import venv_python
from runners import gate_common
from videogen import media_type

_WORKER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESTORE_DIR = os.path.join(_WORKER_DIR, "plate_restore")
# Same requirements file as planar_patch / lettering_fix -> same cached venv (opencv-headless + numpy).
REQUIREMENTS = os.path.join(_WORKER_DIR, "patch", "requirements.txt")
MAX_ELEMENTS = 4


def validate(p):
    """Raise RuntimeError with an actionable message; return the normalised params."""
    src = p.get("source") or {}
    if not (p.get("org_id") and p.get("job_id") and src.get("bucket") and src.get("path")):
        raise RuntimeError("plate_restore needs params.plate_restore.{org_id, job_id, source, elements}")
    els = p.get("elements") or []
    if not 1 <= len(els) <= MAX_ELEMENTS:
        raise RuntimeError(f"plate_restore needs 1-{MAX_ELEMENTS} elements")
    names = set()
    for i, e in enumerate(els):
        name = str(e.get("name") or f"element{i}")
        if name in names:
            raise RuntimeError(f"duplicate element name {name!r}")
        names.add(name)
        e["name"] = name
        b = e.get("box")
        if not (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
                and b[2] > b[0] + 4 and b[3] > b[1] + 4):
            raise RuntimeError(f"element {name!r}: box must be [x0, y0, x1, y1] in clip pixels, x1>x0, y1>y0")
        art = e.get("art") or {}
        if not (art.get("bucket") and art.get("path")):
            raise RuntimeError(f"element {name!r}: art must be {{bucket, path}}")
    anchor = p.get("anchor_frame", -1)
    if not isinstance(anchor, int):
        raise RuntimeError("anchor_frame must be an integer (-1 = last frame)")
    return dict(p, anchor_frame=anchor, elements=els, options=dict(p.get("options") or {}))


def build_spec(p, work_dir, clip, fetch):
    """params -> restore.py spec; `fetch(obj, name)` downloads an artwork. Pure apart from that (tests)."""
    return {"clip": clip, "out": os.path.join(work_dir, "restored.mp4"),
            "proof": os.path.join(work_dir, "restored-proof.png"),
            "report": os.path.join(work_dir, "restored-report.json"),
            "anchor_frame": p["anchor_frame"], "options": p["options"],
            "elements": [{"name": e["name"], "art": fetch(e["art"], f"{e['name']}-art"),
                          "box": [float(v) for v in e["box"]], "reads": e.get("reads")} for e in p["elements"]]}


def run(job, repo, work_dir, heartbeat, log, cancel_check, timeout_seconds):
    jid = job["id"]
    p = validate(dict((job.get("params") or {}).get("plate_restore") or {}))
    run_kw = {"on_line": lambda l: log(f"  {l}"), "cancel_check": cancel_check, "timeout_seconds": timeout_seconds}

    db.set_phase(jid, "downloading", 1)
    clip = media_type.ensure_extension(gate_common.download(p["source"]["bucket"], p["source"]["path"], work_dir,
                                                            "source", log), ("video",), name="source clip", probe=True)

    def fetch(obj, name):
        return media_type.ensure_extension(gate_common.download(obj["bucket"], obj["path"], work_dir, name, log),
                                           ("image",), name=name, probe=False)

    spec = build_spec(p, work_dir, clip, fetch)
    spec_path = os.path.join(work_dir, "spec.json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=1)
    heartbeat.progress = 3

    db.set_phase(jid, "building venv", 3)
    py = venv_python(REQUIREMENTS, log, run_kw)

    def on_line(line):
        if line.startswith("PHASE "):
            db.set_phase(jid, line[6:].strip()[:60])
        elif line.startswith("PROGRESS "):
            try:
                heartbeat.progress = 5 + int(min(100, int(line.split()[1])) * 0.9)
            except ValueError:
                pass
        else:
            log(f"  {line}")

    try:
        proc.run_streaming([py, "-u", os.path.join(RESTORE_DIR, "restore.py"), spec_path], cwd=RESTORE_DIR,
                           on_line=on_line, cancel_check=cancel_check, timeout_seconds=timeout_seconds)
    finally:
        # The report says why each plate was or was not fixed, also when none was: upload it either way.
        if os.path.exists(spec["report"]):
            try:
                log(f"report -> {db.upload_file(f'outputs/{jid}-plate.json', spec['report'], 'application/json')}")
            except Exception as exc:  # noqa: BLE001
                log(f"report upload failed: {exc}")
    if not os.path.exists(spec["out"]):
        raise RuntimeError("plate_restore finished but wrote no output")
    if os.path.exists(spec["proof"]):
        try:
            log(f"proof sheet -> {db.upload_file(f'outputs/{jid}-proof.png', spec['proof'], 'image/png')}")
        except Exception as exc:  # noqa: BLE001 - the fixed clip is the deliverable
            log(f"proof sheet upload failed (clip itself is fine): {exc}")
    heartbeat.progress = 96
    return spec["out"], "mp4", "video/mp4"
