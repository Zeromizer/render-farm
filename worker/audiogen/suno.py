"""Suno v6 through APIMart (api.apimart.ai): the first choice for an audio_gen bed.

WHY: a blind test on five real "New music" jobs (2026-11-28/30, render-farm spike/music-from-ref)
had YuE2 beds rated "wrong mood" across the board; Shawn moved live music to Suno with YuE2 as
the fallback. APIMart is a reseller (Suno has no public API), billed per REQUEST: 0.5 credits
(~US$0.05) for a request that returns two tracks. So a bed is two requests -> four takes.

What a request is: custom mode, instrumental, the style text the platform wrote, a target length
(Suno treats it as a hint: takes come back a few seconds over, occasionally minutes over, so the
runner cuts every take to length exactly as it does a YuE2 take).

Nothing here touches the database or ComfyUI; the runner (runners/audio_gen.py) decides what to
do with the files. `http` is injectable so tests run without a network.

The key is APIMART_KEY in the worker's .env. No key = no Suno: the runner falls back to YuE2.
"""
import math
import os
import time

BASE = os.environ.get("APIMART_BASE", "https://api.apimart.ai").rstrip("/")
NEGATIVE = "vocals, singing, rap, spoken word, choir, lyrics"
VERSIONS = ("v6", "v6-wild")   # one request each: the pair the spike rated, for variety between takes
POLL_S = 5
_AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg")


class SunoError(RuntimeError):
    """Suno gave nothing usable; the runner falls back to YuE2."""


class SunoRefused(SunoError):
    """APIMart's content review turned the request down (seen on uploaded copyrighted audio)."""


class Canceled(Exception):
    """The job was canceled while Suno was working."""


def api_key():
    k = (os.environ.get("APIMART_KEY") or "").strip()
    return k or None


def request_body(style, title, duration_s, version):
    style = " ".join((style or "").split()).rstrip(" .,")
    return {
        "model": "suno",
        "version": version,
        "custom": True,
        "instrumental": True,
        "title": (title or "Music bed").strip()[:80] or "Music bed",
        "style": f"{style}, instrumental"[:1000],
        "negative_tags": NEGATIVE,
        # Suno's floor is 10 s and it tends to run short of a hint, so ask for 2 s more.
        "duration": max(10, min(360, int(math.ceil(float(duration_s))) + 2)),
        "audio_format": "wav",
    }


def _httpx_transport(key):
    import httpx
    client = httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=True)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def http(method, path, body=None):
        r = client.request(method, BASE + path, headers=headers, json=body)
        try:
            data = r.json()
        except ValueError:
            data = {"raw": r.text[:500]}
        if r.status_code >= 400:
            msg = (data.get("error") or {}).get("message") if isinstance(data, dict) else None
            raise SunoError(f"APIMart HTTP {r.status_code}: {msg or str(data)[:300]}")
        return data

    def download(url, dest):
        with client.stream("GET", url) as r:
            if r.status_code != 200:
                raise SunoError(f"download failed HTTP {r.status_code}")
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)

    return http, download


def generate(style, title, duration_s, requests, dest_dir, log, cancel_check=None, budget_s=360,
             key=None, transport=None, sleep=time.sleep, on_progress=None):
    """Submit `requests` Suno requests, wait for them, download every track.

    Returns a list of {"path", "duration", "version", "task_id", "index"} in request order.
    Raises SunoRefused when every request was refused by content review, SunoError when nothing
    came back for any other reason, Canceled when cancel_check() turns true.
    """
    key = key or api_key()
    if not key:
        raise SunoError("no APIMART_KEY on this worker")
    http, download = transport or _httpx_transport(key)
    tasks = []
    errors = []
    for i in range(max(1, int(requests))):
        version = VERSIONS[i % len(VERSIONS)]
        try:
            r = http("POST", "/v1/music/generations", request_body(style, title, duration_s, version))
            data = r.get("data") if isinstance(r, dict) else None
            tid = data[0].get("task_id") if isinstance(data, list) and data else None
            if not tid:
                raise SunoError(f"no task id in the reply: {str(r)[:200]}")
            tasks.append({"task_id": tid, "version": version, "status": "submitted"})
            log(f"suno: request {i + 1} ({version}) -> {tid}")
        except SunoError as exc:
            errors.append(str(exc))
            log(f"suno: request {i + 1} ({version}) refused at submit: {exc}")
    if not tasks:
        raise SunoError("; ".join(errors) or "nothing submitted")

    t0 = time.monotonic()
    while any(t["status"] not in ("completed", "failed") for t in tasks):
        if cancel_check and cancel_check():
            raise Canceled()
        if time.monotonic() - t0 > budget_s:
            for t in tasks:
                if t["status"] not in ("completed", "failed"):
                    t["status"] = "failed"
                    t["error"] = f"still {t.get('progress', 0)}% after {budget_s} s"
            break
        sleep(POLL_S)
        for t in tasks:
            if t["status"] in ("completed", "failed"):
                continue
            try:
                d = (http("GET", f"/v1/music/tasks/{t['task_id']}") or {}).get("data") or {}
            except SunoError as exc:   # a flapping poll is not a failed task; try again next round
                log(f"suno: poll {t['task_id']}: {exc}")
                continue
            t["status"] = d.get("status") or t["status"]
            t["progress"] = d.get("progress")
            if t["status"] == "completed":
                t["music"] = ((d.get("result") or {}).get("music")) or []
                t["credits_cost"] = d.get("credits_cost")
            elif t["status"] == "failed":
                err = d.get("error") or {}
                t["error"] = err.get("message") or "failed"
                t["refused"] = err.get("reason") == "content_policy_violation"
        if on_progress:
            done = sum(t["status"] in ("completed", "failed") for t in tasks)
            prog = [float(t.get("progress") or 0) for t in tasks]
            on_progress(min(0.99, (sum(prog) / (100.0 * len(tasks))) if prog else done / len(tasks)))

    tracks = []
    for t in tasks:
        if t["status"] != "completed":
            log(f"suno: {t['task_id']} {t['status']}: {t.get('error')}")
            continue
        for j, m in enumerate(t.get("music") or []):
            url = (m or {}).get("audio_url")
            if not url:
                continue
            ext = os.path.splitext(url.split("?")[0])[1].lower()
            ext = ext if ext in _AUDIO_EXT else ".wav"
            dest = os.path.join(dest_dir, f"suno-{len(tracks) + 1}{ext}")
            try:
                download(url, dest)
            except Exception as exc:
                log(f"suno: download of {t['task_id']}#{j} failed: {str(exc)[:200]}")
                continue
            tracks.append({"path": dest, "duration": m.get("duration"), "version": t["version"],
                           "task_id": t["task_id"], "index": j})
    if not tracks:
        if tasks and all(t.get("refused") for t in tasks):
            raise SunoRefused("Suno's content review refused the request")
        reasons = [t.get("error") for t in tasks if t.get("error")] + errors
        raise SunoError("no track came back: " + ("; ".join(r for r in reasons if r) or "unknown"))
    return tracks
