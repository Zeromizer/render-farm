"""audio_gen runner: an instrumental music bed from a text description, generated
by the headless ComfyUI at config.COMFYUI_DIR (the same server video_gen uses).

params (jsonb):
  audio_gen:
    org_id / user_id / track_id   uuids, for scoping and logging only. The platform
                         (render-platform lib/music-generate.ts) scopes on org_id and
                         files the result against track_id; nothing here writes to rp_*.
    model                yue2_inst (default; see audiogen/graphs.py for what that is)
    prompt               required: the STYLE description (genre, mood, tempo, instruments)
    tags                 required: what goes in the model's lyrics input. For yue2_inst that
                         is timed section tags, one per line: "[intro 0:00-0:03]" ...
                         (intro | verse | pre-chorus | chorus | bridge | outro only)
    duration_s           4-180, the length to deliver (default 30)
    seed                 int (default 0)
    cfg_scale            optional; applied only when the exported graph has the input
                         (ComfyUI v0.36.0, the tag this box runs, does not), ignored otherwise
    engine               "suno" = Suno v6 via APIMart first (audiogen/suno.py), YuE2 only if Suno
                         gives nothing usable (no APIMART_KEY, refused, failed, every take too
                         short). Anything else, or absent = YuE2 only, as before.
    takes                Suno takes wanted (default 1; the platform asks for 4 = two requests)
    require_suno         fail if Suno returns no usable take, including missing credentials
    fallback_takes       YuE2 takes to make when falling back (default 1, at most 3)
    title                optional title for Suno

Result (params.audio_gen_result): duration_s / generated_s of take 1, model ("suno_v6" or the
YuE2 model), engine ("suno" | "yue2"), fallback_reason, and takes[]: take 1 is outputs/<jid>.wav,
takes 2.. are uploaded beside it as outputs/<jid>-take<n>.wav (path set), each cut to length.

Output: 48 kHz stereo 16-bit WAV, trimmed to duration_s with a fade-out (see fade_seconds:
the model never ends on its own, so the fade is the ending), uploaded as
outputs/<jid>.wav like every other engine. The measured length is written back onto the row
as params.audio_gen_result so the platform does not have to claim a length it did not check.

WHY THIS ENGINE EXISTS: the platform's music library could only hold audio that already
existed somewhere (an upload, a post, a reference video). This is the one source that starts
from a sentence, and like video_gen and matte it lives here because nothing else has a GPU.

VRAM: 5-10 GB peak measured (grows with length), so the TTS workers are paused for the duration
exactly as for H3, and ComfyUI is told to drop the model afterwards. The ComfyUI queue is
serial: a bed waits behind an H3 clip that is already sampling, and vice versa.
"""
import json
import math
import os
import subprocess
import time
from datetime import datetime

import httpx

import db
import proc
from audiogen import graphs, progress, suno
from videogen import comfy_client, estimate, tts_guard
from videogen.segments import _tool   # the ffmpeg resolver that survives the Startup-shortcut PATH

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_AUDIO_EXT = (".flac", ".wav", ".mp3", ".opus", ".ogg", ".m4a")
# Shorter than this share of the request and it is not the bed that was asked for.
_MIN_SHARE = 0.7


def _ff(cmd):
    cmd = [_tool(cmd[0])] + list(cmd[1:])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       creationflags=_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed ({r.returncode}): {r.stderr[-800:]}")
    return r


def _duration(path):
    r = _ff(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path])
    return float(json.loads(r.stdout)["format"]["duration"])


def _fetch_audio(outputs, dest_stem):
    """Download the saved audio named in a /history outputs dict; returns the local path.

    comfy_client.fetch_output only knows video containers. Same rule as there: only
    type == "output" entries count, because loader nodes report their inputs as previews."""
    for node_out in outputs.values():
        for key in ("audio", "audios"):
            for f in node_out.get(key, []) or []:
                name = f.get("filename", "")
                if f.get("type", "output") != "output" or not name.lower().endswith(_AUDIO_EXT):
                    continue
                dest = dest_stem + os.path.splitext(name)[1].lower()
                params = {"filename": name, "subfolder": f.get("subfolder", ""), "type": "output"}
                with httpx.stream("GET", comfy_client._url("/view"), params=params,
                                  timeout=comfy_client._TIMEOUT) as r:
                    if r.status_code != 200:
                        raise comfy_client.ComfyError(f"/view failed HTTP {r.status_code} for {name}")
                    with open(dest, "wb") as out:
                        for chunk in r.iter_bytes(1 << 20):
                            out.write(chunk)
                return dest
    raise comfy_client.ComfyError(f"no audio in comfyui outputs: {json.dumps(outputs)[:800]}")


def fade_seconds(duration_s):
    """How long the closing fade is: 5% of the bed, between 0.8 and 2 s.

    Every measured take ran to its token budget instead of ending on its last section
    tag, so the delivered ending is always a cut, and a cut needs a fade long enough to
    read as one: 0.4 s (the first guess, sized for tidying a composed ending) is a
    click with manners. 0.8 s keeps a 15 s ad bed from losing its last beat; 2 s is the
    usual tail under a longer piece."""
    return min(2.0, max(0.8, float(duration_s) * 0.05))


def finish(src, dest, duration_s, log):
    """Trim to duration_s, fade the tail, write 48 kHz stereo s16 WAV. Returns the length written.

    A bed that is 32 s under a 30 s video is a bed somebody has to cut by hand, so the
    cut is made here, to the length asked for, with fade_seconds() over the end."""
    have = _duration(src)
    if have < duration_s * _MIN_SHARE:
        raise RuntimeError(f"the model stopped at {have:.1f} s of the {duration_s:g} s asked for; "
                           f"try again (a retry uses a new seed)")
    length = min(have, float(duration_s))
    fade = fade_seconds(length)
    fade_at = max(0.0, length - fade)
    _ff(["ffmpeg", "-v", "error", "-y", "-i", src, "-t", f"{length:.3f}",
         "-af", f"afade=t=out:st={fade_at:.3f}:d={fade:.3f}",
         "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", dest])
    log(f"audio_gen: {have:.2f} s generated -> {length:.2f} s delivered")
    return length, have


def _log_entries():
    try:
        return httpx.get(comfy_client._url("/internal/logs/raw"), timeout=5).json().get("entries") or []
    except (httpx.HTTPError, ValueError):
        return []


def _yue_take(jid, model, style, tags, duration_s, seed, work_dir, heartbeat, log, cancel_check,
              deadline, stem, cfg_scale=None):
    """One YuE2 take through ComfyUI; returns the raw audio path. Unchanged from the
    YuE2-only runner, lifted into a function so the Suno fallback can call it."""
    graph, meta = graphs.build(model, style, tags, duration_s, seed, f"audio_gen/{jid}",
                               cfg_scale=cfg_scale)
    log(f"audio_gen {meta}: {duration_s:g} s, seed {seed}, style {style[:80]!r}")

    db.set_phase(jid, "starting comfyui", 3)
    comfy_client.ensure_server(log)
    with tts_guard.paused(log):
        try:
            # See audiogen/progress.py: wait() was built for one run of diffusion steps and
            # reported "~2828 min left" on the first real job. The reader is swapped in for
            # this prompt only; video_gen runs in this same process next.
            reader = progress.Reader(duration_s, _log_entries,
                                     headroom=graphs.MODELS[model]["duration_headroom"])
            wrote = {"at": 0.0, "text": None}

            def on_status(phase, frac, eta):
                heartbeat.progress = int(5 + 85 * max(0.0, min(1.0, frac)))
                # wait()'s "sampling N/M" would be the reader's synthetic numbers.
                what = reader.label if phase.startswith("sampling") and reader.label else phase
                text = f"music: {what} - ~{estimate.fmt_eta(eta)} left"[:120]
                # The synthetic step moves every poll; the row does not need a write every 2 s.
                if text != wrote["text"] and time.monotonic() - wrote["at"] >= 5:
                    db.set_phase(jid, text, heartbeat.progress)
                    wrote.update(at=time.monotonic(), text=text)

            since = datetime.now().isoformat()
            db.set_phase(jid, "music: queued", 5)
            prompt_id = comfy_client.submit(graph)
            log(f"comfyui prompt {prompt_id} (audio_gen)")
            original = comfy_client.sampling_progress
            comfy_client.sampling_progress = reader
            try:
                outputs = comfy_client.wait(prompt_id, on_status, cancel_check,
                                            max(30, int(deadline - time.monotonic())),
                                            hint=graphs.hint(model, duration_s), since_iso=since)
            except comfy_client._CanceledSignal:
                raise proc.Canceled()
            finally:
                comfy_client.sampling_progress = original
            db.set_phase(jid, "music: fetching", 92)
            return _fetch_audio(outputs, os.path.join(work_dir, stem))
        finally:
            # Hand the card back whether we succeeded, failed or were canceled.
            comfy_client.free()


def _suno_takes(jid, style, title, duration_s, takes, work_dir, heartbeat, log, cancel_check, deadline):
    """Suno via APIMart: ceil(takes/2) requests, every usable take cut to length.
    Returns [(local_wav, length, generated, version)], best first (Suno's own order)."""
    requests = max(1, math.ceil(takes / 2))
    db.set_phase(jid, "music: composing (Suno)", 5)
    wrote = {"at": 0.0}

    def on_progress(frac):
        heartbeat.progress = int(5 + 80 * frac)
        if time.monotonic() - wrote["at"] >= 5:
            db.set_phase(jid, f"music: composing (Suno) {int(frac * 100)}%", heartbeat.progress)
            wrote["at"] = time.monotonic()

    budget = max(60, min(360, int(deadline - time.monotonic()) - 600))   # leave room for the fallback
    try:
        got = suno.generate(style, title, duration_s, requests, work_dir, log, cancel_check=cancel_check,
                            budget_s=budget, on_progress=on_progress)
    except suno.Canceled:
        raise proc.Canceled()
    out = []
    for n, t in enumerate(got, 1):
        local = os.path.join(work_dir, f"audio_gen-take{n}.wav")
        try:
            length, have = finish(t["path"], local, duration_s, log)
        except RuntimeError as exc:   # a take that stopped short is skipped, not fatal
            log(f"suno take {n} ({t['version']}) skipped: {str(exc)[:160]}")
            continue
        out.append((local, length, have, t["version"]))
        if len(out) >= takes:
            break
    if not out:
        raise suno.SunoError(f"none of the {len(got)} Suno takes reached {duration_s * _MIN_SHARE:.0f} s")
    return out


def run(job, repo, work_dir, heartbeat, log, cancel_check, timeout_seconds):
    jid = job["id"]
    params = job.get("params") or {}
    p = params.get("audio_gen") or {}
    deadline = time.monotonic() + timeout_seconds

    model = p.get("model") or "yue2_inst"
    style = (p.get("prompt") or "").strip()
    tags = (p.get("tags") or "").strip()
    if not style:
        raise RuntimeError("audio_gen needs params.audio_gen.prompt (the style description)")
    if not tags:
        raise RuntimeError("audio_gen needs params.audio_gen.tags (the section tags that stand in for lyrics)")
    try:
        duration_s = float(p.get("duration_s") or 30)
    except (TypeError, ValueError):
        raise RuntimeError(f"audio_gen duration_s must be a number, got {p.get('duration_s')!r}")
    if not 4 <= duration_s <= 180:
        raise RuntimeError(f"audio_gen duration_s must be 4-180, got {duration_s:g}")
    seed = int(p.get("seed") or 0)
    # engine "suno" = Suno first, YuE2 if Suno gives nothing; anything else = YuE2 only (the
    # Music Lab, and every task queued before the platform asked for Suno).
    engine = (p.get("engine") or "yue2").lower()
    takes = max(1, min(8, int(p.get("takes") or 1)))
    fallback_takes = max(1, min(3, int(p.get("fallback_takes") or 1)))

    strict = p.get("require_suno") is True
    if strict and engine != "suno":
        raise RuntimeError("Suno required but engine is not suno")
    if not strict:
        graphs.build(model, style, tags, duration_s, seed, f"audio_gen/{jid}", cfg_scale=p.get("cfg_scale"))

    made, engine_used, fallback_reason = [], "yue2", None
    if engine == "suno":
        if not suno.api_key():
            fallback_reason = "no APIMART_KEY on the worker"
        else:
            try:
                made = _suno_takes(jid, style, p.get("title") or style[:60], duration_s, takes, work_dir,
                                   heartbeat, log, cancel_check, deadline)
                engine_used = "suno"
            except proc.Canceled:
                raise
            except Exception as exc:
                fallback_reason = str(exc)[:300]
        if strict and not made:
            raise RuntimeError(f"Suno required: {fallback_reason or 'no usable take'}")
        if fallback_reason:
            log(f"audio_gen: Suno unavailable ({fallback_reason}); falling back to YuE2")

    if not made:
        n_yue = fallback_takes if engine == "suno" else 1
        for i in range(n_yue):
            if i and time.monotonic() > deadline - 300:
                log(f"audio_gen: stopping YuE2 at {i} take(s): not enough time left for another")
                break
            raw = _yue_take(jid, model, style, tags, duration_s, seed + i, work_dir, heartbeat, log,
                            cancel_check, deadline, f"audio_gen-raw{i + 1}", cfg_scale=p.get("cfg_scale"))
            db.set_phase(jid, "music: trimming", 95)
            local = os.path.join(work_dir, f"audio_gen-take{i + 1}.wav")
            length, have = finish(raw, local, duration_s, log)
            made.append((local, length, have, model))
        model_used = model
    else:
        model_used = "suno_v6"

    # Take 1 is the job's output (outputs/<jid>.wav, uploaded by the worker loop); the rest go up
    # beside it as outputs/<jid>-take<n>.wav for the platform to file as alternates.
    takes_meta = [{"take": 1, "path": None, "duration_s": round(made[0][1], 3), "variant": made[0][3]}]
    for n, (local, length, have, variant) in enumerate(made[1:], 2):
        remote = f"outputs/{jid}-take{n}.wav"
        try:
            db.upload_file(remote, local, "audio/wav")
            takes_meta.append({"take": n, "path": remote, "duration_s": round(length, 3), "variant": variant})
        except Exception as exc:
            log(f"audio_gen: take {n} upload failed (continuing with fewer takes): {str(exc)[:160]}")

    # Best effort: the audio is the deliverable, the note about it is not.
    try:
        db.update_job(jid, {"params": {**params, "audio_gen_result": {
            "duration_s": round(made[0][1], 3), "generated_s": round(made[0][2], 3), "model": model_used,
            "engine": engine_used, "fallback_reason": fallback_reason, "takes": takes_meta}}})
    except Exception as exc:
        log(f"audio_gen: could not record the measured length (continuing): {str(exc)[:160]}")

    heartbeat.progress = 97
    return made[0][0], "wav", "audio/wav"
