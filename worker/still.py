"""A still for a finished video, made from the file the worker already has.

The render platform draws a ~40 KB JPEG on every tile and player that has one
(rp_renders.poster_path, platform migration 0059). Without one, the browser
opens the MP4 master to show a frame, and browsers doing that were 9-12 GB/day
of Supabase egress (review 2026-10-02). Here the frame costs nothing: the
master is on this disk, about to be deleted with work_dir.

One frame, 480 px on the long edge, never a flat one (an intro fading from
black): a second in, else earlier, else later. Best effort throughout. A
render must never fail or wait over its still, so every error returns None and
the platform falls back to capturing it in the browser.

A print-size IMAGE (render_workspace `print`: 8858 x 7087 PNG, tens of MB) gets
one too: a 2400 px JPEG of the whole picture, flattened on white. The platform
shows it in the job preview, on tiles and to the builder, and Download keeps
the full file. Images at most 2400 px on the long edge (every social still)
get none and show themselves, exactly as before.
"""
import os
import subprocess

from extract.common import find_ffmpeg_tool

MAX_EDGE = 480
FLAT_STDEV = 6.0
VIDEO_EXTS = {"mp4", "mov", "webm", "m4v"}
IMAGE_EXTS = {"png", "jpg", "jpeg", "webp"}
PREVIEW_EDGE = 2400
# The worker runs windowless; without this every ffmpeg call flashes a console.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _gray_stdev(ffmpeg, path, t):
    """Luminance spread of the frame at t, from a 32x32 grey decode."""
    r = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", str(t), "-i", path,
         "-frames:v", "1", "-vf", "scale=32:32", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        capture_output=True, timeout=60, creationflags=NO_WINDOW,
    )
    px = r.stdout
    if r.returncode != 0 or len(px) < 1024:
        return None
    mean = sum(px) / len(px)
    return (sum((p - mean) ** 2 for p in px) / len(px)) ** 0.5


def _image_size(path):
    r = subprocess.run(
        [find_ffmpeg_tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path],
        capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW,
    )
    w, h = (int(v) for v in r.stdout.strip().split("x")[:2])
    return w, h


def preview_size(w, h, edge=PREVIEW_EDGE):
    """The preview's pixels, or None when the image is small enough to show itself."""
    if max(w, h) <= edge:
        return None
    k = edge / max(w, h)
    return max(1, round(w * k)), max(1, round(h * k))


def make_image_preview(image_path, out_path, log=print):
    """A 2400 px JPEG of a print-size still, flattened on white; out_path or None."""
    try:
        size = preview_size(*_image_size(image_path))
        if not size:
            return None
        pw, ph = size
        r = subprocess.run(
            [find_ffmpeg_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-i", image_path,
             "-filter_complex", f"color=c=white:s={pw}x{ph}[bg];[0:v]scale={pw}:{ph}:flags=lanczos[fg];"
                                f"[bg][fg]overlay=shortest=1:format=auto",
             "-frames:v", "1", "-q:v", "3", "-y", out_path],
            capture_output=True, timeout=120, creationflags=NO_WINDOW,
        )
        if r.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            log(f"still: {pw}x{ph} preview of a print-size image ({os.path.getsize(out_path) // 1024} KB)")
            return out_path
        log(f"still: image preview failed ({r.stderr.decode(errors='replace').strip()[:160]})")
    except Exception as e:  # never fail a render over its preview
        log(f"still: image preview skipped ({str(e)[:160]})")
    return None


def make_still(video_path, ext, out_path, log=print):
    """Write a JPEG still of video_path to out_path; return out_path or None."""
    if (ext or "").lower() in IMAGE_EXTS:
        return make_image_preview(video_path, out_path, log)
    if (ext or "").lower() not in VIDEO_EXTS:
        return None
    try:
        ffmpeg = find_ffmpeg_tool("ffmpeg")
        for t in (1, 0.4, 2.5):
            spread = _gray_stdev(ffmpeg, video_path, t)
            if spread is None or spread < FLAT_STDEV:
                continue
            scale = (f"scale='if(gt(iw,ih),min({MAX_EDGE},iw),-2)'"
                     f":'if(gt(iw,ih),-2,min({MAX_EDGE},ih))'")
            r = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", str(t), "-i", video_path,
                 "-frames:v", "1", "-vf", scale, "-q:v", "5", "-y", out_path],
                capture_output=True, timeout=60, creationflags=NO_WINDOW,
            )
            if r.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                return out_path
        log("still: no usable frame (flat or undecodable); the browser will capture one")
    except Exception as e:  # never fail a render over its still
        log(f"still: skipped ({str(e)[:160]})")
    return None
