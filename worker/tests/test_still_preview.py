"""still.py's preview for print-size images (render_workspace `print`)."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

WORKER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRACT_DIR = os.path.join(WORKER, "extract")


def _norm(p):
    return os.path.normcase(os.path.abspath(p or "."))


def _import_still():
    """Import still.py as the worker does, whatever ran before.

    tests/test_layers.py puts worker/extract first on sys.path, so in a full
    discover `extract` resolves to worker/extract/extract.py (which needs cv2)
    instead of the worker/extract namespace package that still.py's
    `from extract.common import ...` means. In the worker process extract is
    never on sys.path, so this is a test-order problem only: import with the
    worker's own path, then put back whatever the other tests had bound."""
    saved_path = list(sys.path)
    saved = {k: v for k, v in sys.modules.items() if k == "extract" or k.startswith("extract.")}
    try:
        for k in saved:
            del sys.modules[k]
        sys.path[:] = [WORKER] + [p for p in saved_path if _norm(p) != _norm(EXTRACT_DIR)]
        import still as mod
        return mod
    finally:
        sys.path[:] = saved_path
        for k in [k for k in sys.modules if k == "extract" or k.startswith("extract.")]:
            del sys.modules[k]
        sys.modules.update(saved)


still = _import_still()


class PreviewSize(unittest.TestCase):
    def test_print_poster(self):
        self.assertEqual(still.preview_size(8858, 7087), (2400, 1920))

    def test_portrait(self):
        self.assertEqual(still.preview_size(7087, 8858), (1920, 2400))

    def test_social_still_shows_itself(self):
        self.assertIsNone(still.preview_size(1080, 1920))
        self.assertIsNone(still.preview_size(2400, 2400))


def _have_ffmpeg():
    try:
        still.find_ffmpeg_tool("ffmpeg")
        still.find_ffmpeg_tool("ffprobe")
        return True
    except Exception:  # noqa: BLE001
        return False


@unittest.skipUnless(_have_ffmpeg(), "ffmpeg not available")
class MakeImagePreview(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.ffmpeg = still.find_ffmpeg_tool("ffmpeg")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _png(self, w, h, alpha=False):
        path = os.path.join(self.dir, f"in_{w}x{h}.png")
        src = f"color=c=red@0.0:s={w}x{h},format=rgba" if alpha else f"testsrc2=s={w}x{h}"
        subprocess.run([self.ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", src, "-frames:v", "1", path], check=True)
        return path

    def test_big_png_gets_a_2400_preview(self):
        out = os.path.join(self.dir, "p.jpg")
        self.assertEqual(still.make_still(self._png(3000, 2400), "png", out, log=lambda _: None), out)
        self.assertEqual(still._image_size(out), (2400, 1920))

    def test_small_png_gets_none(self):
        out = os.path.join(self.dir, "p.jpg")
        self.assertIsNone(still.make_still(self._png(1080, 1350), "png", out, log=lambda _: None))
        self.assertFalse(os.path.exists(out))

    def test_transparent_is_flattened_on_white(self):
        out = os.path.join(self.dir, "p.jpg")
        self.assertEqual(still.make_still(self._png(2600, 2600, alpha=True), "png", out, log=lambda _: None), out)
        px = subprocess.run([self.ffmpeg, "-v", "error", "-i", out, "-vf", "scale=1:1", "-pix_fmt", "gray",
                             "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        self.assertGreater(px[0], 240)


if __name__ == "__main__":
    unittest.main()
