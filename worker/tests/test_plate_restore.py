"""plate_restore: param validation (runner, worker venv) and the pixel side (plate_restore/restore.py, needs OpenCV)
on a synthetic clip: a car with a garbled plate drives in and parks; the dealer's artwork must go on over the parked
frames, hold still there, and an artwork placed off the real plate must be caught by the alignment check.

    cd worker && ..\\.venv\\Scripts\\python.exe -m unittest tests.test_plate_restore
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from runners import plate_restore as runner  # noqa: E402  (needs the worker venv: db -> supabase)
except ImportError:
    runner = None

try:
    import cv2
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plate_restore"))
    import restore  # noqa: E402
except ImportError:
    restore = None


def _params(**over):
    p = {"org_id": "o", "job_id": "j", "source": {"bucket": "assets", "path": "a"},
         "elements": [{"name": "plate", "art": {"bucket": "assets", "path": "art"}, "box": [10, 10, 100, 40]}]}
    p.update(over)
    return p


@unittest.skipUnless(runner, "runner imports need the worker venv")
class Validate(unittest.TestCase):
    def test_defaults(self):
        v = runner.validate(_params())
        self.assertEqual(v["anchor_frame"], -1)
        self.assertEqual(v["options"], {})

    def test_needs_art(self):
        with self.assertRaises(RuntimeError):
            runner.validate(_params(elements=[{"name": "plate", "box": [10, 10, 100, 40]}]))

    def test_bad_box(self):
        with self.assertRaises(RuntimeError):
            runner.validate(_params(elements=[{"name": "p", "art": {"bucket": "b", "path": "x"}, "box": [10, 10, 12, 40]}]))

    def test_duplicate_names(self):
        el = {"name": "p", "art": {"bucket": "b", "path": "x"}, "box": [0, 0, 50, 20]}
        with self.assertRaises(RuntimeError):
            runner.validate(_params(elements=[dict(el), dict(el)]))

    def test_too_many(self):
        els = [{"name": f"p{i}", "art": {"bucket": "b", "path": "x"}, "box": [0, 0, 50, 20]} for i in range(5)]
        with self.assertRaises(RuntimeError):
            runner.validate(_params(elements=els))

    def test_spec(self):
        v = runner.validate(_params(anchor_frame=40))
        spec = runner.build_spec(v, "W", "clip.mp4", lambda obj, name: f"DL:{name}:{obj['path']}")
        self.assertEqual(spec["anchor_frame"], 40)
        self.assertEqual(spec["elements"][0]["art"], "DL:plate-art:art")
        self.assertEqual(spec["elements"][0]["box"], [10.0, 10.0, 100.0, 40.0])


# ------------------------------------------------------------------------------------------------ synthetic clip
W, H, N, PARK = 480, 270, 50, 26
PW, PH = 120, 40


def _plate(text, w, h, font=None, dx=0.0, size=0.9):
    """A dark plate with light lettering. The clip's plate uses the same text in another font, nudged: what a video
    model's garble looks like (Seedance keeps the layout, gets the glyphs wrong)."""
    img = np.full((h, w, 3), 30, np.uint8)
    scale = h / 40.0
    cv2.putText(img, text, (int((0.07 + dx) * w), int(0.72 * h)), font if font is not None else cv2.FONT_HERSHEY_SIMPLEX,
                size * scale, (235, 235, 235), max(1, int(round(2 * scale))), cv2.LINE_AA)
    return img


def _scene(rng):
    bg = (cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 3) * 120 + 60).astype(np.uint8)
    car = (cv2.GaussianBlur(rng.random((150, 300)).astype(np.float32), (0, 0), 2) * 60 + 150).astype(np.uint8)
    for y in range(20, 60, 6):                       # a grille, for texture around the plate
        car[y:y + 2, 60:240] = 70
    return np.dstack([bg] * 3), np.dstack([car] * 3)


def _clip(path, text="A8 12B", font=None):
    """Default: Seedance-like garble of the art's "AB 123": same font and layout, two glyphs wrong, a little soft."""
    rng = np.random.default_rng(3)
    bg, car = _scene(rng)
    plate = cv2.GaussianBlur(_plate(text, PW, PH, font=font), (0, 0), 0.8)
    car = car.copy()
    car[80:80 + PH, 90:90 + PW] = plate
    frames, xs = [], []
    for t in range(N):
        u = min(1.0, t / PARK)
        x = int(round(330 - 230 * (1 - (1 - u) ** 2)))   # decelerates into its spot, then parks
        f = bg.copy()
        f[60:210, x:x + 300] = car[:, :min(300, W - x)]
        frames.append(cv2.GaussianBlur(f, (0, 0), 0.7))
        xs.append(x)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    x = xs[-1]
    return [x + 90, 140, x + 90 + PW, 140 + PH]          # plate box on the last frame


def _have_ffmpeg():
    try:
        return subprocess.run([restore.ffmpeg_tool("ffmpeg"), "-version"], capture_output=True).returncode == 0
    except Exception:  # noqa: BLE001
        return False


@unittest.skipUnless(restore and _have_ffmpeg(), "needs OpenCV and ffmpeg")
class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="plate_restore_")
        cls.clip = os.path.join(cls.tmp, "clip.mp4")
        cls.box = _clip(cls.clip)
        cls.art = os.path.join(cls.tmp, "art.png")
        cv2.imwrite(cls.art, _plate("AB 123", 600, 200))

    def _spec(self, **over):
        s = {"clip": self.clip, "out": os.path.join(self.tmp, "out.mp4"), "proof": os.path.join(self.tmp, "proof.png"),
             "report": os.path.join(self.tmp, "report.json"), "anchor_frame": -1,
             "elements": [{"name": "plate", "art": self.art, "box": self.box, "reads": "AB 123"}]}
        s.update(over)
        return s

    def test_parked_plate_gets_the_art_and_holds_still(self):
        rep = restore.restore(self._spec())
        el = rep["elements"][0]
        self.assertIsNotNone(el.get("run"), el)
        s, e = el["run"]
        self.assertEqual(e, N - 1)
        self.assertLessEqual(s, PARK)                          # every parked frame is fixed
        self.assertFalse(el["checks"]["changed_while_still"])
        self.assertGreater(el["art_match"]["fixed"], el["art_match"]["clip"])
        # Tracking: on every fixed frame (moving ones included) the artwork has moved exactly as the car did since the
        # anchor, within 1.5 px. A print sliding off the car's motion is what doubled the letters on Kah Motor
        # (Freed 103-107). (Where the anchor puts it is the artwork match's job: on the letters, not the plate edge.)
        def car_x(t):
            u = min(1.0, t / PARK)
            return int(round(330 - 230 * (1 - (1 - u) ** 2)))
        qa = np.array(el["corners"][str(e)] if str(e) in el["corners"] else el["corners"][e])
        for t, q in el["corners"].items():
            t = int(t)
            expect = qa + np.array([car_x(t) - car_x(e), 0.0])
            self.assertLess(float(np.abs(np.array(q) - expect).max()), 1.5, f"frame {t}: {q}")
        out = restore.read_clip(self._spec()["out"])
        orig = restore.read_clip(self.clip)
        self.assertEqual(len(out), N)
        for t in range(0, s):                              # frames it could not place: as drawn (re-encode noise only)
            self.assertLess(float(np.abs(out[t].astype(np.int16) - orig[t]).mean()), 3.0, f"frame {t} changed")
        self.assertTrue(os.path.exists(self._spec()["proof"]))

    def test_offset_artwork_is_cut(self):
        orig = restore.read_clip(self.clip)
        art, mask, _ = restore.load_art(self.art)
        Ha, quad, _, _ = restore.anchor_pose(orig, art, mask, N - 1, self.box, restore.DEFAULTS)
        Hs = [None] * N
        for t in range(PARK, N):
            Hs[t] = Ha
        shift = np.array([[1, 0, 6.0], [0, 1, 0], [0, 0, 1]])
        for t in range(PARK, PARK + 6):                   # six frames placed 6 px off the real plate
            Hs[t] = shift @ Ha
        out, info = restore.alignment(orig, Hs, N - 1, art.shape[:2], quad, restore.DEFAULTS)
        self.assertTrue(info.get("cut_at"), info)
        self.assertIsNone(out[PARK])
        self.assertIsNotNone(out[N - 1])

    def test_stretched_pose_on_a_moving_car_is_cut(self):
        # Seen on the PC (ffmpeg 9 decode): on frames 11-17 the pose's left side lagged the car by 39 -> 9 px while
        # the right side held. On the plain car body the left-edge search landed near its expected spot by chance,
        # so only the edge's strength showed it was gone.
        orig = restore.read_clip(self.clip)
        art, mask, _ = restore.load_art(self.art)
        Ha, quad, _, _ = restore.anchor_pose(orig, art, mask, N - 1, self.box, restore.DEFAULTS)
        qa = restore.quad_of(Ha, quad)

        def car_x(t):
            u = min(1.0, t / PARK)
            return int(round(330 - 230 * (1 - (1 - u) ** 2)))
        lag = {11: 39.6, 12: 31.0, 13: 25.8, 14: 20.5, 15: 15.9, 16: 12.1, 17: 9.0}
        Hs = [None] * N
        for t in range(11, N):
            q = qa + np.array([car_x(t) - car_x(N - 1), 0.0])
            if t in lag:
                q[[0, 3], 0] -= lag[t]
            Hs[t] = cv2.getPerspectiveTransform(np.float32(quad), np.float32(q)).astype(np.float64)
        out, info = restore.alignment(orig, Hs, N - 1, art.shape[:2], quad, restore.DEFAULTS)
        self.assertTrue(info.get("cut_at"), info)
        self.assertTrue(all(out[t] is None for t in lag), info)
        self.assertIsNotNone(out[18])

    def test_photo_of_the_plate_is_cropped_to_its_face(self):
        # Dealers send a photo of the plate on the car (Titan 12-04, Car Regency Odyssey 12-08): the whole photo was
        # taken as the plate face and the letters could not line up. Clean artwork must pass through untouched.
        rng = np.random.default_rng(5)
        photo = (cv2.GaussianBlur(rng.random((400, 900)).astype(np.float32), (0, 0), 2) * 90 + 20).astype(np.uint8)
        photo = np.dstack([photo] * 3)
        face = cv2.bitwise_not(_plate("AB 123", 600, 200))              # light plate, dark letters
        src = np.float32([[0, 0], [600, 0], [600, 200], [0, 200]])
        dst = np.float32([[150, 110], [760, 100], [750, 300], [145, 310]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(face, M, (900, 400))
        inside = cv2.warpPerspective(np.full((200, 600), 255, np.uint8), M, (900, 400)) > 127
        photo[inside] = warped[inside]
        p = os.path.join(self.tmp, "photo_art.jpg")
        cv2.imwrite(p, photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        info = {}
        rgb, _, src_w = restore.load_art(p, info)
        self.assertIn("cropped_from_photo", info)
        self.assertLess(float(np.abs(np.array(info["cropped_from_photo"]) - dst).max()), 6.0, info)
        self.assertAlmostEqual(rgb.shape[1] / rgb.shape[0], 3.0, delta=0.25)
        info = {}
        rgb, _, _ = restore.load_art(self.art, info)                    # clean artwork: as it is
        self.assertEqual(info, {})
        self.assertEqual(rgb.shape[:2], (200, 600))

    def test_quality_gate_leaves_the_clip_alone(self):
        spec = self._spec(out=os.path.join(self.tmp, "gate-out.mp4"), options={"min_art_gain": 5.0})
        with self.assertRaises(RuntimeError) as cm:
            restore.restore(spec)
        self.assertIn("did not go on cleanly", str(cm.exception))
        self.assertFalse(os.path.exists(spec["out"]))

    def test_too_small_is_refused(self):
        x0, y0, x1, y1 = self.box
        with self.assertRaises(RuntimeError) as cm:
            restore.restore(self._spec(elements=[{"name": "plate", "art": self.art, "box": [x0, y0, x0 + 40, y0 + 14]}]))
        self.assertIn("too small", str(cm.exception))

    def test_box_outside_the_clip(self):
        with self.assertRaises(RuntimeError) as cm:
            restore.restore(self._spec(elements=[{"name": "plate", "art": self.art, "box": [900, 600, 1100, 700]}]))
        self.assertIn("CLIP pixels", str(cm.exception))

    def test_report_written_when_nothing_fixed(self):
        spec = self._spec(elements=[{"name": "plate", "art": self.art, "box": [900, 600, 1100, 700]}])
        with self.assertRaises(RuntimeError):
            restore.restore(spec)
        with open(spec["report"]) as f:
            self.assertIn("CLIP pixels", json.load(f)["elements"][0]["error"])


if __name__ == "__main__":
    unittest.main()
