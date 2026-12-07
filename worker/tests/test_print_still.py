"""print_still: one capture of a HyperFrames composition at print size."""
import os
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runners import print_still as ps  # noqa: E402


def tiny_png(path, w=3, h=2):
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\x00\x00\x00" * w for _ in range(h))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class CompositionSize(unittest.TestCase):
    def test_root_with_sizes(self):
        html = '<html><body><div id="root" data-composition-id="poster" data-width="1402" data-height="1122" data-duration="1">'
        self.assertEqual(ps.composition_size(html), (1402, 1122))

    def test_attribute_order_and_quotes(self):
        html = "<div\n data-height='1122'\n data-width=1402 data-composition-id='x'>"
        self.assertEqual(ps.composition_size(html), (1402, 1122))

    def test_skips_a_root_without_sizes(self):
        html = '<div data-composition-id="a"></div><section data-composition-id="b" data-width="800" data-height="640">'
        self.assertEqual(ps.composition_size(html), (800, 640))

    def test_none(self):
        self.assertIsNone(ps.composition_size('<div data-width="10" data-height="10">'))


class Spec(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(ps.parse_spec({"width": 8858, "height": 7087, "dpi": 150}),
                         {"width": 8858, "height": 7087, "dpi": 150.0})

    def test_rejects(self):
        for bad in [None, [], {"width": 8858}, {"width": 8858.5, "height": 7087}, {"width": True, "height": 7087},
                    {"width": 20000, "height": 1000}, {"width": 16384, "height": 16384},
                    {"width": 8858, "height": 7087, "dpi": 5}]:
            with self.assertRaises(ValueError, msg=bad):
                ps.parse_spec(bad)


class Plan(unittest.TestCase):
    def test_harmony_poster(self):
        zoom, scale = ps.plan(ps.parse_spec({"width": 8858, "height": 7087}), (1402, 1122))
        self.assertEqual(zoom[:2], ["--zoom", "0,0,1402,1122"])
        self.assertEqual(zoom[2], "--zoom-scale")
        # covers both axes, so the fix-up only shrinks
        self.assertGreaterEqual(1402 * scale, 8858 - 1e-6)
        self.assertGreaterEqual(1122 * scale, 7087 - 1e-6)
        self.assertLess(1122 * scale - 7087, 8)

    def test_wrong_shape_is_refused(self):
        with self.assertRaisesRegex(ValueError, "never stretched"):
            ps.plan(ps.parse_spec({"width": 8858, "height": 7087}), (1080, 1920))

    def test_oversize_design_is_refused(self):
        with self.assertRaisesRegex(ValueError, "4096"):
            ps.plan(ps.parse_spec({"width": 8858, "height": 7087}), (5000, 4000))

    def test_no_root(self):
        with self.assertRaises(ValueError):
            ps.plan(ps.parse_spec({"width": 8858, "height": 7087}), None)


class Png(unittest.TestCase):
    def test_size_and_dpi_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.png")
            tiny_png(p)
            self.assertEqual(ps.png_size(p), (3, 2))
            self.assertIsNone(ps.read_dpi(p))
            ps.set_dpi(p, 150)
            self.assertAlmostEqual(ps.read_dpi(p), 150, delta=0.05)
            ps.set_dpi(p, 300)  # replaces, never duplicates
            self.assertAlmostEqual(ps.read_dpi(p), 300, delta=0.05)
            with open(p, "rb") as f:
                self.assertEqual(f.read().count(b"pHYs"), 1)
            self.assertEqual(ps.png_size(p), (3, 2))


if __name__ == "__main__":
    unittest.main()
