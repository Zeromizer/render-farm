"""audio_gen's Suno path (audiogen/suno.py): what is sent, how replies are read, and every way
it can give nothing (which is what sends the runner to YuE2). A fake APIMart; no network.

    cd worker && ..\.venv\Scripts\python.exe -m unittest tests.test_audio_gen_suno
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audiogen import suno  # noqa: E402


class FakeAPIMart:
    """Submit -> task ids; each poll advances; completed tasks carry two tracks."""

    def __init__(self, outcome="ok", polls_to_finish=2, submit_fail=()):
        self.outcome, self.polls_to_finish, self.submit_fail = outcome, polls_to_finish, set(submit_fail)
        self.bodies, self.polls, self.downloads = [], {}, []

    def http(self, method, path, body=None):
        if method == "POST":
            n = len(self.bodies)
            self.bodies.append(body)
            if n in self.submit_fail:
                raise suno.SunoError("APIMart HTTP 402: insufficient balance")
            return {"code": 200, "data": [{"status": "submitted", "task_id": f"task_{n}"}]}
        tid = path.rsplit("/", 1)[1]
        self.polls[tid] = self.polls.get(tid, 0) + 1
        if self.polls[tid] < self.polls_to_finish:
            return {"code": 200, "data": {"status": "processing", "progress": 50}}
        if self.outcome == "refused":
            return {"code": 200, "data": {"status": "failed", "error": {
                "message": "Your request did not pass content safety review.", "reason": "content_policy_violation"}}}
        if self.outcome == "failed":
            return {"code": 200, "data": {"status": "failed", "error": {"message": "upstream busy"}}}
        if self.outcome == "never":
            return {"code": 200, "data": {"status": "processing", "progress": 10}}
        return {"code": 200, "data": {"status": "completed", "progress": 100, "credits_cost": 0.5, "result": {"music": [
            {"audio_url": f"https://cdn.example/{tid}-a.wav?sig=1", "duration": 27.4},
            {"audio_url": f"https://cdn.example/{tid}-b.mp3", "duration": 31.0}]}}}

    def download(self, url, dest):
        self.downloads.append(url)
        with open(dest, "wb") as f:
            f.write(b"RIFF")


def run(fake, requests=2, **kw):
    d = tempfile.mkdtemp()
    log = []
    return suno.generate("Upbeat funk-pop, slap bass, 110 BPM.", "Funk bed", 24.4, requests, d, log.append,
                         key="sk-test", transport=(fake.http, fake.download), sleep=lambda s: None, **kw), log, d


class SunoTest(unittest.TestCase):
    def test_two_requests_make_four_takes_in_order(self):
        fake = FakeAPIMart()
        tracks, _, d = run(fake)
        self.assertEqual(len(tracks), 4)
        self.assertEqual([t["version"] for t in tracks], ["v6", "v6", "v6-wild", "v6-wild"])
        self.assertTrue(all(os.path.isfile(t["path"]) and t["path"].startswith(d) for t in tracks))
        self.assertTrue(tracks[0]["path"].endswith(".wav") and tracks[1]["path"].endswith(".mp3"))

    def test_the_request_is_instrumental_custom_mode_with_a_length_hint(self):
        fake = FakeAPIMart()
        run(fake, requests=1)
        b = fake.bodies[0]
        self.assertEqual((b["model"], b["version"], b["custom"], b["instrumental"]), ("suno", "v6", True, True))
        self.assertEqual(b["duration"], 27)   # ceil(24.4) + 2
        self.assertTrue(b["style"].endswith(", instrumental") and "110 BPM" in b["style"])
        self.assertIn("vocals", b["negative_tags"])
        self.assertEqual(suno.request_body("x", "t", 3, "v6")["duration"], 10)   # Suno's floor

    def test_one_failed_submit_still_delivers_the_other_request(self):
        fake = FakeAPIMart(submit_fail={0})
        tracks, log, _ = run(fake)
        self.assertEqual(len(tracks), 2)
        self.assertTrue(any("refused at submit" in line for line in log))

    def test_every_submit_failing_raises_with_the_reason(self):
        with self.assertRaisesRegex(suno.SunoError, "402"):
            run(FakeAPIMart(submit_fail={0, 1}))

    def test_content_review_refusal_is_its_own_error(self):
        with self.assertRaises(suno.SunoRefused):
            run(FakeAPIMart(outcome="refused"))

    def test_failed_tasks_raise_so_the_runner_falls_back(self):
        with self.assertRaisesRegex(suno.SunoError, "upstream busy"):
            run(FakeAPIMart(outcome="failed"))

    def test_a_task_that_never_finishes_is_given_up_at_the_budget(self):
        with self.assertRaisesRegex(suno.SunoError, "after"):
            run(FakeAPIMart(outcome="never"), budget_s=-1)

    def test_cancel_stops_the_wait(self):
        with self.assertRaises(suno.Canceled):
            run(FakeAPIMart(polls_to_finish=99), cancel_check=lambda: True)

    def test_no_key_means_no_request(self):
        old = os.environ.pop("APIMART_KEY", None)
        try:
            fake = FakeAPIMart()
            with self.assertRaisesRegex(suno.SunoError, "APIMART_KEY"):
                suno.generate("x", "t", 20, 2, tempfile.mkdtemp(), print, transport=(fake.http, fake.download))
            self.assertEqual(fake.bodies, [])
        finally:
            if old is not None:
                os.environ["APIMART_KEY"] = old


if __name__ == "__main__":
    unittest.main()
