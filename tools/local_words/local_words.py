"""Check, or repair, how Singlish words are said in short clips. Runs on the farm (CPU is enough).

  local_words.py --request-b64 <json> --out farm_out/result.json

check: {"mode":"check","clips":[{"id","url","words":["paiseh"],"around":[from_s,to_s]?}]}
fix:   {"mode":"fix","voice":{"url"},"word","around"?,"candidates":[{"id","url"}]}
       voice: the person's swapped track, dry, as long as the clip. candidates: a short
       line in the same voice with the word in it, spelled several ways. The best-said
       one replaces the word; its start is laid on the old start so the lips keep up.

Writes one JSON file. A fix that worked carries the whole track in wav_b64, same length as the voice.
"""
import argparse
import base64
import json
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from words import LIMIT, Reader, WORDS

MODEL, REVISION = "facebook/wav2vec2-lv-60-espeak-cv-ft", "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
RATE = 16000
OUT_RATE = 48000


def audio(path, rate):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-400:])
    return np.frombuffer(r.stdout, np.float32).copy()


def fetch(url, to):
    if not url.startswith(("https://", "file:///")):
        raise ValueError("only https links are opened")
    with urllib.request.urlopen(url, timeout=60) as r, open(to, "wb") as f:
        f.write(r.read())
    return to


class Ear:
    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        self.torch = torch
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL, revision=REVISION).eval()
        self.features = Wav2Vec2FeatureExtractor.from_pretrained(MODEL, revision=REVISION)
        self.reader = Reader(json.load(open(hf_hub_download(MODEL, "vocab.json", revision=REVISION), encoding="utf-8")))

    def listen(self, x):
        with self.torch.no_grad():
            return self.model(self.features(x, sampling_rate=RATE, return_tensors="pt").input_values).logits[0].log_softmax(-1).numpy()


def loudness(x, w=.006, rate=OUT_RATE):
    n = int(w * rate)
    return np.sqrt(np.convolve(x ** 2, np.ones(n) / n, "same"))


def splice(voice, old, line, new, rate=OUT_RATE):
    """The word from `line` put into `voice` with its first sound where the old one was.

    Both cuts are made where the recordings are quietest, so neither can be heard.
    """
    shift = int((new["start_s"] - old["start_s"]) * rate)
    ev, el = loudness(voice), loudness(line)
    core = lambda x, r: float(np.sqrt(np.mean(x[int(r["start_s"] * rate):int(r["end_s"] * rate)] ** 2)) + 1e-9)
    gain = min(3.0, max(1 / 3, core(voice, old) / core(line, new)))
    at = np.arange(max(0, -shift, int((old["start_s"] - .10) * rate)), int(old["start_s"] * rate) + 1)
    if not len(at):
        return None, "the word starts too close to the edge of the take"
    a = int(at[(ev[at] + gain * el[at + shift]).argmin()])
    tail = lambda e, t: (lambda i, j: i + int(e[i:j].argmin()))(int(t * rate), max(int(t * rate) + 1, min(len(e), int((t + .24) * rate))))
    b_old = tail(ev, old["end_s"]) if int(old["end_s"] * rate) < len(ev) else len(ev)
    b_new = (tail(el, new["end_s"]) if int(new["end_s"] * rate) < len(el) else len(el)) - shift
    speaking = np.flatnonzero(ev[b_old:] > .25 * core(voice, old))
    if len(speaking) and b_new > b_old + speaking[0]:
        return None, "the new word is longer than the gap before the next one"
    word = line[a + shift:b_new + shift].copy() * gain
    word = word[:len(voice) - a]
    f = min(int(.008 * rate), len(word) // 4)
    word[:f] *= np.linspace(0, 1, f)
    word[-f:] *= np.linspace(1, 0, f)
    out = voice.copy()
    out[a:max(b_old, a + len(word))] = 0
    out[max(0, a):a + f] = voice[a:a + f] * np.linspace(1, 0, f)
    out[a:a + len(word)] += word
    return out, None


def check(ear, req, tmp):
    clips = []
    for i, c in enumerate(req["clips"]):
        try:
            logp = ear.listen(audio(fetch(c["url"], tmp / f"c{i}"), RATE))
            clips.append({"id": c["id"], "words": [ear.reader.judge(logp, w, c.get("around")) if w in WORDS else {"word": w, "ok": None, "why": "not in the word list"} for w in c["words"]]})
        except Exception as e:  # one unreadable clip must not lose the others
            clips.append({"id": c["id"], "error": str(e)[:300]})
        print(f"clip {i + 1}/{len(req['clips'])}", flush=True)
    return {"mode": "check", "clips": clips}


def fix(ear, req, tmp):
    word = req["word"]
    path = fetch(req["voice"]["url"], tmp / "voice")
    old = ear.reader.judge(ear.listen(audio(path, RATE)), word, req.get("around"))
    if "start_s" not in old:
        return {"mode": "fix", "ok": False, "why": "the word was not found in this take", "before": old}
    voice, tried = audio(path, OUT_RATE), []
    for i, c in enumerate(req["candidates"]):
        try:
            p = fetch(c["url"], tmp / f"t{i}")
            tried.append({**ear.reader.judge(ear.listen(audio(p, RATE)), word), "id": c["id"], "path": p})
        except Exception as e:
            print("candidate", c["id"], str(e)[:200], flush=True)
    length = old["end_s"] - old["start_s"]
    good = sorted((t for t in tried if t["ok"]), key=lambda t: t["worst"] + 6 * abs(t["end_s"] - t["start_s"] - length))
    why = "none of the spoken versions had every sound right"
    import soundfile as sf
    for t in good:
        fixed, problem = splice(voice, old, audio(t["path"], OUT_RATE), t)
        if fixed is None:
            why = problem
            continue
        sf.write(tmp / "try.wav", fixed, OUT_RATE)
        after = ear.reader.judge(ear.listen(audio(tmp / "try.wav", RATE)), word, [max(0, old["start_s"] - .5), old["end_s"] + .8])
        if after["ok"] and abs(after["start_s"] - old["start_s"]) <= .08:
            sf.write(tmp / "voice.wav", np.clip(fixed, -1, 1), OUT_RATE, subtype="PCM_16")
            return {"mode": "fix", "ok": True, "used": t["id"], "before": old, "after": after, "wav_b64": base64.b64encode((tmp / "voice.wav").read_bytes()).decode()}
        why = "the repaired word did not read as right in place"
    return {"mode": "fix", "ok": False, "why": why, "before": old, "tried": [{k: t.get(k) for k in ("id", "ok", "heard", "why")} for t in tried]}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--request-b64", required=True)
    a.add_argument("--out", default="farm_out/result.json")
    a = a.parse_args()
    req = json.loads(base64.b64decode(a.request_b64))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="local_words_"))
    ear = Ear()
    print("listening", flush=True)
    result = check(ear, req, tmp) if req["mode"] == "check" else fix(ear, req, tmp)
    result["limit"] = LIMIT
    out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
