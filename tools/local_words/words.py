"""How Singlish words are really said, and whether a recording says them that way.

A speech-to-text check passes "pah-say" as "paiseh": it fixes the word for you.
This reads the sounds instead (wav2vec2 with an IPA alphabet) and lays each
word's expected sounds over them. The cost of a sound is how much less likely
it was than whatever was heard at that moment, so the dear one is the wrong one.
"""
import re
import numpy as np

SOUNDS = {
    "P": "p pʰ", "B": "b bʰ p", "T": "t tʰ d t̪", "D": "d t", "K": "k kʰ ɡ q", "G": "ɡ k",
    "S": "s s̪ ɕ", "SH": "ʃ ʂ ɕ s", "CH": "tʃ tʃʰ tɕ tɕh ts tS", "J": "dʒ dʑ tɕ dZ ɟ tʃ",
    "M": "m", "N": "n ŋ", "NG": "ŋ n", "L": "l ɫ", "W": "w ʋ", "H": "h ħ x",
    "A": "a ɑ ɐ ʌ æ aa ɑɜ aɜ ä", "AI": "aɪ ai aiɜ ɑɪ æi ɐɪ", "AU": "aʊ au ɑu ɑuɜ aɜʊ oʊ",
    "E": "eɪ e ɛ ei eiɜ ɛɪ e: e̞ eə", "I": "i ɪ iɜ i:", "IY": "i ɪ iɜ i: j ʲ", "O": "o ɔ oʊ ou ouɜ oɜ o: ɒ o̞", "U": "u ʊ uɜ u: ʉ",
    "@": "ə ɐ ɜ ʌ ɛ əɜ e",
}
# A sound ending in "?" is often swallowed and never counted as wrong.
WORDS = {
    "paiseh": "P AI S E", "alamak": "A L A M A K?", "kiasu": "K IY A S U", "kiasi": "K IY A S I", "shiok": "SH IY O K?",
    "jialat": "J IY A L A T?", "lepak": "L @ P A K?", "makan": "M A K A N", "kaypoh": "K E P O",
    "sian": "S IY @ N", "siao": "S IY AU", "bojio": "B O J IY O", "jio": "J IY O", "liao": "L IY AU", "kopi": "K O P I",
    "walao": "W A L AU", "aiyo": "AI O", "aiyah": "AI A", "sabo": "S A B O", "atas": "A T A S", "lobang": "L O B A NG",
    "angmoh": "A NG M O", "boleh": "B O L E", "kena": "K @ N A", "cheem": "CH I M", "gahmen": "G A M @ N", "tahan": "T A H A N",
}
LIMIT = 2.0         # a sound dearer than this was not said (README: how it was set)
FRAME_S = 0.02


def bare(token):
    return re.sub(r"[0-9ːˑ.]", "", token)


class Reader:
    """vocab: token -> column of the logits; logp: frames x tokens, natural log."""

    def __init__(self, vocab):
        self.vocab, self.names = vocab, {i: t for t, i in vocab.items()}
        self.blank = vocab["<pad>"]
        self.columns = {k: [i for t, i in vocab.items() if bare(t) in set(v.split())] for k, v in SOUNDS.items()}

    def heard(self, logp, a=0, b=None):
        out, last = [], None
        for k in logp[a:b].argmax(-1):
            if k != last and not self.names[int(k)].startswith("<"):
                out.append(self.names[int(k)])
            last = k
        return " ".join(out)

    def find(self, logp, word, around=None):
        """Best place for the word, with what each sound cost. around: (from_s, to_s)."""
        spec = WORDS[word].split()
        full = [s.rstrip("?") for s in spec]
        short = [s for s in spec if not s.endswith("?")]
        found = [r for r in (self._place(logp, list(p), around) for p in {tuple(full), tuple(short)}) if r]
        return min(found, key=lambda r: r["total"] / len(r["sounds"])) if found else None

    def _place(self, logp, sounds, around, longest_s=1.3):
        """Each sound takes one frame, in order. What lies between has to be silence or one of its neighbours."""
        lo, hi = (0, len(logp)) if not around else (max(0, int(around[0] / FRAME_S)), min(len(logp), int(around[1] / FRAME_S)))
        p = logp[lo:hi]
        n, m = len(p), len(sounds)
        if n < m:
            return None
        top = p.max(-1)
        cost = np.stack([top - np.logaddexp.reduce(p[:, self.columns[s]], axis=1) for s in sounds]).clip(0)
        gap = (top - p[:, self.blank]).clip(0)
        f, back = cost[0].copy(), []
        for i in range(1, m):
            between = np.concatenate([[0], np.cumsum(np.minimum(np.minimum(gap, cost[i - 1]), cost[i]))])
            g, came = np.full(n, np.inf), np.zeros(n, int)
            best, at = np.inf, 0
            for t in range(1, n):
                v = f[t - 1] - between[t]          # leave from t-1, pay for t..now-1
                if v < best:
                    best, at = v, t - 1
                g[t], came[t] = best + between[t] + cost[i, t], at
            f = g
            back.append(came)
        order = np.argsort(f)
        for end in order[:200]:
            if not np.isfinite(f[end]):
                break
            frames = [int(end)]
            for came in reversed(back):
                frames.insert(0, int(came[frames[0]]))
            if (frames[-1] - frames[0]) * FRAME_S <= longest_s:
                own = [float(cost[i, t]) for i, t in enumerate(frames)]
                extra = [float(np.minimum(np.minimum(gap, cost[i]), cost[i + 1])[frames[i] + 1:frames[i + 1]].sum()) for i in range(m - 1)]
                a, b = lo + frames[0], lo + frames[-1]
                return {"sounds": sounds, "costs": own, "extra": extra, "total": float(f[end]), "start_s": round(a * FRAME_S, 2), "end_s": round((b + 1) * FRAME_S, 2),
                        "heard": self.heard(logp, max(0, a - 2), b + 4)}
        return None

    def judge(self, logp, word, around=None):
        r = self.find(logp, word, around)
        if not r:
            return {"word": word, "ok": False, "why": "not heard"}
        worst = max(range(len(r["costs"])), key=lambda i: r["costs"][i])
        r["worst"] = round(max(max(r["costs"]), max(r["extra"], default=0)), 2)
        if sum(c > LIMIT for c in r["costs"]) >= 2 and r["total"] / len(r["costs"]) > LIMIT:
            return {"word": word, "ok": False, "why": "not heard in this clip"}
        ok = r["worst"] <= LIMIT
        why = None if ok else (f'the "{r["sounds"][worst]}" sound was not said' if r["costs"][worst] > LIMIT else "an extra sound was said inside it")
        return {"word": word, "ok": ok, "why": why, "heard": r["heard"], "expected": " ".join(r["sounds"]), "start_s": r["start_s"], "end_s": r["end_s"], "worst": r["worst"], "costs": [round(c, 2) for c in r["costs"]], "total": round(r["total"], 2)}
