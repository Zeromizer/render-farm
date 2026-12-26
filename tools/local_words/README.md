# Local words

Checks whether Singlish words are said the way people here say them, and repairs one in a copied voice. Called by Aimotion Render's `check_local_words` and `fix_local_word` (`lib/voice/local-words.ts` pins the commit).

Speech-to-text cannot do this: it wrote "paiseh" for a voice that said "pah-say". This reads the sounds instead (`wav2vec2-lv-60-espeak-cv-ft`, CPU).

- `words.py`: each word's sounds, and how a recording is scored against them. Add a word here **and** in the site's `lib/voice/singlish.ts`.
- `local_words.py`: the job. `python local_words.py --request-b64 ... --out farm_out/result.json`

**The limit (2.0).** Set on 26 Dec 2026 from 114 stock-voice samples of 14 words, spelled right and wrong, plus the real "paiseh" that a listener rejected (2.46 on the clip, 2.58 and 3.21 on its copies; the repaired one scores 0). Correct samples nearly all score under 0.5. It leans towards a false alarm, which costs a listen; a miss reaches the client.

**What it can't hear.** "Chope" and "chop" read the same, so that word is not in the list. It says nothing about tone, stress or whether the line is funny.
