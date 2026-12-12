"""Builds German test conversations of known speaker count from VoxPopuli (CC0).

Utterances of N speakers from the German test split are interleaved with short pauses, as
in a conversation, and written as 16 kHz WAV files. Run with:

    uv run --with pyarrow --with numpy --with soundfile eval/voxpopuli_meetings.py <parquet> <out dir>

Each file is named `de-<n>sp-<i>.wav`, n being the number of speakers, with the reference beside
it in `de-<n>sp-<i>.json`: each utterance's start and end in seconds, speaker and text, for the
benchmark (the ignored test `benchmark` in `src/eval.rs`).
"""
import io
import json
import random
import sys
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

RATE = 16_000
COUNTS = [2, 3, 4, 5, 6, 4]
MINUTES = 8

parquet, out = sys.argv[1], sys.argv[2]
table = pq.read_table(parquet, columns=["audio", "speaker_id", "raw_text"]).to_pylist()
by_speaker = defaultdict(list)
for row in table:
    by_speaker[row["speaker_id"]].append((row["audio"]["bytes"], row["raw_text"]))
# Speakers with enough speech to talk for a while.
speakers = [s for s, u in by_speaker.items() if len(u) >= 12]
rng = random.Random(7)
print(f"{len(speakers)} speakers with at least 12 utterances")

for i, count in enumerate(COUNTS):
    chosen = rng.sample(speakers, count)
    queues = {s: rng.sample(by_speaker[s], len(by_speaker[s])) for s in chosen}
    # Some talk more than others, as in meetings.
    weights = [rng.uniform(0.4, 2.0) for _ in chosen]
    pieces, length, last, reference = [], 0, None, []
    while length < MINUTES * 60 * RATE and any(queues.values()):
        speaker = rng.choices(chosen, weights)[0]
        if not queues[speaker] or (speaker == last and rng.random() < 0.7):
            continue
        data, text = queues[speaker].pop()
        audio, rate = sf.read(io.BytesIO(data), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != RATE:
            audio = np.interp(np.arange(0, len(audio), rate / RATE), np.arange(len(audio)), audio).astype("float32")
        start = length / RATE
        reference.append({"start": round(start, 3), "end": round(start + len(audio) / RATE, 3), "speaker": speaker, "text": text})
        pause = np.zeros(int(rng.uniform(0.3, 1.2) * RATE), dtype="float32")
        pieces += [audio / max(1e-3, np.abs(audio).max()) * 0.5, pause]
        length += len(audio) + len(pause)
        last = speaker
    path = f"{out}/de-{count}sp-{i}.wav"
    sf.write(path, np.concatenate(pieces), RATE)
    with open(path.replace(".wav", ".json"), "w") as f:
        json.dump(reference, f, ensure_ascii=False, indent=1)
    print(path, round(length / RATE / 60, 1), "min")
