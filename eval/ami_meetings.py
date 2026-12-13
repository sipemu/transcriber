"""Writes AMI meetings (single distant microphone, CC BY 4.0) from the parquet files of
diarizers-community/ami as 16 kHz WAV files with a reference of who speaks when, for the
benchmark: real meetings of four people, with a room microphone, interruptions and overlap.
Only the first MINUTES of each meeting are kept, to keep the benchmark's time in bounds.
    uv run --with pyarrow --with numpy --with soundfile eval/ami_meetings.py <parquet> <out dir>
"""
import io
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

RATE = 16_000
MINUTES = 15

parquet, out = sys.argv[1], sys.argv[2]
prefix = sys.argv[3] if len(sys.argv) > 3 else "ami"
for i, row in enumerate(pq.read_table(parquet).to_pylist()):
    audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != RATE:
        audio = np.interp(np.arange(0, len(audio), rate / RATE), np.arange(len(audio)), audio).astype("float32")
    end = MINUTES * 60
    audio = audio[: end * RATE]
    reference = [
        {"start": round(s, 3), "end": round(min(e, end), 3), "speaker": sp, "text": ""}
        for s, e, sp in zip(row["timestamps_start"], row["timestamps_end"], row["speakers"])
        if s < end
    ]
    reference.sort(key=lambda u: u["start"])
    name = f"{out}/{prefix}-{i}"
    sf.write(name + ".wav", audio, RATE)
    with open(name + ".json", "w") as f:
        json.dump(reference, f, indent=1)
    print(name, round(len(audio) / RATE / 60, 1), "min,", len({u["speaker"] for u in reference}), "speakers")
