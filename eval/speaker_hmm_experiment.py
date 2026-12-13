"""Tries smoothing the pipeline's speaker assignment over time with an HMM: the pipeline's
speakers are the states, a sentence's calibrated similarity to each speaker's mean voice the
emission (the slope fitted with credentia, src/speakers.rs), and a speaker keeps talking from one
sentence to the next with probability STAY. Viterbi gives the most probable sequence.
    uv run --with numpy --with scipy python eval/speaker_hmm_experiment.py eval/data/ami/emb
"""
import glob, json, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

def accuracy(truth, z, w):
    ids = {t: i for i, t in enumerate(sorted(set(truth)))}
    M = np.zeros((len(ids), z.max() + 1))
    for t, zi, wi in zip(truth, z, w): M[ids[t], zi] += wi
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / w.sum()

def viterbi(logp, stay):
    n, K = logp.shape
    move = np.log((1 - stay) / max(K - 1, 1))
    T = np.full((K, K), move); np.fill_diagonal(T, np.log(stay))
    score = logp[0].copy(); back = np.zeros((n, K), int)
    for t in range(1, n):
        cand = score[:, None] + T
        back[t] = cand.argmax(0); score = cand.max(0) + logp[t]
    z = np.zeros(n, int); z[-1] = score.argmax()
    for t in range(n - 1, 0, -1): z[t - 1] = back[t, z[t]]
    return z

stays = [0.5, 0.7, 0.8, 0.9]
print("meeting   pipeline  " + "  ".join(f"stay {s}" for s in stays))
means = np.zeros(len(stays) + 1)
files = sorted(glob.glob(sys.argv[1] + "/*.json"))
for f in files:
    rows = [r for r in json.load(open(f)) if r["embedding"] and r["truth"] and r["pipeline"] is not None]
    X = np.array([r["embedding"] for r in rows]); X /= np.linalg.norm(X, axis=1, keepdims=True)
    w = np.array([r["end"] - r["start"] for r in rows]); truth = [r["truth"] for r in rows]
    pipe = np.array([r["pipeline"] for r in rows]); K = pipe.max() + 1
    C = np.array([(X[pipe == k] * w[pipe == k, None]).sum(0) for k in range(K)])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    slope = 27.34 - 3.93 * np.log(np.maximum(w, 0.5))
    logits = (X @ C.T) * slope[:, None]
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    accs = [accuracy(truth, pipe, w)] + [accuracy(truth, viterbi(logp, s), w) for s in stays]
    means += accs
    print(f.split("/")[-1][:-5].ljust(9), "  ".join(f"{a:8.3f}" for a in accs))
print("mean     ", "  ".join(f"{a:8.3f}" for a in means / len(files)))
