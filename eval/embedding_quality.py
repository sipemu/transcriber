"""Compares speaker embedding models on exported sentences: the pipeline's speech-time
accuracy and speaker count, and the oracle accuracy of giving each sentence the true speaker whose
mean voice (without that sentence) is closest, which bounds what clustering can reach.
    uv run --with numpy --with scipy python eval/embedding_quality.py <emb dir>...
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

for d in sys.argv[1:]:
    pipe, oracle, right = [], [], 0
    files = sorted(glob.glob(d + "/*.json"))
    for f in files:
        rows = [r for r in json.load(open(f)) if r["embedding"] and r["truth"] and r["pipeline"] is not None]
        X = np.array([r["embedding"] for r in rows]); X /= np.linalg.norm(X, axis=1, keepdims=True)
        w = np.array([r["end"] - r["start"] for r in rows]); truth = np.array([r["truth"] for r in rows])
        z = np.array([r["pipeline"] for r in rows])
        pipe.append(accuracy(list(truth), z, w)); right += int(len(np.unique(z)) == len(set(truth)))
        names = sorted(set(truth)); S = {n: (X[truth == n] * w[truth == n, None]).sum(0) for n in names}
        hit = 0.0
        for i in range(len(X)):
            best = max(names, key=lambda n: X[i] @ ((S[n] - (X[i] * w[i] if truth[i] == n else 0)) / 1.0) / np.linalg.norm(S[n] - (X[i] * w[i] if truth[i] == n else 0)))
            hit += w[i] * (best == truth[i])
        oracle.append(hit / w.sum())
    print(f"{d.split('/')[-1]:45} pipeline {np.mean(pipe):.3f}  count {right}/{len(files)}  oracle {np.mean(oracle):.3f}")
