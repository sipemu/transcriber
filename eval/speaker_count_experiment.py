"""Tries choosing the speaker count by a von Mises-Fisher mixture with BIC, with and without a
calendar prior, on the sentences `export_embeddings` (src/eval.rs) writes to eval/data/emb.
Run: uv run --with numpy --with scipy python eval/speaker_count_experiment.py eval/data/emb

December 2026: worse than the pipeline (0 of 6 counts right against 5 of 6); the benchmark's
conversations are too clean to show where speaker assignment fails. Kept to rerun on harder data.
"""
import json, glob, sys, numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment
from scipy.special import ive

def log_cd(k, d):
    # log normalizer of the von Mises-Fisher density on the unit sphere in d dimensions
    v = d / 2 - 1
    return v * np.log(k) - (d / 2) * np.log(2 * np.pi) - (np.log(ive(v, k)) + k)

def score(X, z):
    d = X.shape[1]; K = z.max() + 1
    mus = []; total = 0.0
    for k in range(K):
        m = X[z == k].sum(0); r = np.linalg.norm(m); mus.append(m / r); total += r
    rbar = min(total / len(X), 0.999)
    kappa = rbar * (d - rbar ** 2) / (1 - rbar ** 2)          # Banerjee et al. approximation
    ll = len(X) * log_cd(kappa, d) + kappa * total
    p = K * (d - 1) + (K - 1) + 1
    return ll - 0.5 * p * np.log(len(X))                       # log evidence, BIC approximation

def accuracy(truth, z, w):
    t_ids = {t: i for i, t in enumerate(sorted(set(truth)))}
    M = np.zeros((len(t_ids), z.max() + 1))
    for t, zi, wi in zip(truth, z, w): M[t_ids[t], zi] += wi
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / w.sum()

print(f"{'conversation':12} {'true':>4} {'pipeline':>9} {'flat':>5} {'invited':>8}   accuracy: pipeline / flat / invited")
res = {'pipeline': [], 'flat': [], 'invited': []}; right = {'pipeline': 0, 'flat': 0, 'invited': 0}
for f in sorted(glob.glob(sys.argv[1] + '/*.json')):
    rows = [r for r in json.load(open(f)) if r['embedding'] and r['truth'] and r['pipeline'] is not None]
    X = np.array([r['embedding'] for r in rows]); X /= np.linalg.norm(X, axis=1, keepdims=True)
    truth = [r['truth'] for r in rows]; w = np.array([r['end'] - r['start'] for r in rows])
    n_true = len(set(truth)); pipe = np.array([r['pipeline'] for r in rows])
    Z = linkage(X, 'average', metric='cosine')
    cands = {K: fcluster(Z, K, 'maxclust') - 1 for K in range(1, 10)}
    ev = {K: score(X, z) for K, z in cands.items() if z.max() + 1 == K}
    flat = max(ev, key=ev.get)
    invited = max(ev, key=lambda K: ev[K] - 1.0 * abs(K - n_true))   # calendar prior, e per step away
    a = {'pipeline': accuracy(truth, pipe, w), 'flat': accuracy(truth, cands[flat], w), 'invited': accuracy(truth, cands[invited], w)}
    k = {'pipeline': pipe.max() + 1, 'flat': flat, 'invited': invited}
    for m in res: res[m].append(a[m]); right[m] += int(k[m] == n_true)
    name = f.split('/')[-1][:-5]
    print(f"{name:12} {n_true:>4} {k['pipeline']:>9} {flat:>5} {invited:>8}   {a['pipeline']:.3f} / {a['flat']:.3f} / {a['invited']:.3f}")
print(f"{'mean':12} {'':>4} {right['pipeline']:>7}/6 {right['flat']:>3}/6 {right['invited']:>6}/6   " + " / ".join(f"{np.mean(res[m]):.3f}" for m in res))
