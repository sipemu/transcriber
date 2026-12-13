"""Tries clustering the sentences' voice embeddings directly instead of starting from
sherpa-onnx's clusters: agglomerative (average linkage, cosine) with a threshold, and spectral
clustering choosing the count by the eigengap (after NME-SC, Park et al. 2019). Only sentences of
at least MIN seconds form clusters; shorter ones join the nearest. Clusters under 2 % of the
speech are folded in. Prints mean speech-time accuracy and how often the count is right.
    uv run --with numpy --with scipy --with scikit-learn python eval/speaker_cluster_experiment.py eval/data/ami/dev-emb
"""
import glob, json, sys
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

def accuracy(truth, z, w):
    ids = {t: i for i, t in enumerate(sorted(set(truth)))}
    M = np.zeros((len(ids), z.max() + 1))
    for t, zi, wi in zip(truth, z, w): M[ids[t], zi] += wi
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / w.sum()

def finish(X, w, long, labels):
    """Labels of the long sentences to all: centroids, small clusters folded, nearest centroid."""
    z = np.full(len(X), -1); z[long] = labels
    for _ in range(2):
        ks = [k for k in np.unique(z[z >= 0]) if w[z == k].sum() >= 0.02 * w.sum()]
        C = np.array([(X[z == k] * w[z == k, None]).sum(0) for k in ks]); C /= np.linalg.norm(C, axis=1, keepdims=True)
        z = (X @ C.T).argmax(1)
    return z

def merge_similar(X, w, z, threshold=0.70):
    """The app's merging: the most similar pair of clusters while at least `threshold` alike."""
    while True:
        ks = np.unique(z)
        if len(ks) < 2: return z
        C = np.array([(X[z == k] * w[z == k, None]).sum(0) for k in ks]); C /= np.linalg.norm(C, axis=1, keepdims=True)
        S = C @ C.T; np.fill_diagonal(S, -1); a, b = np.unravel_index(S.argmax(), S.shape)
        if S[a, b] < threshold: return z
        z = np.where(z == ks[b], ks[a], z)

def agglomerative(X, threshold):
    return fcluster(linkage(X, "average", metric="cosine"), threshold, "distance") - 1

def spectral(X, kmax=8):
    S = X @ X.T; n = len(S); best = None
    for p in range(2, max(3, n // 4), max(1, n // 40)):
        A = np.zeros_like(S)
        idx = np.argsort(-S, axis=1)[:, :p]
        for i in range(n): A[i, idx[i]] = S[i, idx[i]]
        A = (A + A.T) / 2; np.fill_diagonal(A, 0)
        L = np.diag(A.sum(1)) - A
        ev = np.sort(np.linalg.eigvalsh(L))[: kmax + 1]
        gaps = np.diff(ev); k = int(gaps[1:].argmax()) + 2      # at least two speakers
        ratio = p / n / (gaps.max() + 1e-10)
        if best is None or ratio < best[0]: best = (ratio, p, k, A)
    _, p, k, A = best
    L = np.diag(A.sum(1)) - A
    vals, vecs = np.linalg.eigh(L)
    return KMeans(k, n_init=10, random_state=0).fit_predict(vecs[:, :k])

methods = {"pipeline": None}
for t in [0.3, 0.4, 0.5, 0.6]: methods[f"agglo {t}"] = ("agglo", t)
methods["spectral"] = ("spectral", None)
methods["spectral+merge"] = ("spectral+merge", None)
MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
acc = {m: [] for m in methods}; right = {m: 0 for m in methods}
files = sorted(glob.glob(sys.argv[1] + "/*.json"))
for f in files:
    rows = [r for r in json.load(open(f)) if r["embedding"] and r["truth"] and r["pipeline"] is not None]
    X = np.array([r["embedding"] for r in rows]); X /= np.linalg.norm(X, axis=1, keepdims=True)
    w = np.array([r["end"] - r["start"] for r in rows]); truth = [r["truth"] for r in rows]
    n_true = len({t for t, wi in zip(truth, w)}); long = w >= MIN
    for m, how in methods.items():
        if how is None: z = np.array([r["pipeline"] for r in rows])
        elif how[0] == "agglo": z = finish(X, w, long, agglomerative(X[long], how[1]))
        elif how[0] == "spectral": z = finish(X, w, long, spectral(X[long]))
        else: z = merge_similar(X, w, finish(X, w, long, spectral(X[long])))
        acc[m].append(accuracy(truth, z, w)); right[m] += int(len(np.unique(z)) == n_true)
print(f"{len(files)} meetings, sentences >= {MIN} s cluster")
for m in methods: print(f"{m:12} accuracy {np.mean(acc[m]):.3f}  count right {right[m]}/{len(files)}")
