"""
mini_ml.py - Small machine-learning toolbox written with NumPy + pandas only.

Why this file exists: on the student's laptop, compiled libraries such as
scikit-learn / SciPy are blocked by an organisation security policy, so the
three required models (Linear Regression, Random Forest, Gradient Boosting),
KMeans, the train/test split and the Kruskal-Wallis test are written here
from scratch. The train/test split and K-fold follow scikit-learn's logic, so
results are reproducible.
"""
import math
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- splitting
def train_test_indices(n, test_size=0.2, seed=42):
    n_test = int(np.ceil(test_size * n))
    perm = np.random.RandomState(seed).permutation(n)
    return perm[n_test:], perm[:n_test]            # train, test


def kfold_indices(n, k=5, seed=42):
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    sizes = np.full(k, n // k)
    sizes[: n % k] += 1
    start = 0
    for s in sizes:
        test = idx[start:start + s]
        train = np.concatenate([idx[:start], idx[start + s:]])
        yield train, test
        start += s


# ------------------------------------------------------------------ metrics
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def mae(y, p): return float(np.mean(np.abs(y - p)))
def r2(y, p): return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


# ------------------------------------------------------------ preprocessing
class Prep:
    """One-hot encode category columns, standardise numeric columns."""
    def __init__(self, cat_cols, num_cols):
        self.cat_cols, self.num_cols = list(cat_cols), list(num_cols)

    def fit(self, df):
        self.cats = {c: sorted(df[c].unique().tolist()) for c in self.cat_cols}
        self.mean = {c: float(df[c].mean()) for c in self.num_cols}
        self.std = {c: float(df[c].std(ddof=0)) or 1.0 for c in self.num_cols}
        return self

    def transform(self, df):
        parts = [(df[c].to_numpy(dtype=object)[:, None] == np.array(self.cats[c], dtype=object)[None, :]).astype(float) for c in self.cat_cols]
        parts += [((df[c].to_numpy(dtype=float) - self.mean[c]) / self.std[c])[:, None] for c in self.num_cols]
        return np.hstack(parts)

    def names(self):
        return [f"{c}={v}" for c in self.cat_cols for v in self.cats[c]] + self.num_cols


# ------------------------------------------------------- Linear Regression
class LinearReg:
    def fit(self, X, y):
        self.xm, self.ym = X.mean(0), y.mean()
        self.coef = np.linalg.lstsq(X - self.xm, y - self.ym, rcond=None)[0]
        return self

    def predict(self, X):
        return (X - self.xm) @ self.coef + self.ym


# ---------------------------------------------------------- Decision tree
def make_candidates(X, max_thr=16):
    """All (feature, threshold) split options, and a 0/1 matrix saying which rows go left."""
    feats, thrs = [], []
    for j in range(X.shape[1]):
        u = np.unique(X[:, j])
        if len(u) < 2:
            continue
        t = (u[:-1] + u[1:]) / 2 if len(u) <= max_thr + 1 else \
            np.unique(np.quantile(X[:, j], np.linspace(0, 1, max_thr + 2)[1:-1]))
        feats += [j] * len(t); thrs += list(t)
    feats, thrs = np.array(feats), np.array(thrs)
    B = (X[:, feats] <= thrs[None, :]).astype(np.float32)
    return feats, thrs, B


class RegTree:
    def __init__(self, max_depth=6, min_leaf=10):
        self.max_depth, self.min_leaf = max_depth, min_leaf

    def fit(self, y, cand, idx):
        self.feats, self.thrs, self.B = cand
        self.y = y
        self.value, self.f, self.t, self.l, self.r = [], [], [], [], []
        self._build(idx, 0)
        self.value, self.f, self.t = np.array(self.value), np.array(self.f), np.array(self.t)
        self.l, self.r = np.array(self.l), np.array(self.r)
        del self.B, self.y
        return self

    def _build(self, idx, depth):
        node = len(self.value)
        ys = self.y[idx]
        self.value.append(float(ys.mean())); self.f.append(-1); self.t.append(0.0); self.l.append(-1); self.r.append(-1)
        n = len(idx)
        if depth >= self.max_depth or n < 2 * self.min_leaf:
            return node
        Bm = self.B[idx]
        cl = Bm.sum(0).astype(float)
        sl = ys @ Bm
        cr, S = n - cl, ys.sum()
        valid = (cl >= self.min_leaf) & (cr >= self.min_leaf)
        if not valid.any():
            return node
        score = np.where(valid, sl ** 2 / np.maximum(cl, 1) + (S - sl) ** 2 / np.maximum(cr, 1), -np.inf)
        k = int(score.argmax())
        if score[k] - S ** 2 / n <= 1e-9:
            return node
        go_left = Bm[:, k] > 0
        self.f[node], self.t[node] = int(self.feats[k]), float(self.thrs[k])
        self.l[node] = self._build(idx[go_left], depth + 1)
        self.r[node] = self._build(idx[~go_left], depth + 1)
        return node

    def predict(self, X):
        out = np.zeros(len(X))
        stack = [(0, np.arange(len(X)))]
        while stack:
            node, idx = stack.pop()
            if self.f[node] == -1 or len(idx) == 0:
                out[idx] = self.value[node]; continue
            left = X[idx, self.f[node]] <= self.t[node]
            stack.append((self.l[node], idx[left])); stack.append((self.r[node], idx[~left]))
        return out


class RandomForest:
    def __init__(self, n_estimators=60, max_depth=8, min_leaf=10, seed=42):
        self.n, self.max_depth, self.min_leaf, self.seed = n_estimators, max_depth, min_leaf, seed

    def fit(self, X, y):
        rng, cand = np.random.RandomState(self.seed), make_candidates(X)
        self.trees = [RegTree(self.max_depth, self.min_leaf).fit(y, cand, rng.randint(0, len(X), len(X)))
                      for _ in range(self.n)]
        return self

    def predict(self, X):
        return np.mean([t.predict(X) for t in self.trees], axis=0)


class GradientBoosting:
    def __init__(self, n_estimators=100, max_depth=3, learning_rate=0.1, min_leaf=5):
        self.n, self.max_depth, self.lr, self.min_leaf = n_estimators, max_depth, learning_rate, min_leaf

    def fit(self, X, y):
        cand, idx = make_candidates(X), np.arange(len(X))
        self.start = float(y.mean()); pred = np.full(len(y), self.start); self.trees = []
        for _ in range(self.n):
            tree = RegTree(self.max_depth, self.min_leaf).fit(y - pred, cand, idx)
            pred += self.lr * tree.predict(X)
            self.trees.append(tree)
        return self

    def predict(self, X):
        return self.start + self.lr * np.sum([t.predict(X) for t in self.trees], axis=0)


# ------------------------------------------------------------------ KMeans
def kmeans(X, k=3, n_init=10, seed=42):
    rng, best = np.random.RandomState(seed), None
    for _ in range(n_init):
        centres = [X[rng.randint(len(X))]]
        for _ in range(k - 1):
            d2 = np.min([((X - c) ** 2).sum(1) for c in centres], axis=0)
            centres.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        C = np.array(centres)
        for _ in range(300):
            labels = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
            newC = np.array([X[labels == j].mean(0) if (labels == j).any() else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        labels = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        inertia = float(((X - C[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, labels)
    return best[1]


# ---------------------------------------------------------- Kruskal-Wallis
def _chi2_sf(x, dof):
    """P(chi-square > x) using the regularised upper incomplete gamma function."""
    a, x = dof / 2.0, x / 2.0
    if x <= 0:
        return 1.0
    lg = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        term = s = 1.0 / a; n = a
        for _ in range(2000):
            n += 1; term *= x / n; s += term
            if abs(term) < abs(s) * 1e-15: break
        return 1 - s * math.exp(lg)
    b = x + 1 - a; c = 1e300; d = 1 / b; h = d
    for i in range(1, 2000):
        an = -i * (i - a); b += 2
        d = an * d + b; d = d if abs(d) > 1e-300 else 1e-300
        c = b + an / c; c = c if abs(c) > 1e-300 else 1e-300
        d = 1 / d; delta = d * c; h *= delta
        if abs(delta - 1) < 1e-15: break
    return math.exp(lg) * h


def kruskal(groups):
    """Kruskal-Wallis H test (with tie correction). Returns (H, p-value)."""
    allv = np.concatenate(groups)
    ranks = pd.Series(allv).rank(method="average").values
    N, start, term = len(allv), 0, 0.0
    for g in groups:
        term += ranks[start:start + len(g)].sum() ** 2 / len(g); start += len(g)
    H = 12 / (N * (N + 1)) * term - 3 * (N + 1)
    _, counts = np.unique(allv, return_counts=True)
    H /= 1 - (counts ** 3 - counts).sum() / (N ** 3 - N)
    return float(H), _chi2_sf(H, len(groups) - 1)
