import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def candidates(query, index, labels, classes):
    labels = np.asarray(labels)
    scores = np.asarray(query) @ np.asarray(index).T
    groups = [np.flatnonzero(labels == c) for c in range(classes)]
    if len(labels) != scores.shape[1] or sum(map(len, groups)) != len(labels):
        raise ValueError("Invalid index labels")
    if min(map(len, groups)) < 5:
        raise ValueError("Each class needs at least five items")
    ids = np.stack(
        [g[np.argsort(-scores[:, g], axis=1, kind="stable")[:, :5]] for g in groups],
        axis=1,
    )
    cosine = np.take_along_axis(scores, ids[:, :, 0], axis=1)
    nearest = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    return cosine, ids, labels[nearest]


def features(prob, cosine):
    prob = np.asarray(prob, dtype=float)
    cosine = np.asarray(cosine, dtype=float)
    if prob.ndim != 2 or prob.shape != cosine.shape or prob.shape[1] < 2:
        raise ValueError("Expected two matching matrices with at least two classes")
    if not (np.isfinite(prob).all() and np.isfinite(cosine).all() and (prob > 0).all()):
        raise ValueError("Use positive probabilities and finite scores")
    return np.stack(
        (np.rint(np.log(prob) * 1000) / 1000, np.rint(cosine * 10000) / 700), axis=2
    )


def alternatives(scores, primary):
    rows = np.arange(len(scores))
    margins = np.round(scores - scores[rows, primary, None], 8)
    margins[rows, primary] = -np.inf
    n = min(4, scores.shape[1] - 1)
    classes = np.argsort(-margins, axis=1, kind="stable")[:, :n]
    return classes, np.take_along_axis(margins, classes, axis=1)


def fit(prob, cosine, primary, truth, nearest):
    x = features(prob, cosine)
    weights = learn(x, truth)
    return weights, threshold(x @ weights, primary, truth, nearest, 4)


def learn(x, truth):
    truth = np.asarray(truth)
    rows = np.arange(len(x))

    def loss(w):
        s = x @ w
        g = softmax(s, axis=1)
        g[rows, truth] -= 1
        value = (logsumexp(s, axis=1) - s[rows, truth]).sum() + 0.5 * w @ w
        return value, np.einsum("ij,ijk->k", g, x) + w

    result = minimize(
        loss,
        [1.0, 1.0],
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, None)] * 2,
        options={"ftol": 1e-13},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return np.round(result.x, 6)


def threshold(scores, primary, truth, nearest, limit):
    truth = np.asarray(truth)
    classes, margins = alternatives(scores, primary)
    classes, margins = classes[:, :limit], margins[:, :limit]
    correct = truth == primary
    gain = (classes == truth[:, None]).astype(int)
    order = np.argsort(-margins.ravel(), kind="stable")
    values = margins.ravel()[order]
    end = np.r_[np.flatnonzero(np.diff(values)), len(values) - 1]
    hits = correct.sum() + np.r_[0, gain.ravel()[order].cumsum()[end]]
    change = (gain - correct[:, None]).ravel()[order]
    matches = 5 * correct.sum() + np.r_[0, change.cumsum()[end]]
    feasible = matches >= (nearest == truth[:, None]).sum()
    keys = (
        (-matches, -hits, -feasible.astype(int))
        if feasible.any()
        else (-hits, -matches)
    )
    best = np.lexsort((np.arange(len(matches)), *keys))[0]
    return np.r_[np.inf, values[end]][best]


def retrieve(model, prob, cosine, primary, ids):
    weights, cutoff = model
    scores = features(prob, cosine) @ weights
    classes, margins = alternatives(scores, primary)
    rows = np.arange(len(scores))
    result = ids[rows, primary].copy()
    selected = margins >= cutoff
    i, j = np.nonzero(selected)
    result[i, 5 - selected.sum(axis=1)[i] + j] = ids[i, classes[i, j], 0]
    return result
