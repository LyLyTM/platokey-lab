"""Exact-rational reconstruction of a Plato's-Key-style affine transfer map.

The paper (arXiv:2612.33762, abstract only) maps one frozen LLM's hidden
states into another's with a closed-form affine map made of centering,
orthogonal alignment and uniform scaling -- i.e. a similarity transform
``y = s * Q x + b`` with ``Q`` orthogonal.  This lab rebuilds that object
in miniature with exact rational arithmetic:

* point clouds over ``Fraction`` and rational rotations (products of
  Pythagorean Givens rotations), so a true similarity map is exactly
  representable and exactly recoverable;
* exact affine / ridge fits by rational normal equations;
* a float Umeyama-style similarity fit (centering + orthogonal polar
  factor + uniform scale) for the noisy / anisotropic regimes;
* nearest-neighbour transfer accuracy with exact squared distances.

Row convention throughout: points are tuples, a linear map ``A`` acts as
``y_j = sum_i x_i * A[i][j]`` (i.e. ``y = x A``), plus a bias ``b``.
Only the Python standard library is used.
"""

from fractions import Fraction
import math
import random

F = Fraction

# ---------------------------------------------------------------- matrices

def transpose(A):
    return [list(row) for row in zip(*A)]


def matmul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def apply_map(A, b, x):
    d = len(x)
    return tuple(sum(x[i] * A[i][j] for i in range(d)) + b[j] for j in range(len(b)))


def apply_all(A, b, pts):
    return [apply_map(A, b, x) for x in pts]


def identity(d, one=1):
    return [[one if i == j else 0 for j in range(d)] for i in range(d)]


def solve_exact(M, rhs):
    """Solve M z = rhs over Fraction by Gauss-Jordan; None if singular."""
    n = len(M)
    aug = [[F(M[i][j]) for j in range(n)] + [F(rhs[i])] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [v - f * w for v, w in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def rank_exact(M):
    rows = [[F(v) for v in row] for row in M]
    if not rows:
        return 0
    r = 0
    for col in range(len(rows[0])):
        piv = next((i for i in range(r, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        pv = rows[r][col]
        rows[r] = [v / pv for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][col] != 0:
                f = rows[i][col]
                rows[i] = [v - f * w for v, w in zip(rows[i], rows[r])]
        r += 1
    return r


def det_exact(M):
    n = len(M)
    rows = [[F(v) for v in row] for row in M]
    det = F(1)
    for col in range(n):
        piv = next((r for r in range(col, n) if rows[r][col] != 0), None)
        if piv is None:
            return F(0)
        if piv != col:
            rows[col], rows[piv] = rows[piv], rows[col]
            det = -det
        det *= rows[col][col]
        pv = rows[col][col]
        for r in range(col + 1, n):
            if rows[r][col] != 0:
                f = rows[r][col] / pv
                rows[r] = [v - f * w for v, w in zip(rows[r], rows[col])]
    return det


# ------------------------------------------------------- rational geometry

PYTHAGOREAN = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29)]


def rational_rotation(d, rng, flips=True):
    """Orthogonal d x d Fraction matrix: Givens products (+ sign flips)."""
    Q = identity(d, F(1))
    Q = [[F(v) for v in row] for row in Q]
    for i in range(d):
        for j in range(i + 1, d):
            a, b, c = PYTHAGOREAN[rng.randrange(len(PYTHAGOREAN))]
            if rng.random() < 0.5:
                a, b = b, a
            cos, sin = F(a, c), F(b, c)
            if rng.random() < 0.5:
                sin = -sin
            G = identity(d, F(1))
            G = [[F(v) for v in row] for row in G]
            G[i][i], G[j][j] = cos, cos
            G[i][j], G[j][i] = sin, -sin
            Q = matmul(Q, G)
    if flips:
        for i in range(d):
            if rng.random() < 0.3:
                Q[i] = [-v for v in Q[i]]
    return Q


def is_orthogonal(A):
    d = len(A)
    G = matmul(transpose(A), A)
    return all(G[i][j] == (1 if i == j else 0) for i in range(d) for j in range(d))


def similarity_scale2(A):
    """Return s^2 if A^T A = s^2 I exactly, else None."""
    d = len(A)
    G = matmul(transpose(A), A)
    s2 = G[0][0]
    if s2 <= 0:
        return None
    if all(G[i][j] == (s2 if i == j else 0) for i in range(d) for j in range(d)):
        return s2
    return None


def make_similarity(d, rng, scale=None):
    """(A, b) with A = s Q, Q rational orthogonal, s and b rational."""
    Q = rational_rotation(d, rng)
    s = scale if scale is not None else F(rng.choice([1, 2, 3, 5]), rng.choice([1, 2, 4]))
    A = [[s * v for v in row] for row in Q]
    b = tuple(F(rng.randint(-6, 6), rng.choice([1, 2])) for _ in range(d))
    return A, b


def random_points(n, d, rng, spread=4, denom=2):
    return [tuple(F(rng.randint(-spread * denom, spread * denom), denom)
                  for _ in range(d)) for _ in range(n)]


def dist2(x, y):
    return sum((a - b) ** 2 for a, b in zip(x, y))


def centroid(pts):
    n, d = len(pts), len(pts[0])
    return tuple(sum(p[j] for p in pts) / n for j in range(d))


def mse_exact(A, b, X, Y):
    return sum(dist2(apply_map(A, b, x), y) for x, y in zip(X, Y)) / len(X)


# ---------------------------------------------------------------- exact fits

def _design(pts):
    return [list(p) + [F(1)] for p in pts]


def fit_affine_exact(X, Y, ridge=F(0)):
    """Exact (ridge) affine fit via normal equations; None if singular.

    ``ridge`` penalises the linear part only, never the bias.
    Returns (A, b) with Fraction entries.
    """
    d = len(X[0])
    D = _design(X)
    Dt = transpose(D)
    G = matmul(Dt, D)
    for i in range(d):
        G[i][i] += ridge
    cols = []
    for j in range(d):
        rhs = [sum(Dt[i][k] * Y[k][j] for k in range(len(X))) for i in range(d + 1)]
        z = solve_exact(G, rhs)
        if z is None:
            return None
        cols.append(z)
    A = [[cols[j][i] for j in range(d)] for i in range(d)]
    b = tuple(cols[j][d] for j in range(d))
    return A, b


def anchor_affine_rank(X):
    """Rank of the augmented anchor design; full rank is d+1."""
    return rank_exact(_design(X))


def anchor_gram_det(X):
    """det of the centred anchor Gram matrix (anchor volume^2 proxy)."""
    c = centroid(X)
    Xc = [[p[j] - c[j] for j in range(len(p))] for p in X]
    return det_exact(matmul(transpose(Xc), Xc))


# ---------------------------------------------------------------- float fits

def _to_float_pts(pts):
    return [[float(v) for v in p] for p in pts]


def _inverse_float(M):
    n = len(M)
    aug = [list(M[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-300:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                f = aug[r][col]
                aug[r] = [v - f * w for v, w in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def polar_factor_float(M, iters=200):
    """Orthogonal polar factor of a nonsingular float matrix (Newton)."""
    n = len(M)
    # scale so the iteration converges quickly
    norm = math.sqrt(sum(v * v for row in M for v in row)) or 1.0
    X = [[v / norm for v in row] for row in M]
    for _ in range(iters):
        inv = _inverse_float(X)
        if inv is None:
            return None
        invt = transpose(inv)
        Xn = [[0.5 * (X[i][j] + invt[i][j]) for j in range(n)] for i in range(n)]
        delta = max(abs(Xn[i][j] - X[i][j]) for i in range(n) for j in range(n))
        X = Xn
        if delta < 1e-15:
            break
    return X


def fit_similarity_float(X, Y, center=True, scale=True, orthogonal=True):
    """Umeyama-style fit y ~ s (x - cx) Q + cy with ablations.

    Returns (A, b) as floats.  Ablations: ``center=False`` forces the map
    through the origin, ``scale=False`` fixes s=1, ``orthogonal=False``
    replaces Q by the unconstrained linear least-squares factor on centred
    data (still closed form, but no longer a similarity).
    """
    Xf, Yf = _to_float_pts(X), _to_float_pts(Y)
    n, d = len(Xf), len(Xf[0])
    cx = [sum(p[j] for p in Xf) / n for j in range(d)] if center else [0.0] * d
    cy = [sum(p[j] for p in Yf) / n for j in range(d)] if center else [0.0] * d
    Xc = [[p[j] - cx[j] for j in range(d)] for p in Xf]
    Yc = [[p[j] - cy[j] for j in range(d)] for p in Yf]
    M = matmul(transpose(Xc), Yc)               # d x d cross-covariance
    xx = sum(v * v for row in Xc for v in row)
    if orthogonal:
        Q = polar_factor_float(M)
        if Q is None:
            return None
        s = sum(Q[i][j] * M[i][j] for i in range(d) for j in range(d)) / xx if scale else 1.0
        A = [[s * Q[i][j] for j in range(d)] for i in range(d)]
    else:
        Ginv = _inverse_float(matmul(transpose(Xc), Xc))
        if Ginv is None:
            return None
        A = matmul(Ginv, M)
    b = tuple(cy[j] - sum(cx[i] * A[i][j] for i in range(d)) for j in range(d))
    return A, b


def mse_float(A, b, X, Y):
    tot = 0.0
    for x, y in zip(X, Y):
        p = apply_map(A, b, [float(v) for v in x])
        tot += sum((p[j] - float(y[j])) ** 2 for j in range(len(y)))
    return tot / len(X)


# ------------------------------------------------------------ transfer / NN

def nn_label(point, prototypes, labels):
    return min(range(len(prototypes)),
               key=lambda i: dist2(point, prototypes[i]))


def transfer_accuracy(A, b, queries, query_labels, prototypes, proto_labels):
    """Map queries through (A, b); NN among target prototypes."""
    ok = 0
    for x, lab in zip(queries, query_labels):
        pred = proto_labels[nn_label(apply_map(A, b, x), prototypes, proto_labels)]
        ok += pred == lab
    return ok / len(queries)


def clustered_points(n_per, d, rng, sep=6, spread=1):
    """Labelled clusters: centres on a rational grid, points around them."""
    centres = []
    labels = []
    pts = []
    k = 0
    # centres: sign patterns (Hadamard-like), pairwise far apart
    for c in range(6):
        centre = tuple(F(sep, 2) if (c >> (j % 3)) & 1 else F(-sep, 2)
                       for j in range(d))
        centres.append(centre)
    for c, centre in enumerate(centres):
        for _ in range(n_per):
            pts.append(tuple(centre[j] + F(rng.randint(-spread, spread), 2)
                             for j in range(d)))
            labels.append(c)
            k += 1
    return pts, labels, centres


def add_noise(pts, sigma_num, rng, denom=8):
    """Rational noise: each coordinate += k/denom, k uniform in range."""
    if sigma_num == 0:
        return list(pts)
    return [tuple(v + F(rng.randint(-sigma_num, sigma_num), denom) for v in p)
            for p in pts]


def compose(A2, b2, A1, b1):
    """Map x -> A1 x + b1 -> A2 (.) + b2, row convention."""
    A = matmul(A1, A2)
    b = tuple(sum(b1[i] * A2[i][j] for i in range(len(b1))) + b2[j]
              for j in range(len(b2)))
    return A, b


def farthest_point_anchors(pts, k, rng):
    idx = [rng.randrange(len(pts))]
    while len(idx) < k:
        best, bestd = None, None
        for i, p in enumerate(pts):
            if i in idx:
                continue
            dmin = min(dist2(p, pts[j]) for j in idx)
            if bestd is None or dmin > bestd:
                best, bestd = i, dmin
        idx.append(best)
    return idx


def max_volume_anchors(pts, k, rng):
    """Greedy: start from the farthest pair, add the point maximising the
    centred Gram determinant of the chosen set."""
    n = len(pts)
    i0, j0, best = 0, 1, None
    for i in range(n):
        for j in range(i + 1, n):
            dd = dist2(pts[i], pts[j])
            if best is None or dd > best:
                i0, j0, best = i, j, dd
    idx = [i0, j0]
    while len(idx) < k:
        best_i, best_v = None, None
        for i in range(n):
            if i in idx:
                continue
            v = anchor_gram_det([pts[t] for t in idx + [i]])
            if best_v is None or v > best_v:
                best_i, best_v = i, v
        idx.append(best_i)
    return idx
