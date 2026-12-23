"""Benchmarks for platokey-lab: 8 tables, exact where it matters.

Relative MSE = MSE / mean squared distance of targets to their centroid,
so 1.0 means "as bad as predicting the centroid".
Run: python3 -m benchmarks.bench
"""

import random
import statistics as st
from fractions import Fraction as F

from platokey.core import (
    add_noise, apply_all, centroid, clustered_points, compose, dist2,
    farthest_point_anchors, fit_affine_exact, fit_similarity_float,
    make_similarity, max_volume_anchors, mse_exact, mse_float,
    random_points, similarity_scale2, transfer_accuracy,
)


def rel(mse, Y):
    c = centroid(Y)
    var = sum(dist2(y, c) for y in Y) / len(Y)
    return mse / float(var)


def med(vals):
    vals = [v for v in vals if v is not None]
    return st.median(vals) if vals else float("nan")


def anisotropic(A, kappa):
    d = len(A)
    D = [F(1), kappa] + [F(1)] * (d - 2)
    return [[D[i] * A[i][j] for j in range(d)] for i in range(d)]


def table1(rng):
    print("\n## 1. Exact recovery vs anchor count (no noise)")
    print("| d | anchors | affine singular | affine relMSE | similarity relMSE |")
    print("|---|---|---|---|---|")
    for d in (2, 3, 4, 5):
        for k in (d, d + 1, 2 * d):
            sing, aff, sim = 0, [], []
            for _ in range(15):
                A, b = make_similarity(d, rng)
                X = random_points(40, d, rng)
                Y = apply_all(A, b, X)
                fit = fit_affine_exact(X[:k], Y[:k])
                if fit is None:
                    sing += 1
                else:
                    aff.append(rel(float(mse_exact(fit[0], fit[1], X, Y)), Y))
                sf = fit_similarity_float(X[:k], Y[:k])
                sim.append(None if sf is None else rel(mse_float(sf[0], sf[1], X, Y), Y))
            print(f"| {d} | {k} | {sing}/15 | {med(aff):.2e} | {med(sim):.2e} |")


def table2(rng):
    print("\n## 2. Few noisy anchors (d=4, noise +-2/8): similarity vs affine vs ridge")
    print("| anchors | similarity | affine | ridge(1/2) |")
    print("|---|---|---|---|")
    d = 4
    for k in (5, 8, 12, 20, 40):
        sim, aff, rid = [], [], []
        for _ in range(25):
            A, b = make_similarity(d, rng)
            X = random_points(k, d, rng)
            Y = add_noise(apply_all(A, b, X), 2, rng)
            Xt = random_points(50, d, rng)
            Yt = apply_all(A, b, Xt)
            sf = fit_similarity_float(X, Y)
            sim.append(rel(mse_float(sf[0], sf[1], Xt, Yt), Yt))
            af = fit_affine_exact(X, Y)
            aff.append(rel(float(mse_exact(af[0], af[1], Xt, Yt)), Yt))
            rf = fit_affine_exact(X, Y, ridge=F(1, 2))
            rid.append(rel(float(mse_exact(rf[0], rf[1], Xt, Yt)), Yt))
        print(f"| {k} | {med(sim):.5f} | {med(aff):.5f} | {med(rid):.5f} |")


def table3(rng):
    print("\n## 3. Anisotropy: true map stretches one axis by kappa (d=4)")
    print("| kappa | similarity relMSE | affine relMSE | within NN | sim NN | affine NN |")
    print("|---|---|---|---|---|")
    d = 4
    for kappa in (F(1), F(3, 2), F(2), F(3), F(5)):
        sim, aff, sacc, aacc, wacc = [], [], [], [], []
        for _ in range(20):
            A, b = make_similarity(d, rng)
            Aa = anisotropic(A, kappa)
            X = random_points(40, d, rng)
            Y = apply_all(Aa, b, X)
            sf = fit_similarity_float(X, Y)
            sim.append(rel(mse_float(sf[0], sf[1], X, Y), Y))
            af = fit_affine_exact(X, Y)
            aff.append(rel(float(mse_exact(af[0], af[1], X, Y)), Y))
            pts, labels, centres = clustered_points(10, d, rng, sep=3, spread=3)
            protos = apply_all(Aa, b, centres)
            wacc.append(transfer_accuracy(Aa, b, pts, labels, protos, list(range(6))))
            sacc.append(transfer_accuracy(sf[0], sf[1], pts, labels, protos, list(range(6))))
            aacc.append(transfer_accuracy(af[0], af[1], pts, labels, protos, list(range(6))))
        print(f"| {float(kappa)} | {med(sim):.5f} | {med(aff):.2e} | "
              f"{st.mean(wacc):.3f} | {st.mean(sacc):.3f} | {st.mean(aacc):.3f} |")


def table4(rng):
    print("\n## 4. Ablation of the three ingredients (d=4, exact similarity truth)")
    print("| variant | median relMSE |")
    print("|---|---|")
    d = 4
    for name, kw in (("full (center+orthogonal+scale)", {}),
                     ("no centering", {"center": False}),
                     ("no uniform scale", {"scale": False}),
                     ("no orthogonality (= centred LS)", {"orthogonal": False})):
        vals = []
        for _ in range(25):
            A, b = make_similarity(d, rng)
            X = random_points(30, d, rng)
            Y = apply_all(A, b, X)
            f = fit_similarity_float(X, Y, **kw)
            vals.append(rel(mse_float(f[0], f[1], X, Y), Y))
        print(f"| {name} | {med(vals):.2e} |")


def table5(rng):
    print("\n## 5. Composition A->B->C vs direct A->C under anchor noise (d=4)")
    print("| anchors | noise | direct relMSE | composed relMSE | ratio |")
    print("|---|---|---|---|---|")
    d = 4
    # exact check first
    A1, b1 = make_similarity(d, rng)
    A2, b2 = make_similarity(d, rng)
    Ac, bc = compose(A2, b2, A1, b1)
    assert similarity_scale2(Ac) == similarity_scale2(A1) * similarity_scale2(A2)
    print("(noiseless composition is exactly a similarity, s^2 multiplies)")
    for k in (6, 10, 20):
        for noise in (1, 2):
            direct, comp = [], []
            for _ in range(25):
                A1, b1 = make_similarity(d, rng)
                A2, b2 = make_similarity(d, rng)
                Ac, bc = compose(A2, b2, A1, b1)
                X = random_points(k, d, rng)
                Yb = apply_all(A1, b1, X)
                Yc = apply_all(Ac, bc, X)
                Xt = random_points(50, d, rng)
                Yt = apply_all(Ac, bc, Xt)
                fd = fit_similarity_float(X, add_noise(Yc, noise, rng))
                f1 = fit_similarity_float(X, add_noise(Yb, noise, rng))
                f2 = fit_similarity_float(Yb, add_noise(Yc, noise, rng))
                Acomp = [[sum(f1[0][i][m] * f2[0][m][j] for m in range(d))
                          for j in range(d)] for i in range(d)]
                bcomp = tuple(sum(f1[1][i] * f2[0][i][j] for i in range(d)) + f2[1][j]
                              for j in range(d))
                direct.append(rel(mse_float(fd[0], fd[1], Xt, Yt), Yt))
                comp.append(rel(mse_float(Acomp, bcomp, Xt, Yt), Yt))
            print(f"| {k} | {noise} | {med(direct):.5f} | {med(comp):.5f} | "
                  f"{med(comp) / med(direct):.2f}x |")


def table6(rng):
    print("\n## 6. Anchor geometry: squash last anchor coordinate by eps (d=4, k=12, noise 2)")
    print("| eps | similarity relMSE | affine relMSE |")
    print("|---|---|---|")
    d = 4
    for eps in (F(1), F(1, 2), F(1, 4), F(1, 8), F(0)):
        sim, aff, sing = [], [], 0
        for _ in range(25):
            A, b = make_similarity(d, rng)
            X = [tuple(p[j] * (eps if j == d - 1 else 1) for j in range(d))
                 for p in random_points(12, d, rng)]
            Y = add_noise(apply_all(A, b, X), 2, rng)
            Xt = random_points(50, d, rng)
            Yt = apply_all(A, b, Xt)
            sf = fit_similarity_float(X, Y)
            if sf is None:
                sing += 1
            else:
                sim.append(rel(mse_float(sf[0], sf[1], Xt, Yt), Yt))
            af = fit_affine_exact(X, Y)
            if af is not None:
                aff.append(rel(float(mse_exact(af[0], af[1], Xt, Yt)), Yt))
        aff_s = "singular" if not aff else f"{med(aff):.5f}"
        sim_s = f"singular {sing}/25" if sing else f"{med(sim):.5f}"
        print(f"| {float(eps)} | {sim_s} | {aff_s} |")


def table7(rng):
    print("\n## 7. Anchor selection from a pool of 60 (d=4, noise 2)")
    print("| method | k=6 | k=8 | k=12 |")
    print("|---|---|---|---|")
    d = 4
    methods = (("random", lambda pts, k, r: r.sample(range(len(pts)), k)),
               ("farthest-point", farthest_point_anchors),
               ("greedy max-volume", max_volume_anchors))
    for name, sel in methods:
        row = []
        for k in (6, 8, 12):
            vals = []
            for _ in range(20):
                A, b = make_similarity(d, rng)
                pool = random_points(60, d, rng)
                idx = sel(pool, k, rng)
                X = [pool[i] for i in idx]
                Y = add_noise(apply_all(A, b, X), 2, rng)
                Xt = random_points(50, d, rng)
                Yt = apply_all(A, b, Xt)
                sf = fit_similarity_float(X, Y)
                vals.append(rel(mse_float(sf[0], sf[1], Xt, Yt), Yt))
            row.append(f"{med(vals):.5f}")
        print(f"| {name} | " + " | ".join(row) + " |")


def table8(rng):
    print("\n## 8. Rank-deficient source: anchors in a hyperplane (d=4)")
    print("Two exact similarity maps agree on the hyperplane and differ off it;")
    print("squared gap at off-hyperplane distance h is exactly (2 h s)^2.")
    print("| h | s | exact squared gap | (2hs)^2 | affine fit | similarity fit |")
    print("|---|---|---|---|---|---|")
    d = 4
    for h in (F(0), F(1, 2), F(1), F(2)):
        A, b = make_similarity(d, rng, scale=F(2))
        A_ref = [row[:] for row in A]
        A_ref[d - 1] = [-v for v in A_ref[d - 1]]
        X = [tuple(list(p[:d - 1]) + [F(0)]) for p in random_points(16, d, rng)]
        Y = apply_all(A, b, X)
        x = tuple(list(random_points(1, d, rng)[0][:d - 1]) + [h])
        from platokey.core import apply_map
        gap = dist2(apply_map(A, b, x), apply_map(A_ref, b, x))
        af = fit_affine_exact(X, Y)
        sf = fit_similarity_float(X, Y)
        print(f"| {float(h)} | 2 | {gap} | {(2 * h * 2) ** 2} | "
              f"{'singular' if af is None else 'ok'} | "
              f"{'singular' if sf is None else 'ok'} |")


def main():
    rng = random.Random(20261223)
    table1(rng)
    table2(rng)
    table3(rng)
    table4(rng)
    table5(rng)
    table6(rng)
    table7(rng)
    table8(rng)


if __name__ == "__main__":
    main()
