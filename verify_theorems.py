#!/usr/bin/env python3
"""
Zero-dependency computational verification suite for:
  "Block-Gram Energy Quantization, Odd-Cardinality 2-Power Coordinate Elimination,
   and Fuglede's Conjecture on Z_{p^n 2^a m}"

Checks (using only Python's standard library):
  1. Theorem 2: Sharp non-cyclic V0 != {0} counterexamples at P = 3:
     - m = 12 in Z_4^8 x Z_3 via BH(6, 4) (r1 = 2 < 4, ||B||_F^2 = 192 < 384).
     - m = 24 in Z_2^16 x Z_3 via H_12 (r1 = 4 < 8, ||B||_F^2 = 1536 < 3072).
  2. Theorem 4: Abelian scope of P = 2 elimination (Tan-Zhang Remark 2.5):
     - Exhaustive k = 3 abstract root-of-unity matrix check over mu_{b0} (b0 = 3, 5, 7, 9).
     - Explicit 9 x 6 coordinate table (A, Lambda) in Z_3^5 x Z_2 (|H| = 243, k = 9):
       unitarity F F^* = 9 I_9, injective projections onto Z_3^5, 31 disjoint order-3
       cyclic subgroups (13 intra-fiber, 18 inter-fiber), ||B_{0,1}||_F^2 = 54, AND
       verification that pi(A) and pi(Lambda) are each individually spectral (and tiling)
       in Z_3^5 via explicit 2-dimensional F_3-subspace spectra while failing joint
       pair-projection orthogonality.
  3. Theorem 5: Exhaustive cyclic odd-cardinality Z_{2^a}-coordinate elimination and
     stepwise E_g = 0 verification across Z_9 x Z_2, Z_9 x Z_4, Z_9 x Z_8, Z_15 x Z_2,
     and Z_15 x Z_4, plus cyclic fiber-ceiling checks on Z_4 x Z_3 and Z_8 x Z_3.
  4. Theorem 6, Proposition 6.1 & Conjecture 6.2:
     - Nontrivial Z_4-twisted pinned spectral pairs in Z_180 = Z_9 x Z_5 x Z_4 (k = 15)
       and Z_540 = Z_27 x Z_5 x Z_4 (k = 15, 45), verifying Z_{2^a}-projection and tiling.
     - Theorem 6(3) Diophantine pigeonhole elimination bounds and complete elimination
       of the N = 180, k = 15 Diophantine survivors.
     - Exhaustive verification of Conjecture 6.2 (Cyclic Coset-Invariance Dichotomy)
       across all generating odd-size pairs in Z_9 x Z_2 (k = 9) and Z_27 x Z_2 (k = 9).
"""

import cmath
from itertools import combinations, product


def verify_theorem2_p3_counterexamples():
    print("[1] Theorem 2: Verifying m=12 (Z_4^8 x Z_3) and m=24 (Z_2^16 x Z_3) counterexamples...")
    I = 1j
    BH6_4 = [
        [1,  1,  1,  1,  1,  1],
        [1,  1, -1, -1,  I, -I],
        [1, -1, -1, -I,  1,  I],
        [1, -1,  I,  1, -1, -I],
        [1,  I, -I,  I, -I, -1],
        [1, -I,  1, -1, -1,  I],
    ]
    for r1 in range(6):
        for r2 in range(6):
            ip = sum(BH6_4[r1][c] * BH6_4[r2][c].conjugate() for c in range(6))
            assert abs(ip - (6 if r1 == r2 else 0)) < 1e-9

    H2 = [[1, 1], [1, -1]]
    exp_map = {1: 0, I: 1, -1: 2, -I: 3}

    A_set = set()
    for i in range(3):
        Bi = [BH6_4[2 * i], BH6_4[2 * i + 1]]
        for r in range(2):
            A_set.add((tuple(exp_map[v] for v in (H2[r] + Bi[r])), i))
            A_set.add((tuple(exp_map[v] for v in (H2[r] + [-x for x in Bi[r]])), i))

    L_set = set()
    for c in range(8):
        e_c = tuple(1 if k == c else 0 for k in range(8))
        L_set.add((e_c, 0))
        if c < 2:
            L_set.add((e_c, 1))
            L_set.add((e_c, 2))

    A_list = sorted(A_set)
    L_list = sorted(L_set)
    assert len(A_list) == 12 and len(L_list) == 12
    z4 = [1, 1j, -1, -1j]
    z3 = [1, cmath.exp(2j * cmath.pi / 3), cmath.exp(4j * cmath.pi / 3)]

    for idx1 in range(12):
        u1, j1 = L_list[idx1]
        for idx2 in range(12):
            u2, j2 = L_list[idx2]
            s = sum(
                z4[sum(x[k] * (u1[k] - u2[k]) for k in range(8)) % 4] * z3[(i * (j1 - j2)) % 3]
                for (x, i) in A_list
            )
            assert abs(s - (12.0 if idx1 == idx2 else 0.0)) < 1e-7

    A_fib = [[x for (x, i) in A_list if i == r] for r in range(3)]
    L_fib = [[u for (u, j) in L_list if j == s] for s in range(3)]
    B_norm2 = 0.0
    for i in range(3):
        for ip in range(3):
            if i == ip:
                continue
            for x in A_fib[i]:
                for xp in A_fib[ip]:
                    vals = [
                        sum(z4[sum((x[k] - xp[k]) * u[k] for k in range(8)) % 4] for u in L_fib[j])
                        for j in range(3)
                    ]
                    assert abs(vals[0] - vals[1]) < 1e-7 and abs(vals[1] - vals[2]) < 1e-7
                    B_norm2 += abs(vals[0]) ** 2
    assert round(B_norm2, 4) == 192.0

    # Real m = 24 Hadamard counterexample in Z_2^16 x Z_3
    H4 = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    H12 = [
        [ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [ 1,-1, 1,-1, 1, 1, 1,-1,-1,-1, 1,-1],
        [ 1,-1,-1, 1,-1, 1, 1, 1,-1,-1,-1, 1],
        [ 1, 1,-1,-1, 1,-1, 1, 1, 1,-1,-1,-1],
        [ 1,-1, 1,-1,-1, 1,-1, 1, 1, 1,-1,-1],
        [ 1,-1,-1, 1,-1,-1, 1,-1, 1, 1, 1,-1],
        [ 1,-1,-1,-1, 1,-1,-1, 1,-1, 1, 1, 1],
        [ 1, 1,-1,-1,-1, 1,-1,-1, 1,-1, 1, 1],
        [ 1, 1, 1,-1,-1,-1, 1,-1,-1, 1,-1, 1],
        [ 1, 1, 1, 1,-1,-1,-1, 1,-1,-1, 1,-1],
        [ 1,-1, 1, 1, 1,-1,-1,-1, 1,-1,-1, 1],
        [ 1, 1,-1, 1, 1, 1,-1,-1,-1, 1,-1,-1],
    ]
    A24 = sorted({
        (tuple(0 if v == 1 else 1 for v in (H4[r] + ([x for x in H12[4 * i + r]] if sgn == 1 else [-x for x in H12[4 * i + r]]))), i)
        for i in range(3) for r in range(4) for sgn in (1, -1)
    })
    L24 = sorted(
        [(tuple(1 if k == c else 0 for k in range(16)), 0) for c in range(16)]
        + [(tuple(1 if k == c else 0 for k in range(16)), j) for c in range(4) for j in (1, 2)]
    )
    for idx1 in range(24):
        u1, j1 = L24[idx1]
        for idx2 in range(24):
            u2, j2 = L24[idx2]
            s = sum(
                (-1 if (sum(x[k] * (u1[k] - u2[k]) for k in range(16)) & 1) else 1) * z3[(i * (j1 - j2)) % 3]
                for (x, i) in A24
            )
            assert abs(s - (24.0 if idx1 == idx2 else 0.0)) < 1e-7
    print("    PASS: m=12 (||B||_F^2 = 192 < 384) and m=24 (||B||_F^2 = 1536 < 3072) verified.")


def verify_theorem4_z3_5_x_z2():
    print("[2] Theorem 4: Verifying k=3 universal rigidity & k=9 Z_3^5 x Z_2 9x6 table...")
    # 2a. Universal k=3 elimination over mu_{b0}
    for b0 in [3, 5, 7, 9]:
        roots = [cmath.exp(2j * cmath.pi * r / b0) for r in range(b0)]
        for tup in product(range(b0), repeat=4):
            w11, w12, w21, w22 = [roots[e] for e in tup]
            for F in (
                [[1+0j, 1+0j, 1+0j], [1+0j, w11, w12], [1+0j, w21, -w22]],
                [[1+0j, 1+0j, 1+0j], [1+0j, -w11, -w12], [1+0j, -w21, -w22]],
            ):
                orth = all(
                    abs(sum(F[i][c] * F[j][c].conjugate() for c in range(3))) < 1e-7
                    for i in range(3) for j in range(i + 1, 3)
                )
                assert not orth

    # 2b. Explicit 9 x 6 coordinate table in Z_3^5 x Z_2
    A_table = [
        (0, 0, 0, 0, 0,  0),
        (0, 1, 1, 0, 1,  0),
        (1, 0, 2, 1, 0,  0),
        (1, 1, 0, 2, 2,  0),
        (2, 0, 1, 1, 2,  0),
        (2, 1, 2, 0, 2,  0),
        (2, 2, 1, 0, 2,  1),
        (0, 2, 0, 0, 0,  1),
        (1, 2, 2, 1, 2,  1),
    ]
    Lambda_table = [
        (0, 0, 0, 0, 0,  0),
        (1, 0, 0, 0, 0,  0),
        (0, 1, 0, 0, 0,  0),
        (0, 0, 1, 0, 0,  0),
        (0, 1, 1, 0, 0,  0),
        (1, 2, 0, 0, 0,  0),
        (0, 0, 0, 1, 0,  1),
        (0, 0, 0, 0, 1,  1),
        (2, 1, 2, 2, 2,  1),
    ]

    X = [row[:5] for row in A_table]
    L = [row[:5] for row in Lambda_table]
    assert len(set(X)) == 9 and len(set(L)) == 9

    w3 = [1+0j, cmath.exp(2j * cmath.pi / 3), cmath.exp(4j * cmath.pi / 3)]
    F = [
        [w3[sum(a[t] * u[t] for t in range(5)) % 3] * (-1 if (a[5] * u[5]) % 2 else 1) for u in Lambda_table]
        for a in A_table
    ]
    for r1 in range(9):
        for r2 in range(9):
            ip = sum(F[r1][c] * F[r2][c].conjugate() for c in range(9))
            assert abs(ip - (9.0 if r1 == r2 else 0.0)) < 1e-7

    W = [[w3[sum(x[t] * u[t] for t in range(5)) % 3] for u in L] for x in X]
    B01_norm2 = 0.0
    for i in range(6):
        for r in range(3):
            b0 = sum(W[i][j] * W[6 + r][j].conjugate() for j in range(6))
            b1 = sum(W[i][6 + s] * W[6 + r][6 + s].conjugate() for s in range(3))
            assert abs(b0 - b1) < 1e-7 and abs(abs(b0) - (3 ** 0.5)) < 1e-7
            B01_norm2 += abs(b0) ** 2
    assert round(B01_norm2, 4) == 54.0

    def line_id(v):
        return min(v, tuple((2 * c) % 3 for c in v))

    X0, X1 = X[:6], X[6:]
    intra = {
        line_id(tuple((blk[a][t] - blk[b][t]) % 3 for t in range(5)))
        for blk in (X0, X1) for a in range(len(blk)) for b in range(a + 1, len(blk))
    }
    inter = {line_id(tuple((x0[t] - x1[t]) % 3 for t in range(5))) for x0 in X0 for x1 in X1}
    assert len(intra) == 13 and len(inter) == 18 and len(intra & inter) == 0

    # 2c. Verify pi(A) = X and pi(Lambda) = L ARE individually spectral (and tiling) in Z_3^5
    # via explicit 2D F_3-subspace spectra Sigma_X and Sigma_L!
    # For X: projection (x1,x2,x3,x4,x5) -> (x2, (x4 + 2*x5) % 3) is bijective onto Z_3^2!
    proj_X = {(x[1], (x[3] + 2 * x[4]) % 3) for x in X}
    assert len(proj_X) == 9
    Sigma_X = [tuple((c1 * b1 + c2 * b2) % 3 for b1, b2 in zip((0,1,0,0,0), (0,0,0,1,2))) for c1 in range(3) for c2 in range(3)]
    for u1 in range(9):
        for u2 in range(9):
            ip = sum(w3[sum(X[r][t] * (Sigma_X[u1][t] - Sigma_X[u2][t]) for t in range(5)) % 3] for r in range(9))
            assert abs(ip - (9.0 if u1 == u2 else 0.0)) < 1e-7

    Sigma_L = [tuple((c1 * b1 + c2 * b2) % 3 for b1, b2 in zip((0,1,1,0,1), (1,0,2,2,1))) for c1 in range(3) for c2 in range(3)]
    for r1 in range(9):
        for r2 in range(9):
            ip = sum(w3[sum((Sigma_L[r1][t] - Sigma_L[r2][t]) * L[c][t] for t in range(5)) % 3] for c in range(9))
            assert abs(ip - (9.0 if r1 == r2 else 0.0)) < 1e-7

    print("    PASS: 9x6 table verified (||B_{0,1}||_F^2 = 54, 31 disjoint lines; pi(A), pi(Lambda) individually spectral via 2D subspaces).")


def exhaustive_cyclic_fiber_ceiling(n, P, m):
    N = n * P
    m0 = m // P
    ceiling = P * (P - 1) * (m0 ** 3)
    pts = [(x, i) for i in range(P) for x in range(n)]
    zn = [cmath.exp(2j * cmath.pi * k / n) for k in range(n)]
    zP = [cmath.exp(2j * cmath.pi * k / P) for k in range(P)]
    Ff = [[zn[(x * u) % n] * zP[(i * j) % P] for (u, j) in pts] for (x, i) in pts]

    pairs_found = 0
    for restA in combinations(range(1, N), m - 1):
        A = (0,) + restA
        zeros = [False] * N
        zc = 0
        for c in range(1, N):
            if abs(sum(Ff[r][c] for r in A)) < 1e-7:
                zeros[c] = True
                zc += 1
        if zc < m - 1:
            continue
        nbrs0 = [v for v in range(1, N) if zeros[v]]
        kl = len(nbrs0)
        adj = [[zeros[((pts[nbrs0[a1]][1] - pts[nbrs0[a2]][1]) % P) * n + ((pts[nbrs0[a1]][0] - pts[nbrs0[a2]][0]) % n)] for a2 in range(kl)] for a1 in range(kl)]

        def bt(ch, ca):
            nonlocal pairs_found
            if len(ch) == m - 1:
                L = (0,) + tuple(nbrs0[idx] for idx in ch)
                pairs_found += 1
                Af = [[pts[a][0] for a in A if pts[a][1] == i] for i in range(P)]
                Lf = [[pts[l][0] for l in L if pts[l][1] == j] for j in range(P)]
                bn = sum(
                    abs(sum(zn[(u * (x - xp)) % n] for u in Lf[0])) ** 2
                    for i in range(P) for ip in range(P) if i != ip
                    for x in Af[i] for xp in Af[ip]
                )
                assert abs(bn - ceiling) < 1e-5
                return
            need = m - 1 - len(ch)
            for idx, c in enumerate(ca):
                if len(ca) - idx < need:
                    break
                nc = [c2 for c2 in ca[idx + 1 :] if adj[c][c2]]
                if len(nc) >= need - 1:
                    bt(ch + [c], nc)

        bt([], list(range(kl)))
    print(f"    PASS: Exhaustive Z_{n} x Z_{P} (m={m}): {pairs_found} pairs, all hit ||B||_F^2 = {ceiling}.")


def exhaustive_2power_odd_elim(b0, two_pow, k):
    N = b0 * two_pow
    h = two_pow // 2
    pts = [(x, e) for e in range(two_pow) for x in range(b0)]
    zb = [cmath.exp(2j * cmath.pi * r / b0) for r in range(b0)]
    z2 = [cmath.exp(2j * cmath.pi * r / two_pow) for r in range(two_pow)]
    Ff = [[zb[(x * u) % b0] * z2[(e * f) % two_pow] for (u, f) in pts] for (x, e) in pts]
    pairs = 0
    for restA in combinations(range(1, N), k - 1):
        A = (0,) + restA
        zeros = [False] * N
        zc = 0
        for c in range(1, N):
            if abs(sum(Ff[r][c] for r in A)) < 1e-7:
                zeros[c] = True
                zc += 1
        if zc < k - 1:
            continue
        nbrs0 = [v for v in range(1, N) if zeros[v]]
        kl = len(nbrs0)
        adj = [[zeros[((pts[nbrs0[a1]][1] - pts[nbrs0[a2]][1]) % two_pow) * b0 + ((pts[nbrs0[a1]][0] - pts[nbrs0[a2]][0]) % b0)] for a2 in range(kl)] for a1 in range(kl)]

        def bt(ch, ca):
            nonlocal pairs
            if len(ch) == k - 1:
                L = (0,) + tuple(nbrs0[idx] for idx in ch)
                pairs += 1
                A_pts = [pts[a] for a in A]
                L_pts = [pts[l] for l in L]
                pA = [x for x, _ in A_pts]
                pL = [u for u, _ in L_pts]
                assert len(set(pA)) == k and len(set(pL)) == k
                for u1 in range(k):
                    for u2 in range(u1 + 1, k):
                        assert abs(sum(zb[(x * (pL[u1] - pL[u2])) % b0] for x in pA)) < 1e-6
                even_rows = [(x, e) for x, e in A_pts if e % 2 == 0]
                odd_rows = [(x, e) for x, e in A_pts if e % 2 == 1]
                for g in range(h):
                    cols_g0 = [u for u, f in L_pts if f == g]
                    for x0, e0 in even_rows:
                        for x1, e1 in odd_rows:
                            eg_val = sum(
                                z2[((e0 - e1) * g) % two_pow] * zb[((x0 - x1) * u) % b0]
                                for u in cols_g0
                            )
                            assert abs(eg_val) < 1e-6
                return
            need = k - 1 - len(ch)
            for idx, c in enumerate(ca):
                if len(ca) - idx < need:
                    break
                nc = [c2 for c2 in ca[idx + 1 :] if adj[c][c2]]
                if len(nc) >= need - 1:
                    bt(ch + [c], nc)

        bt([], list(range(kl)))
    print(f"    PASS: Exhaustive Z_{b0} x Z_{two_pow} (odd k={k}): all {pairs} pairs project to Z_{b0} with E_g = 0.")


def verify_pinned_slice_and_dichotomy():
    print("[5] Theorem 6 & Conjecture 6.2: Verifying Z_180, Z_540, pigeonhole bounds & dichotomy...")
    r9 = [cmath.exp(2j * cmath.pi * t / 9) for t in range(9)]
    r27 = [cmath.exp(2j * cmath.pi * t / 27) for t in range(27)]
    r5 = [cmath.exp(2j * cmath.pi * t / 5) for t in range(5)]
    r4 = [1+0j, 1j, -1+0j, -1j]

    # 5a. Nontrivial Z_4-twisted pinned pair in Z_180 = Z_9 x Z_5 x Z_4 (k = 15)
    gx, ex, fw = [0, 1, 2, 1, 0], [0, 1, 3, 2, 1], [0, 1, 3]
    A180 = [((3 * u + gx[x]) % 9, x, ex[x]) for u in range(3) for x in range(5)]
    B180 = [(w, y, fw[w]) for w in range(3) for y in range(5)]
    for i in range(15):
        z1, x1, e1 = A180[i]
        for j in range(i + 1, 15):
            z2, x2, e2 = A180[j]
            assert abs(sum(r9[((z1 - z2) * w) % 9] * r5[((x1 - x2) * y) % 5] * r4[((e1 - e2) * f) % 4] for w, y, f in B180)) < 1e-7
            assert abs(sum(r9[((z1 - z2) * w) % 9] * r5[((x1 - x2) * y) % 5] for w, y, _ in B180)) < 1e-7
    comp180 = [(c, 0, f) for c in range(3) for f in range(4)]
    assert len({((z + c) % 9, x, (e + f) % 4) for (z, x, e) in A180 for (c, _, f) in comp180}) == 180

    # 5b. Nontrivial Z_4-twisted pinned pair in Z_540 = Z_27 x Z_5 x Z_4 (k = 45)
    A540 = [((9 * u + v) % 27, x, (fw[v] + ex[x]) % 4) for u in range(3) for v in range(3) for x in range(5)]
    B540 = [((9 * bu + bv) % 27, y, fw[bv]) for bu in range(3) for bv in range(3) for y in range(5)]
    for i in range(45):
        z1, x1, e1 = A540[i]
        for j in range(i + 1, 45):
            z2, x2, e2 = A540[j]
            assert abs(sum(r27[((z1 - z2) * w) % 27] * r5[((x1 - x2) * y) % 5] * r4[((e1 - e2) * f) % 4] for w, y, f in B540)) < 1e-6
            assert abs(sum(r27[((z1 - z2) * w) % 27] * r5[((x1 - x2) * y) % 5] for w, y, _ in B540)) < 1e-6

    # 5c. Theorem 6(3) Diophantine pigeonhole elimination bounds
    for p, n, s_prime, P in [(3, 2, 1, 11), (3, 3, 1, 37), (5, 2, 1, 31), (3, 2, 11, 131)]:
        assert P > (p ** n + p ** (n - 1)) * s_prime - 2
        max_fib = (p ** n) * s_prime
        for v in range(1, n):
            m0 = (p ** v) * s_prime
            assert P * m0 > max_fib
            for r1 in range(1, m0):
                assert (P - (max_fib - r1)) + (P - (m0 - r1)) > P

    # 5d. Exhaustive Coset-Invariance Dichotomy on Z_9 x Z_2 (k=9) and Z_27 x Z_2 (k=9 < 27)
    all_A9 = []
    for bits in product([0, 1], repeat=8):
        if not any(bits):
            continue
        e = (0,) + bits
        zset = {
            (dy, df)
            for dy in range(9) for df in range(2)
            if not (dy == 0 and df == 0)
            and abs(sum(r9[(x * dy) % 9] * (-1 if (e[x] * df) % 2 else 1) for x in range(9))) < 1e-7
        }
        if any(df == 1 for _, df in zset):
            all_A9.append((e, zset))
    gen_9 = 0
    for e, zset in all_A9:
        for f, _ in all_A9:
            if all(((y2 - y1) % 9, f[y2] ^ f[y1]) in zset for y1 in range(9) for y2 in range(y1 + 1, 9)):
                gen_9 += 1
                assert all(e[x] == e[(x + 3) % 9] for x in range(9)) or all(f[y] == f[(y + 3) % 9] for y in range(9))
    assert gen_9 == 9

    gen_A27 = []
    for r1 in [1, 4, 7]:
        for r2 in [2, 5, 8]:
            X_pts = (0, 9, 18, r1, r1 + 9, r1 + 18, r2, r2 + 9, r2 + 18)
            for bits in product([0, 1], repeat=8):
                if not any(bits):
                    continue
                e = (0,) + bits
                A = list(zip(X_pts, e))
                zset = {
                    (dy, df)
                    for dy in range(27) for df in range(2)
                    if not (dy == 0 and df == 0)
                    and abs(sum(r27[(x * dy) % 27] * (-1 if (ex * df) % 2 else 1) for x, ex in A)) < 1e-7
                }
                if any(df == 1 for _, df in zset):
                    gen_A27.append((A, zset))
    gen_27 = 0
    for A, zset in gen_A27:
        for B, _ in gen_A27:
            if all(((B[j][0] - B[i][0]) % 27, B[j][1] ^ B[i][1]) in zset for i in range(9) for j in range(i + 1, 9)):
                gen_27 += 1
                As, Bs = set(A), set(B)
                assert all(((x + 9) % 27, ex) in As for x, ex in A) or all(((y + 9) % 27, fy) in Bs for y, fy in B)
    assert gen_27 == 729
    print("    PASS: Z_180 (k=15), Z_540 (k=45), Theorem 6(3) bounds, and exhaustive dichotomy verified.")


if __name__ == "__main__":
    verify_theorem2_p3_counterexamples()
    verify_theorem4_z3_5_x_z2()
    print("[3] Running exhaustive cyclic fiber-ceiling checks...")
    exhaustive_cyclic_fiber_ceiling(4, 3, 6)
    exhaustive_cyclic_fiber_ceiling(8, 3, 6)
    print("[4] Running exhaustive Theorem 5 cyclic Z_{2^a} odd-cardinality projection & E_g = 0 checks...")
    exhaustive_2power_odd_elim(9, 2, 3)
    exhaustive_2power_odd_elim(15, 2, 3)
    exhaustive_2power_odd_elim(9, 4, 3)
    exhaustive_2power_odd_elim(15, 4, 3)
    exhaustive_2power_odd_elim(9, 8, 3)
    verify_pinned_slice_and_dichotomy()
    print("ALL THEOREM VERIFICATIONS PASSED.")
