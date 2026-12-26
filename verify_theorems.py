#!/usr/bin/env python3
"""
Zero-dependency computational verification suite for:
  "Block-Gram Energy Quantization, Odd-Cardinality 2-Power Coordinate Elimination,
   and Fuglede's Conjecture on Z_{p^n 2^a m}"

Executed checks (all using Python's standard library with assertions enabled):
  1. Theorem 1 & Theorem 2: Non-cyclic intermediate-rank (0 < r1 < m0) examples at P = 3:
     - m = 12 in Z_4^8 x Z_3 via BH(6, 4) (r1 = 2 < 4, minimal among m = 3 m0 with 3 not dividing m0):
       unitarity, ||B||_F^2 = ||B_tilde||_F^2 = 192 < 384, B^2 = Delta + 4 B,
       W W^* = 12 I + 3 B, W^* W = 12 I + 3 B_tilde, and B W = W B_tilde.
     - m = 24 in Z_2^16 x Z_3 via H_12 (r1 = 4 < 8):
       unitarity, ||B||_F^2 = ||B_tilde||_F^2 = 1536 < 3072, B^2 = Delta + 8 B,
       W W^* = 24 I + 3 B, W^* W = 24 I + 3 B_tilde, and B W = W B_tilde.
  2. Theorem 4: Non-cyclic scope at P = 2:
     - Exhaustive k = 3 abstract root-of-unity matrix check over mu_{b0} (b0 = 3, 5, 7, 9).
     - Exhaustive odd-size projection check on non-cyclic Z_3^2 x Z_2 at k = 3.
     - Explicit 9 x 6 coordinate table (A, Lambda) in Z_3^5 x Z_2 (|H| = 243, k = 9):
       unitarity F F^* = 9 I_9, injective projections, 31 disjoint order-3 subgroups
       (13 intra-fiber, 18 inter-fiber), ||B_{0,1}||_F^2 = 54, and 2-dimensional F_3-subspace
       spectra Sigma_X and Sigma_L.
  3. Theorem 3 & Theorem 5:
     - Exhaustive cyclic fiber-spectrality checks on Z_4 x Z_3 (m = 6), Z_8 x Z_3 (m = 6),
       Z_3 x Z_5 (m = 5), Z_4 x Z_5 (m = 5), and Z_9 x Z_5 (m = 15, P = 5 > p = 3).
     - Exhaustive cyclic Z_{2^a} odd-cardinality projection & E_g = 0 verification across
       Z_9 x Z_2 (k = 3, 9), Z_9 x Z_4 (k = 3, 9), Z_9 x Z_8 (k = 3),
       Z_15 x Z_2 (k = 3, 5), and Z_15 x Z_4 (k = 3).
  4. Theorem 6, Proposition 6.1, Proposition 6.2 & Conjecture 6.3:
     - Regression test in Z_3 x Z_8 (k = 6) for the projected multiset polynomial
       M(X) = sum_{(u,f) in Lambda'} X^f in Theorem 6(2)(iv) versus ordinary set projection.
     - Nontrivial Z_4-twisted pinned spectral pairs in Z_180 = Z_9 x Z_5 x Z_4 (k = 15)
       and Z_540 = Z_27 x Z_5 x Z_4 (k = 15, 45), plus even-size k = 18 in Z_9 x Z_8 (a = 3).
     - Genuine non-vacuous modular-rank enumeration for Theorem 6(3) across r1 in {0, ..., m0}
       (including full-rank positive control r1 = m0), asserting uniquely surviving r1 = m0,
       plus complete elimination of both N = 180 (k = 15) Diophantine survivors (r1 = 1, 2).
     - Exact integer Ramanujan-sum verification of Proposition 6.2 (105-point primitive
       spectral pair in Z_15015 x Z_2 across all 5,460 unordered row pairs before and after
       Z_2 projection, with zero prime-order (15015/r, 0)-periods).
"""

import cmath
from itertools import combinations, product
from math import gcd, prod

from verify_block_gram import (
    _check_block_gram_identities,
    exhaustive_2power_odd_elim,
    exhaustive_cyclic_check,
    exhaustive_z9_x_z5_m15,
    verify_mod_P_rank_system,
    verify_multiset_projection_regression,
    verify_theorem6_rank_congruence_and_z180_complete,
)


def verify_theorem2_p3_examples():
    print("[1] Theorem 2: Verifying m=12 (Z_4^8 x Z_3) and m=24 (Z_2^16 x Z_3) intermediate-rank examples...")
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

    A12 = sorted({
        (tuple(exp_map[v] for v in (H2[r] + (BH6_4[2 * i + r] if sgn == 1 else [-x for x in BH6_4[2 * i + r]]))), i)
        for i in range(3) for r in range(2) for sgn in (1, -1)
    })
    L12 = sorted(
        [(tuple(1 if k == c else 0 for k in range(8)), 0) for c in range(8)]
        + [(tuple(1 if k == c else 0 for k in range(8)), j) for c in range(2) for j in (1, 2)]
    )
    z4 = [1, 1j, -1, -1j]
    z3 = [1, cmath.exp(2j * cmath.pi / 3), cmath.exp(4j * cmath.pi / 3)]

    for idx1 in range(12):
        u1, j1 = L12[idx1]
        for idx2 in range(12):
            u2, j2 = L12[idx2]
            s = sum(
                z4[sum(x[k] * (u1[k] - u2[k]) for k in range(8)) % 4] * z3[(i * (j1 - j2)) % 3]
                for (x, i) in A12
            )
            assert abs(s - (12.0 if idx1 == idx2 else 0.0)) < 1e-7

    W12 = [[z4[sum(x[k] * u[k] for k in range(8)) % 4] for (u, _) in L12] for (x, _) in A12]
    _check_block_gram_identities(A12, L12, W12, P=3, m0=4, expected_norm2=192.0)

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
        (tuple(0 if v == 1 else 1 for v in (H4[r] + (H12[4 * i + r] if sgn == 1 else [-x for x in H12[4 * i + r]]))), i)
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

    W24 = [
        [(-1.0 + 0j if (sum(x[k] * u[k] for k in range(16)) & 1) else 1.0 + 0j) for (u, _) in L24]
        for (x, _) in A24
    ]
    _check_block_gram_identities(A24, L24, W24, P=3, m0=8, expected_norm2=1536.0)
    print("    PASS: m=12 (||B||_F^2 = 192) and m=24 (||B||_F^2 = 1536) plus BW = W B_tilde verified.")


def verify_theorem4_z3_5_x_z2():
    print("[2] Theorem 4: Verifying k=3 universal rigidity, Z_3^2 x Z_2 elimination & k=9 Z_3^5 x Z_2 9x6 table...")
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

    pts_z32_z2 = [((x1, x2), e) for e in range(2) for x1 in range(3) for x2 in range(3)]
    F_z32 = [
        [w3[(x[0] * u[0] + x[1] * u[1]) % 3] * (-1 if (e * f) % 2 else 1) for (u, f) in pts_z32_z2]
        for (x, e) in pts_z32_z2
    ]
    z32_pairs = 0
    for rA in combinations(range(1, 18), 2):
        A_idx = (0,) + rA
        zcols = [c for c in range(1, 18) if abs(sum(F_z32[r][c] for r in A_idx)) < 1e-7]
        for c1, c2 in combinations(zcols, 2):
            u1, f1 = pts_z32_z2[c1]
            u2, f2 = pts_z32_z2[c2]
            diff_idx = ((f1 - f2) % 2) * 9 + ((u1[0] - u2[0]) % 3) * 3 + ((u1[1] - u2[1]) % 3)
            if diff_idx in zcols:
                z32_pairs += 1
                X_sub = [pts_z32_z2[r][0] for r in A_idx]
                L_sub = [pts_z32_z2[c][0] for c in (0, c1, c2)]
                assert len(set(X_sub)) == 3 and len(set(L_sub)) == 3
                for a1, a2 in combinations(range(3), 2):
                    ip_proj = sum(
                        w3[((X_sub[a1][0] - X_sub[a2][0]) * u[0] + (X_sub[a1][1] - X_sub[a2][1]) * u[1]) % 3]
                        for u in L_sub
                    )
                    assert abs(ip_proj) < 1e-7
    assert z32_pairs > 0
    print(f"    PASS: 9x6 table (||B_{{0,1}}||_F^2 = 54, Sigma_X/Sigma_L) & Z_3^2 x Z_2 ({z32_pairs} pairs) verified.")


def verify_pinned_slice_and_prop_6_2():
    print("[5] Theorem 6 & Proposition 6.2: Verifying multiset regression, Z_180, Z_540 (k=15,45), Z_72 (k=18), & Z_15015 x Z_2...")
    verify_multiset_projection_regression()

    r9 = [cmath.exp(2j * cmath.pi * t / 9) for t in range(9)]
    r27 = [cmath.exp(2j * cmath.pi * t / 27) for t in range(27)]
    r5 = [cmath.exp(2j * cmath.pi * t / 5) for t in range(5)]
    r4 = [1+0j, 1j, -1+0j, -1j]
    r8 = [cmath.exp(2j * cmath.pi * t / 8) for t in range(8)]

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

    A540_15 = [((9 * u + gx[x]) % 27, x, ex[x]) for u in range(3) for x in range(5)]
    B540_15 = [(w, y, fw[w]) for w in range(3) for y in range(5)]
    for i in range(15):
        z1, x1, e1 = A540_15[i]
        for j in range(i + 1, 15):
            z2, x2, e2 = A540_15[j]
            assert abs(sum(r27[((z1 - z2) * w) % 27] * r5[((x1 - x2) * y) % 5] * r4[((e1 - e2) * f) % 4] for w, y, f in B540_15)) < 1e-6
            assert abs(sum(r27[((z1 - z2) * w) % 27] * r5[((x1 - x2) * y) % 5] for w, y, _ in B540_15)) < 1e-6

    A540 = [((9 * u + v) % 27, x, (fw[v] + ex[x]) % 4) for u in range(3) for v in range(3) for x in range(5)]
    B540 = [((9 * bu + bv) % 27, y, fw[bv]) for bu in range(3) for bv in range(3) for y in range(5)]
    for i in range(45):
        z1, x1, e1 = A540[i]
        for j in range(i + 1, 45):
            z2, x2, e2 = A540[j]
            assert abs(sum(r27[((z1 - z2) * w) % 27] * r5[((x1 - x2) * y) % 5] * r4[((e1 - e2) * f) % 4] for w, y, f in B540)) < 1e-6
            assert abs(sum(r27[((z1 - z2) * w) % 27] * r5[((x1 - x2) * y) % 5] for w, y, _ in B540)) < 1e-6

    A72 = [(x, (4 * t + (x % 3)) % 8) for x in range(9) for t in range(2)]
    L72 = [(u, s) for u in range(9) for s in range(2)]
    for i in range(18):
        x1, e1 = A72[i]
        for j in range(i + 1, 18):
            x2, e2 = A72[j]
            assert abs(sum(r9[((x1 - x2) * u) % 9] * r8[((e1 - e2) * f) % 8] for u, f in L72)) < 1e-6
    comp72 = [(0, c) for c in range(4)]
    assert len({((x + cx) % 9, (e + ce) % 8) for (x, e) in A72 for (cx, ce) in comp72}) == 72

    P_sub = (3, 5, 7)
    ODD = P_sub + (11, 13)
    B_mod = prod(ODD)
    K_sz = prod(P_sub)
    crt_map = lambda coords: sum(x * (B_mod // r) * pow(B_mod // r, -1, r) for x, r in zip(coords, ODD)) % B_mod
    dual_crt_map = lambda coords: sum(u * (B_mod // r) for u, r in zip(coords, ODD)) % B_mod

    rows, cols = [], []
    for x in product(*(range(r) for r in P_sub)):
        h1, h2, h3 = (int(t != 0) for t in x)
        f1, f2, f3 = h2 * (1 - h3), h3 * (1 - h1), h1 * (1 - h2)
        rows.append((crt_map(x + (f2, f3)), f1))
        cols.append((dual_crt_map(x + (h2, h3)), h1))

    for pts in (rows, cols):
        s_pts = set(pts)
        assert len(s_pts) == K_sz and (0, 0) in s_pts
        assert gcd(B_mod, *(x for x, _ in s_pts)) == 1 and any(e for _, e in s_pts)
        for r in ODD:
            assert sum(((x + B_mod // r) % B_mod, e) not in s_pts for x, e in s_pts) > 0

    for dyadic in (True, False):
        primes = ODD + ((2,) if dyadic else ())
        n_mod = prod(primes)
        ram = [prod(r - 1 if d % r == 0 else -1 for r in primes) for d in range(n_mod)]
        checked = 0
        for (x, e), (x2, e2) in combinations(rows, 2):
            dx, de = x - x2, e - e2
            phases = [((n_mod // B_mod) * dx * u + (B_mod * de * f if dyadic else 0)) % n_mod for u, f in cols]
            trace = K_sz * ram[0] + 2 * sum(ram[(i - j) % n_mod] for i, j in combinations(phases, 2))
            assert trace == 0
            checked += 1
        assert checked == 5460
    print("    PASS: Multiset regression, Z_180 (k=15), Z_540 (k=15,45), Z_72 (k=18), & Proposition 6.2 (5,460 pairs) verified.")


if __name__ == "__main__":
    verify_theorem2_p3_examples()
    verify_theorem4_z3_5_x_z2()
    print("[3] Running exhaustive Theorem 3 cyclic fiber-spectrality checks (including P > p)...")
    exhaustive_cyclic_check(4, 3, 6)
    exhaustive_cyclic_check(8, 3, 6)
    exhaustive_cyclic_check(3, 5, 5)
    exhaustive_cyclic_check(4, 5, 5)
    exhaustive_z9_x_z5_m15()
    print("[4] Running exhaustive Theorem 5 cyclic Z_{2^a} odd-cardinality projection & E_g = 0 checks...")
    exhaustive_2power_odd_elim(9, 2, 3)
    exhaustive_2power_odd_elim(9, 4, 3)
    exhaustive_2power_odd_elim(9, 8, 3)
    exhaustive_2power_odd_elim(9, 2, 9)
    exhaustive_2power_odd_elim(9, 4, 9)
    exhaustive_2power_odd_elim(15, 2, 3)
    exhaustive_2power_odd_elim(15, 2, 5)
    exhaustive_2power_odd_elim(15, 4, 3)
    verify_pinned_slice_and_prop_6_2()
    verify_theorem6_rank_congruence_and_z180_complete()
    print("ALL THEOREM VERIFICATIONS PASSED.")
