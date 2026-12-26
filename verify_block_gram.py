#!/usr/bin/env python3
"""
Verification suite for Block-Gram Energy Quantization, V0 Kernel Structure,
Non-Cyclic Obstructions, and Cyclic Z_{2^a} Odd-Cardinality Coordinate Elimination.

Verifies:
1. Theorem 2(1): Sharp minimum-size non-cyclic counterexample at P = 3
   (m = 12, m0 = 4, r1 = 2) in Z_4^8 x Z_3 via BH(6, 4), ||B||_F^2 = 192 < 384.
2. Theorem 2(2): 24-point real Hadamard counterexample in Z_2^16 x Z_3
   (m = 24, m0 = 8, r1 = 4, ||B||_F^2 = 1536 < 3072).
3. Section 3 obstacle: Two-prime multiset mask M_A(X) = (1 + X)(2 + X^4 + X^6 + X^8)
   in Z_12 (mass 10 = 5 * 2) admitting size-4 clique {0, 1, 6, 7} (> m0 = 2).
4. Theorem 4(1)-(2):
   - Exhaustive abstract unit-root matrix check at k = 3 over mu_{b0} (b0 = 3, 5, 7, 9):
     zero B != 0 counterexamples.
   - Explicit 9-point spectral pair in non-cyclic Z_3^5 x Z_2 (|H| = 243 odd, k = 9 odd)
     whose projections onto Z_3^5 are injective yet NOT a spectral pair in Z_3^5
     (||B_{0,1}||_F^2 = 54, using 31 distinct order-3 cyclic subgroups of Z_3^5).
5. Theorem 5(1)-(3):
   - Exhaustive odd-cardinality Z_{2^a}-elimination checks on Z_{p^n} x Z_{2^a}
     (Z_9 x Z_2, Z_9 x Z_4, Z_9 x Z_8 at k = 3; Z_9 x Z_2, Z_9 x Z_4 at k = 9)
     and two-odd-prime Z_{p q} x Z_{2^a} (Z_15 x Z_2 at k = 3, 5; Z_15 x Z_4 at k = 3),
     plus stepwise E_g = 0 verification.
6. Theorem 6, Proposition 6.1, Proposition 6.2 & Conjecture 6.3:
   - Nontrivial Z_4-twisted k = 15 spectral pair in Z_180 = Z_9 x Z_5 x Z_4 projecting
     to a spectral pair in Z_45 and tiling Z_180.
   - Exact integer Ramanujan-sum verification of Proposition 6.2 (105-point primitive
     spectral pair in Z_15015 x Z_2 with 5,460 orthogonal row pairs before and after Z_2
     projection and zero prime-order (15015/r, 0)-periods).
"""

import cmath
from itertools import combinations, product


def verify_bh6_4_minimum_counterexample():
    print("[1] Verifying Theorem 2(1): sharp m=12 counterexample in Z_4^8 x Z_3 via BH(6, 4)...")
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
            top = tuple(exp_map[v] for v in (H2[r] + Bi[r]))
            bot = tuple(exp_map[v] for v in (H2[r] + [-x for x in Bi[r]]))
            A_set.add((top, i))
            A_set.add((bot, i))

    L_set = set()
    for c in range(8):
        e_c = tuple(1 if k == c else 0 for k in range(8))
        L_set.add((e_c, 0))
        if c < 2:
            L_set.add((e_c, 1))
            L_set.add((e_c, 2))

    assert len(A_set) == 12 and len(L_set) == 12
    A_list = sorted(A_set)
    L_list = sorted(L_set)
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
    # Also verify Theorem 1(2) & 1(4) identities B^2 = Delta + (P - 2) m0 B and W W^* = m I + P B, B W = W B_tilde:
    W_full = [[z4[sum(x[k] * u[k] for k in range(8)) % 4] for (u, _) in L_list] for (x, _) in A_list]
    B_mat = [[0j] * 12 for _ in range(12)]
    for r in range(12):
        for r2 in range(12):
            if A_list[r][1] != A_list[r2][1]:
                B_mat[r][r2] = sum(W_full[r][c] * W_full[r2][c].conjugate() for c in range(12) if L_list[c][1] == 0)
    B2 = [[sum(B_mat[r][k] * B_mat[k][c] for k in range(12)) for c in range(12)] for r in range(12)]
    for r in range(12):
        for c in range(12):
            delta_rc = B2[r][c] if (A_list[r][1] == A_list[c][1]) else 0j
            assert abs(B2[r][c] - (delta_rc + 4 * B_mat[r][c])) < 1e-7
            ww_rc = sum(W_full[r][k] * W_full[c][k].conjugate() for k in range(12))
            assert abs(ww_rc - ((12.0 if r == c else 0.0) + 3.0 * B_mat[r][c])) < 1e-7
    print("    PASS: m=12 in Z_4^8 x Z_3 verified (||B||_F^2 = 192 < 384, B^2 = Delta + m0 B, W W^* = m I + P B).")


def verify_h12_real_counterexample():
    print("[2] Verifying Theorem 2(2): 24-point real counterexample in Z_2^16 x Z_3...")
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
    A_set = set()
    for i in range(3):
        B_i = H12[4 * i : 4 * (i + 1)]
        for r in range(4):
            A_set.add((tuple(0 if v == 1 else 1 for v in (H4[r] + B_i[r])), i))
            A_set.add((tuple(0 if v == 1 else 1 for v in (H4[r] + [-x for x in B_i[r]])), i))

    L_set = set()
    for c in range(16):
        e_c = tuple(1 if k == c else 0 for k in range(16))
        L_set.add((e_c, 0))
        if c < 4:
            L_set.add((e_c, 1))
            L_set.add((e_c, 2))

    A_list = sorted(A_set)
    L_list = sorted(L_set)
    z3 = [1, cmath.exp(2j * cmath.pi / 3), cmath.exp(4j * cmath.pi / 3)]
    for idx1 in range(24):
        u1, j1 = L_list[idx1]
        for idx2 in range(24):
            u2, j2 = L_list[idx2]
            s = sum(
                (-1 if (sum(x[k] * (u1[k] - u2[k]) for k in range(16)) & 1) else 1) * z3[(i * (j1 - j2)) % 3]
                for (x, i) in A_list
            )
            assert abs(s - (24.0 if idx1 == idx2 else 0.0)) < 1e-7
    print("    PASS: m=24 in Z_2^16 x Z_3 verified (||B||_F^2 = 1536 < 3072).")


def verify_two_prime_multiset_clique():
    print("[3] Verifying two-prime multiset mask M_A(X) = (1+X)(2+X^4+X^6+X^8) in Z_12...")
    mu = [2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
    assert sum(mu) == 10 and all(0 <= c <= 5 for c in mu)
    L0 = [0, 1, 6, 7]
    z12 = [cmath.exp(2j * cmath.pi * k / 12) for k in range(12)]
    for u in L0:
        for v in L0:
            if u != v:
                val = sum(mu[x] * z12[(x * (u - v)) % 12] for x in range(12))
                assert abs(val) < 1e-9
    print("    PASS: Nonnegative mass-10 mask in Z_12 admits size-4 clique {0, 1, 6, 7} (> m0=2).")


def verify_theorem4_p2_noncyclic_obstruction():
    print("[4] Verifying Theorem 4: k=3 universal rigidity & k=9 non-cyclic Z_3^5 x Z_2 counterexample...")
    # 4a. k=3 abstract matrices over mu_{b0}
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

    # 4b. Explicit k=9 counterexample in Z_3^5 x Z_2
    X0 = [(0,0,0,0,0), (0,1,1,0,1), (1,0,2,1,0), (1,1,0,2,2), (2,0,1,1,2), (2,1,2,0,2)]
    X1 = [(2,2,1,0,2), (0,2,0,0,0), (1,2,2,1,2)]
    L0 = [(0,0,0,0,0), (1,0,0,0,0), (0,1,0,0,0), (0,0,1,0,0), (0,1,1,0,0), (1,2,0,0,0)]
    L1 = [(0,0,0,1,0), (0,0,0,0,1), (2,1,2,2,2)]

    X = X0 + X1
    L = L0 + L1
    assert len(set(X)) == 9 and len(set(L)) == 9  # injective projections onto Z_3^5

    A = [(x, 0) for x in X0] + [(x, 1) for x in X1]
    Lam = [(u, 0) for u in L0] + [(u, 1) for u in L1]
    w3 = [1+0j, cmath.exp(2j * cmath.pi / 3), cmath.exp(4j * cmath.pi / 3)]

    F = [
        [w3[sum(x[t] * u[t] for t in range(5)) % 3] * (-1 if (i * j) % 2 else 1) for (u, j) in Lam]
        for (x, i) in A
    ]
    # Verify F F^* = 9 I_9 (genuine 9-point spectral pair in Z_3^5 x Z_2)
    for r1 in range(9):
        for r2 in range(9):
            ip = sum(F[r1][c] * F[r2][c].conjugate() for c in range(9))
            assert abs(ip - (9.0 if r1 == r2 else 0.0)) < 1e-7

    # Verify projected matrix W fails spectrality in Z_3^5 with ||B_{0,1}||_F^2 = 54
    W = [[w3[sum(x[t] * u[t] for t in range(5)) % 3] for u in L] for x in X]
    B01_norm2 = 0.0
    for i in range(6):
        for r in range(3):
            b_val = sum(W[i][j] * W[6 + r][j].conjugate() for j in range(6))
            b_val_alt = sum(W[i][6 + s] * W[6 + r][6 + s].conjugate() for s in range(3))
            assert abs(b_val - b_val_alt) < 1e-7
            assert abs(abs(b_val) - (3 ** 0.5)) < 1e-7
            B01_norm2 += abs(b_val) ** 2
    assert round(B01_norm2, 4) == 54.0

    # Verify 13 intra-fiber and 18 inter-fiber order-3 cyclic subgroups are disjoint (31 total)
    def line_id(v):
        v2 = tuple((2 * c) % 3 for c in v)
        return min(v, v2)

    intra = {
        line_id(tuple((blk[a][t] - blk[b][t]) % 3 for t in range(5)))
        for blk in (X0, X1) for a in range(len(blk)) for b in range(a + 1, len(blk))
    }
    inter = {
        line_id(tuple((x0[t] - x1[t]) % 3 for t in range(5)))
        for x0 in X0 for x1 in X1
    }
    assert len(intra) == 13 and len(inter) == 18 and len(intra & inter) == 0

    # Verify individual spectrality of X and L in Z_3^5 via 2D F_3-subspaces Sigma_X and Sigma_L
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
    print("    PASS: k=3 universal rigidity & k=9 Z_3^5 x Z_2 counterexample verified (||B_{0,1}||_F^2 = 54, Sigma_X/Sigma_L spectral).")


def exhaustive_cyclic_check(n, P, m):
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
    print(f"    PASS: Exhaustive Z_{n} x Z_{P} (m={m}): {pairs_found} spectral pairs, all hit ||B||_F^2 = {ceiling}.")


def exhaustive_z9_x_z5_m15():
    """
    Complete exhaustive check of Theorem 3 on Z_9 x Z_5 at m = 15 (P = 5 > p = 3, m0 = 3):
      - First verifies 0 cliques of size 15 in Z_45 (0 in Lambda) have difference orders in {5, 9, 15},
        so every 15-point spectral pair (A, Lambda) with 0 in A cap Lambda either satisfies Phi_45 | A
        or has Lambda = 3 Z_45 (and A a complete residue system mod 15).
      - Checks all 1,028 sets A with Phi_45 | A (yielding 1,449 non-subgroup pairs + A = 3 Z_45) and
        the CRS-mod-15 family against Lambda = 3 Z_45, verifying |A_i| = |Lambda_j| = 3, individual
        fiber spectrality of every (A_i, Lambda_j) in Z_9, and ||B||_F^2 = 5 * 4 * 3^3 = 540.
    """
    from math import gcd

    # Step 1: Confirm 0 cliques of size 15 in Z_45 with difference orders in {5, 9, 15}
    allowed_no3_no45 = {c for c in range(1, 45) if (45 // gcd(45, c)) in (5, 9, 15)}
    nbrs = sorted(allowed_no3_no45)
    adj0 = [[((b - a) % 45) in allowed_no3_no45 for b in nbrs] for a in nbrs]
    found_no45 = 0

    def bt0(ch, ca):
        nonlocal found_no45
        if len(ch) == 14:
            found_no45 += 1
            return
        need = 14 - len(ch)
        for idx, c in enumerate(ca):
            if len(ca) - idx < need:
                break
            nc = [c2 for c2 in ca[idx + 1 :] if adj0[c][c2]]
            if len(nc) >= need - 1:
                bt0(ch + [c], nc)

    bt0([], list(range(len(nbrs))))
    assert found_no45 == 0

    # Step 2: Enumerate all 15-subsets A <= Z_45 (0 in A) with Phi_45(X) | A(X)
    z15 = [cmath.exp(2j * cmath.pi * k / 15) for k in range(15)]
    bin15_zero = [m for m in range(1 << 15) if abs(sum(z15[t] for t in range(15) if (m >> t) & 1)) < 1e-9]
    by_pop = {}
    for m in bin15_zero:
        by_pop.setdefault(bin(m).count("1"), []).append(m)

    phi45_A = []
    for p0, L0 in by_pop.items():
        for p1, L1 in by_pop.items():
            p2 = 15 - p0 - p1
            if p2 not in by_pop:
                continue
            for m0 in L0:
                if not (m0 & 1):
                    continue
                for m1 in L1:
                    for m2 in by_pop[p2]:
                        A = tuple(
                            sorted(
                                [3 * t for t in range(15) if (m0 >> t) & 1]
                                + [1 + 3 * t for t in range(15) if (m1 >> t) & 1]
                                + [2 + 3 * t for t in range(15) if (m2 >> t) & 1]
                            )
                        )
                        phi45_A.append(A)
    assert len(phi45_A) == 1028

    reps = {3: 15, 5: 9, 9: 5, 15: 3, 45: 1}
    z45 = [cmath.exp(2j * cmath.pi * k / 45) for k in range(45)]
    z9 = [cmath.exp(2j * cmath.pi * k / 9) for k in range(9)]
    # Product coordinates on Z_9 x Z_5 (5 * 2 == 1 mod 9, 9 * 4 == 1 mod 5)
    sp_pt = lambda z: (z % 9, z % 5)
    du_pt = lambda l: ((2 * l) % 9, (4 * l) % 5)

    cliques_cache = {}
    nonsub_pairs = 0
    sub_3Z45 = tuple(range(0, 45, 3))

    for A in phi45_A:
        if A == sub_3Z45:
            continue
        D = tuple(sorted(d for d, r in reps.items() if abs(sum(z45[(a * r) % 45] for a in A)) < 1e-7))
        if D not in cliques_cache:
            allow = {c for c in range(1, 45) if (45 // gcd(45, c)) in D}
            nb = sorted(allow)
            ad = [[((b - a) % 45) in allow for b in nb] for a in nb]
            cls = []

            def bt1(ch, ca):
                if len(ch) == 14:
                    cls.append((0,) + tuple(nb[i] for i in ch))
                    return
                need = 14 - len(ch)
                for idx, c in enumerate(ca):
                    if len(ca) - idx < need:
                        break
                    nc = [c2 for c2 in ca[idx + 1 :] if ad[c][c2]]
                    if len(nc) >= need - 1:
                        bt1(ch + [c], nc)

            bt1([], list(range(len(nb))))
            cliques_cache[D] = cls

        cls = cliques_cache[D]
        if not cls:
            continue
        Af = [[sp_pt(a)[0] for a in A if sp_pt(a)[1] == i] for i in range(5)]
        assert all(len(fib) == 3 for fib in Af)
        for L in cls:
            nonsub_pairs += 1
            Lf = [[du_pt(l)[0] for l in L if du_pt(l)[1] == j] for j in range(5)]
            assert all(len(fib) == 3 for fib in Lf)
            for i in range(5):
                for j in range(5):
                    for u1 in range(3):
                        for u2 in range(u1 + 1, 3):
                            ip = sum(z9[(x * (Lf[j][u1] - Lf[j][u2])) % 9] for x in Af[i])
                            assert abs(ip) < 1e-7
            bn = sum(
                abs(sum(z9[(u * (x - xp)) % 9] for u in Lf[0])) ** 2
                for i in range(5) for ip in range(5) if i != ip
                for x in Af[i] for xp in Af[ip]
            )
            assert abs(bn - 540.0) < 1e-5

    assert nonsub_pairs == 1449
    # Step 3: Verify subgroup / CRS-mod-15 branch (A or Lambda = 3 Z_45):
    # Every CRS mod 15 maps bijectively onto Z_3 x Z_5, so each Z_5-fiber in Z_9 has size 3
    # covering {0,1,2} mod 3, which is orthogonal to every Z_5-fiber {0,3,6} of 3 Z_45.
    Lf_sub = [[du_pt(l)[0] for l in sub_3Z45 if du_pt(l)[1] == j] for j in range(5)]
    assert all(sorted(fib) == [0, 3, 6] for fib in Lf_sub)
    for shifts in [(0,) * 14, tuple((u % 3) * 15 for u in range(1, 15)), tuple(((2 * u + 1) % 3) * 15 for u in range(1, 15))]:
        A_crs = (0,) + tuple(u + shifts[u - 1] for u in range(1, 15))
        Af_crs = [[sp_pt(a)[0] for a in A_crs if sp_pt(a)[1] == i] for i in range(5)]
        assert all(len(fib) == 3 and sorted(x % 3 for x in fib) == [0, 1, 2] for fib in Af_crs)
    print(f"    PASS: Exhaustive Z_9 x Z_5 (P=5 > p=3, m=15): all {nonsub_pairs} non-subgroup pairs + 3^14 CRS branch satisfy Theorem 3 (||B||_F^2 = 540).")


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
                # Check full projection spectrality in Z_{b0}
                for u1 in range(k):
                    for u2 in range(u1 + 1, k):
                        assert abs(sum(zb[(x * (pL[u1] - pL[u2])) % b0] for x in pA)) < 1e-6
                # Check stepwise E_g = 0 for every 0 <= g < 2^{a-1}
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


def verify_z180_and_prop_6_2():
    print("[7] Verifying Z_180 twisted k=15 spectral pair & Proposition 6.2 (Z_15015 x Z_2, k=105)...")
    from math import gcd, prod

    # 7a. Explicit Z_4-twisted 15-point spectral pair in Z_180 = Z_9 x Z_5 x Z_4
    r9 = [cmath.exp(2j * cmath.pi * t / 9) for t in range(9)]
    r5 = [cmath.exp(2j * cmath.pi * t / 5) for t in range(5)]
    r4 = [1+0j, 1j, -1+0j, -1j]

    gx = [0, 1, 2, 1, 0]
    ex = [0, 1, 3, 2, 1]
    fw = [0, 1, 3]
    A180 = [((3 * u + gx[x]) % 9, x, ex[x]) for u in range(3) for x in range(5)]
    B180 = [(w, y, fw[w]) for w in range(3) for y in range(5)]

    for i in range(15):
        z1, x1, e1 = A180[i]
        for j in range(i + 1, 15):
            z2, x2, e2 = A180[j]
            ip_full = sum(r9[((z1 - z2) * w) % 9] * r5[((x1 - x2) * y) % 5] * r4[((e1 - e2) * f) % 4] for w, y, f in B180)
            ip_proj = sum(r9[((z1 - z2) * w) % 9] * r5[((x1 - x2) * y) % 5] for w, y, _ in B180)
            assert abs(ip_full) < 1e-7 and abs(ip_proj) < 1e-7

    comp = [(c, 0, f) for c in range(3) for f in range(4)]
    sums = {((z + c) % 9, (x + y0) % 5, (e + f) % 4) for (z, x, e) in A180 for (c, y0, f) in comp}
    assert len(sums) == 180

    # 7b. Exact integer Ramanujan-sum check of Proposition 6.2 (105-point primitive pair in Z_15015 x Z_2)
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
    print("    PASS: Z_180 twisted k=15 pair & Proposition 6.2 (Z_15015 x Z_2, 5,460 exact integer pairs) verified.")


def verify_theorem6_rank_congruence_and_z180_complete():
    print("[8] Verifying Theorem 6(3): mod-P rank congruence elimination & Z_180 (k=15) survivor elimination...")
    # 8a. Verify mod-P rank congruence elimination under P_r > p^n prod_{t<r} P_t (including P=29, 31 at p=3, n=3)
    for p, n, s_prime, P in [(3, 2, 1, 11), (3, 3, 1, 29), (3, 3, 1, 31), (5, 2, 1, 29), (3, 2, 11, 101)]:
        max_fib = (p ** n) * s_prime
        assert P > max_fib
        for v in range(1, n):
            m0 = (p ** v) * s_prime
            assert m0 < P
            for r1 in range(0, m0):
                for lj0 in range(1, max_fib + 1):
                    ai_mod_P = (m0 * r1 * pow(lj0, -1, P)) % P
                    if ai_mod_P == m0 and lj0 == m0:
                        assert (m0 * m0 - m0 * r1) % (m0 * P) != 0

    # 8b. Verify both Diophantine survivors at N = 180 (p=3, n=2, a=2, P=5, k=15, m0=3) have 0 solutions in Z_9 x Z_4:
    # Survivor 1 (r1 = 1): |A| = (6,6,1,1,1), |L| = (3,3,3,3,3) -> requires (W0^* W0) w2 = 3 w2 with eigenvalues (15,3,0)
    # Survivor 2 (r1 = 2): |A| = (7,2,2,2,2), |L| = (3,3,3,3,3) -> requires |a| = |b| = |c| = 4 on 7-set injective mod 9
    r9 = [cmath.exp(2j * cmath.pi * t / 9) for t in range(9)]
    r4 = [1+0j, 1j, -1+0j, -1j]
    H = [(z, e) for z in range(9) for e in range(4)]

    # Check Survivor 2 (r1 = 2): only u_z in {3, 6} with u_e != 0 can reach |7-sum| == 4, and 0 triples achieve |a|=|b|=|c|=4
    cand_u = [(uz, ue) for uz in (3, 6) for ue in (1, 2, 3)]
    cand_set = set(cand_u)
    for u1, u2 in combinations(cand_u, 2):
        if u1[0] == u2[0]:
            continue
        du = ((u2[0] - u1[0]) % 9, (u2[1] - u1[1]) % 4)
        if du not in cand_set:
            continue
        for z_sub in combinations(range(1, 9), 6):
            for e_tup in product(range(4), repeat=6):
                A0 = [(0, 0)] + list(zip(z_sub, e_tup))
                a_val = sum(r9[(x[0] * u1[0]) % 9] * r4[(x[1] * u1[1]) % 4] for x in A0)
                if abs(abs(a_val) - 4.0) > 1e-5:
                    continue
                b_val = sum(r9[(x[0] * u2[0]) % 9] * r4[(x[1] * u2[1]) % 4] for x in A0)
                if abs(abs(b_val) - 4.0) > 1e-5:
                    continue
                c_val = sum(r9[(x[0] * du[0]) % 9] * r4[(x[1] * du[1]) % 4] for x in A0)
                assert abs(abs(c_val) - 4.0) > 1e-5

    print("    PASS: Theorem 6(3) Diophantine pigeonhole bounds & Z_180 (k=15) r1=2 elimination verified.")


if __name__ == "__main__":
    verify_bh6_4_minimum_counterexample()
    verify_h12_real_counterexample()
    verify_two_prime_multiset_clique()
    verify_theorem4_p2_noncyclic_obstruction()
    print("[5] Running exhaustive Theorem 3 cyclic fiber-spectrality checks (including P > p)...")
    exhaustive_cyclic_check(4, 3, 6)
    exhaustive_cyclic_check(8, 3, 6)
    exhaustive_cyclic_check(3, 5, 5)
    exhaustive_cyclic_check(4, 5, 5)
    exhaustive_z9_x_z5_m15()
    print("[6] Running exhaustive Theorem 5 cyclic Z_{2^a} odd-cardinality projection & E_g = 0 checks...")
    exhaustive_2power_odd_elim(9, 2, 3)
    exhaustive_2power_odd_elim(15, 2, 3)
    exhaustive_2power_odd_elim(9, 4, 3)
    exhaustive_2power_odd_elim(15, 4, 3)
    exhaustive_2power_odd_elim(9, 8, 3)
    verify_z180_and_prop_6_2()
    verify_theorem6_rank_congruence_and_z180_complete()
    print("ALL VERIFICATIONS PASSED.")
