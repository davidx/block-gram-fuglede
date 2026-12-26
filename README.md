# Block-Gram Energy Quantization for Fuglede's Conjecture

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25637946.svg)](https://doi.org/10.5281/zenodo.25637946)


**Author:** David E. Andersen (December 2026)  
**Repository:** `https://github.com/davidx/block-gram-fuglede`  
**DOI:** [10.5281/zenodo.25637946](https://doi.org/10.5281/zenodo.25637946)

Companion manuscript and zero-dependency Python verification scripts studying fiber decompositions and coordinate elimination for spectral pairs in finite abelian and cyclic product groups $H \times \mathbb{Z}_P$ and $\mathbb{Z}_{b_0} \times \mathbb{Z}_{2^a}$, with applications to Fuglede's spectral-set conjecture on $\mathbb{Z}_{p^n 2^a m}$.

## Summary of Main Results

- **Theorem 1 (Block-Gram energy quantization):** For an odd prime $P \ge 3$ with $\gcd(P, \exp(H)) = 1$ and an $m$-point spectral pair $(A, \Lambda)$ in $H \times \mathbb{Z}_P$ ($m = P m_0$), proves the spectral gap $m D_j - D_j^2 = \Delta$ with no eigenvalues of $D_j$ in $[m/2, m)$, the orthogonal splitting $\mathbb{C}^m = V_1 \oplus V_0$ ($V_0 = \ker B$), Frobenius norm quantization $\|B\|_F^2 = P(P-1)m_0^2 r_1$ ($r_1 \in \{0, \dots, m_0\}$), the fiber-size Diophantine rank system $|A_i|\,|\Lambda_j| = m_0(r_1 + P s_{i,j})$, and disjoint-support localization ($P m_0 \le |H|$ whenever $V_0 \ne \{0\}$).
- **Theorem 2 (Non-cyclic intermediate-rank threshold at $P = 3$):** Proves $r_1 \in \{0, 2\}$ universally at $m = 6$ ($m_0 = 2$, excluding intermediate rank $r_1 = 1$) over every finite abelian group $H$ with $3 \nmid \exp(H)$, and constructs explicit intermediate-rank ($0 < r_1 < m_0$) examples at $m = 12$ in $\mathbb{Z}_4^8 \times \mathbb{Z}_3$ ($r_1 = 2 < 4$, $\|B\|_F^2 = 192$, minimal among $m = 3 m_0$ with $3 \nmid m_0$; leaving $m = 9$ with $3 \mid m_0$ open) via $BH(6,4)$ and at $m = 24$ in $\mathbb{Z}_2^{16} \times \mathbb{Z}_3$ ($r_1 = 4 < 8$, $\|B\|_F^2 = 1536$, without claiming minimality over $2$-groups) via $H_{12}$.
- **Theorem 3 (Prime-power fiber spectrality):** For distinct primes $p \ne P$ (allowing $P = 2$ and $P > p$) and $a \ge 1$, every $(P m_0)$-point spectral pair in $\mathbb{Z}_{p^a} \times \mathbb{Z}_P$ satisfies $\gcd(P, m_0) = 1$, $|A_i| = |\Lambda_j| = m_0$, and fiberwise spectrality of every $(A_i, \Lambda_j)$ in $\mathbb{Z}_{p^a}$.
- **Theorem 4 (Non-cyclic parity obstruction at $P = 2$):** Establishes universal mod-$2$ projection injectivity for odd-size spectral pairs in $H \times \mathbb{Z}_{2^a}$ ($|H|$ odd), $k = 3$ rigidity at $a = 1$, and unconditional odd-cardinality $\mathbb{Z}_{2^a}$-elimination on $\mathbb{Z}_p^2 \times \mathbb{Z}_{2^a}$ ($p$ odd prime, $a \ge 1$), while exhibiting an explicit $9$-point spectral pair in $\mathbb{Z}_3^5 \times \mathbb{Z}_2$ whose projections onto $\mathbb{Z}_3^5$ are injective and individually spectral (and tiling) via $2$-dimensional $\mathbb{F}_3$-subspace spectra $\Sigma_X, \Sigma_L$ yet fail joint orthogonality ($\|B_{0,1}\|_F^2 = 54$).
- **Theorem 5 (Cyclic dyadic coordinate elimination):** Proves unconditional odd-cardinality $\mathbb{Z}_{2^a}$-coordinate elimination across three cyclic product families: $\mathbb{Z}_{p^n} \times \mathbb{Z}_{2^a} \to \mathbb{Z}_{p^n}$, saturated cofactor extensions $\mathbb{Z}_{q^n} \times \mathbb{Z}_s \times \mathbb{Z}_{2^a} \to \mathbb{Z}_{q^n} \times \mathbb{Z}_s$ ($k = s$), and $\mathbb{Z}_{pq} \times \mathbb{Z}_{2^a} \to \mathbb{Z}_{pq}$ (leaving the remaining pinned cyclic family open in Conjecture 6.3).
- **Theorem 6 (Spectral-to-tiling on $\mathbb{Z}_{p^n t}$ and $\mathbb{Z}_{p^n 2^a m}$ under $p > 2^{a-1}$):** Removes Uyar's $2^{v_2(t)} < p$ condition on $\mathbb{Z}_{p^n t}$ at prime-power sizes $k = p^v$, lowers Uyar's $q = 2$ threshold on $\mathbb{Z}_{p^n 2^a m}$ (for odd square-free $m$ coprime to $p$) from $p > 2^a$ to $p > 2^{a-1}$ across all even and nearly all odd sizes (unlocking $\mathbb{Z}_{3^n \cdot 4 \cdot m}$, $\mathbb{Z}_{5^n \cdot 8 \cdot m}$, $\mathbb{Z}_{7^n \cdot 8 \cdot m}$, and $\mathbb{Z}_{11^n \cdot 16 \cdot m}$, with cases $p \nmid k$, $\gcd(k,m) = 1$, and $p^n \mid k$ proved across both parities of $k$ for all $a \ge 1$), and establishes Fuglede's conjecture unconditionally across all cardinalities on $\mathbb{Z}_{p^n 2^a m}$ (for odd square-free $m$ coprime to $p$) whenever $p > 2^{a-1}$ and the prime factors $P_1 < \dots < P_\ell$ of $m$ satisfy $P_r > p^n \prod_{t<r} P_t$.
- **Propositions 6.1–6.2 & Conjecture 6.3 (Pinned-slice reduction and primitive period-free construction):** Proposition 6.1 reduces the unrestricted pinned slice $k = p^v s$ ($1 \le v \le n-1$, $s > 1$) via subgroup quotienting to primitive pairs free of prime-order periods; Proposition 6.2 constructs an explicit $105$-point primitive spectral pair in $\mathbb{Z}_{15015} \times \mathbb{Z}_2$ having no prime-order $(15015/r, 0)$-period prior to stripping unsaturated primes $11, 13 \nmid 105$ (while still projecting to a spectral pair in $\mathbb{Z}_{15015}$); and Conjecture 6.3 isolates pinned-slice cyclic dyadic elimination on $\mathbb{Z}_{p^n s} \times \mathbb{Z}_{2^a}$ ($p > 2^{a-1}$).

## Computational Verification

Both verification suites use only the Python 3 standard library (no external dependencies). Run all checks with `assert` active (do not pass `-O`):

```bash
python3 verify_block_gram.py && python3 verify_theorems.py
```

Verify file integrity checksums with:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

## Repository Structure

```text
block-gram-fuglede/
├── CITATION.cff
├── LICENSE
├── README.md
├── SHA256SUMS.txt
├── SHA256SUMS.txt.ots
├── paper/
│   ├── manuscript.pdf
│   ├── manuscript.pdf.ots
│   └── manuscript.tex
├── verify_block_gram.py
└── verify_theorems.py
```

## License

Released under the [MIT License](LICENSE).

## Citation

```bibtex
@misc{andersen2026blockgram,
  author       = {Andersen, David E.},
  title        = {Block-Gram Energy Quantization for Fuglede's Conjecture},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25637946},
  url          = {https://doi.org/10.5281/zenodo.25637946}
}
```
