# The Jones Index and Knot Invariants via Markov Traces

**Sebastián Alí Sacasa Céspedes** — Universidad de Costa Rica

> **Work in progress.** Milestones 1–2 are complete; the braid group and the Jones polynomial (milestone 3) and the accompanying note (milestone 4) are next.

One thread runs through this repository: the **Markov trace on the Temperley–Lieb algebras** $TL_n(\delta)$.

- **Positivity** of the trace is only possible for $\delta \in \lbrace 2\cos(\pi/m) : m \ge 3\rbrace \cup [2, \infty)$. Since every II₁ subfactor produces such a trace through Jones' basic construction, its index $\delta^2$ is quantised: $[M:N] \in \lbrace 4\cos^2(\pi/m)\rbrace \cup [4, \infty)$.
- **The same trace**, composed with a representation of the braid group, gives the **Jones polynomial** of the closed braid *(milestone 3)*.

Every computation is **exact**: Laurent polynomials, rationals, real quadratic fields, and modular determinants via FLINT. There is no floating point anywhere.

---

## Status

| | Milestone | State |
|---|---|---|
| 1 | $TL_n(\delta)$ in two models that check each other: planar diagrams and the $U_q(\mathfrak{sl}_2)$ representation on $(\mathbb{C}^2)^{\otimes n}$ | ✅ |
| 2 | Markov trace, Gram determinants, Jones–Wenzl idempotents, index rigidity | ✅ |
| 3 | Braids → Jones polynomial; knots up to 8 crossings and links, checked against KnotInfo/LinkInfo | ⏳ |
| 4 | Note: *The Jones index and knot invariants via Markov traces* | ⏳ |

## What is verified so far

**Milestone 1 — the algebra.**
- $\dim TL_n = C_n$ (Catalan) for $n \le 7$.
- The Temperley–Lieb relations hold in both models, with $\delta$ symbolic.
- The diagram → matrix map is a well-defined homomorphism.
- The representation on $(\mathbb{C}^2)^{\otimes n}$ is faithful for generic $q$.
- Closing a diagram ($\delta^{\#\text{loops}}$) agrees with the quantum trace $\mathrm{Tr}(K^{\otimes n}\,\cdot)$.

**Milestone 2 — index rigidity (part (a) of Jones' theorem).**
- **Markov trace.** It satisfies the trace property and the Markov property $\mathrm{tr}(x e_n) = \delta^{-1}\mathrm{tr}(x)$.
- **Jones–Wenzl idempotents** $p_1, \dots, p_5$, with $\delta$ symbolic. They are idempotent, self-adjoint and killed by every $e_i$, with $\tau(p_k) = \Delta_k(\delta)$ (Chebyshev).
- **Meander determinant.** The formula $\det G_n(\delta) = \prod_j \Delta_j(\delta)^{a_{n,j}}$ is verified two ways:
  - exactly over $\mathbb{Z}$ for $n \le 7$;
  - as a polynomial identity modulo two Mersenne primes, at $\deg + 1$ points, up to degree $3003$.
- **Exact inertia of the trace form** in $\mathbb{Q}(\sqrt d)$:
  - positive semi-definite at $\delta = 1, \sqrt 2, \tfrac{1+\sqrt5}{2}, \sqrt 3$ for every $n \le 7$;
  - positive definite for $\delta \ge 2$;
  - in each gap $(2\cos\tfrac{\pi}{m}, 2\cos\tfrac{\pi}{m+1})$, indefinite from exactly $n = m$ on.
- **The subfactor picture.** At $\delta = 2\cos(\pi/m)$, the rank of the trace form equals $\sum_v (\#\text{paths in } A_{m-1})^2$, which is the dimension of the path algebra of the principal graph $A_{m-1}$.

## Running

```bash
pip install -e ".[dev]"
pytest -q -m "not slow"     # ~30 s
pytest -q -m slow           # exact computations at n = 7, ~5 min
```

```
tlj/laurent.py      exact Laurent polynomials in A (δ = −A² − A⁻²)
tlj/diagrams.py     TL_n(δ) as planar diagrams
tlj/matrices.py     TL_n acting on (C²)^⊗n, q = −A²
tlj/markov.py       Markov trace, trace form, meander determinant
tlj/jones_wenzl.py  Jones–Wenzl idempotents
tlj/quadratic.py    exact arithmetic in Q(√d) and exact inertia
tlj/linalg.py       exact rank and determinant over Q
```

## References

- V. F. R. Jones, *Index for subfactors*, Invent. Math. **72** (1983), 1–25.
- V. F. R. Jones, *A polynomial invariant for knots via von Neumann algebras*, Bull. Amer. Math. Soc. **12** (1985), 103–111.
- H. Wenzl, *On sequences of projections*, C. R. Math. Rep. Acad. Sci. Canada **9** (1987), 5–9.
- F. M. Goodman, P. de la Harpe, V. F. R. Jones, *Coxeter Graphs and Towers of Algebras*, MSRI Publ. **14**, Springer (1989).
- P. Di Francesco, O. Golinelli, E. Guitter, *Meanders and the Temperley–Lieb algebra*, Comm. Math. Phys. **186** (1997), 1–59.
- L. H. Kauffman, *State models and the Jones polynomial*, Topology **26** (1987), 395–407.
- C. Livingston, A. H. Moore, *KnotInfo* and *LinkInfo*, knotinfo.math.indiana.edu (used as reference data in milestone 3).

---

## License and citation

© 2026 Sebastián Alí Sacasa Céspedes. **Free for research, teaching and personal use. Commercial use requires a licence.**

| What | Licence |
|---|---|
| Source code | [PolyForm Noncommercial 1.0.0](LICENSE) |
| README and the note (`note/`, coming in milestone 4) | [CC BY-NC-ND 4.0](LICENSE-DOCS) |

You may read, run, share and cite this work for any non-commercial purpose, with attribution. Any commercial use needs a separate licence from the author(s), including use inside a company product or service, paid consulting, or redistribution of the written material. See [COMMERCIAL.md](COMMERCIAL.md); enquiries to sebastian.sacasa@ucr.ac.cr.

To cite it, use GitHub's **"Cite this repository"** button, which reads [`CITATION.cff`](CITATION.cff).
