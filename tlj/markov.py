r"""Markov trace, trace form and Gram determinants on TL_n(δ).

**Markov trace.** Close a diagram by joining top point i to bottom point i and
count loops c(d). The unnormalised Markov trace is τ(d) = δ^{c(d)}, so τ(1) = δ^n,
and the normalised trace is tr = δ^{-n} τ. It satisfies the Markov property
tr(x e_n) = δ^{-1} tr(x) for x ∈ TL_n ⊂ TL_{n+1}.

**Trace form.** With the anti-involution d ↦ d* (reflect a diagram in a
horizontal line), ⟨x, y⟩ = τ(x* y) is a symmetric bilinear form. In the diagram
basis its Gram matrix is

    G_n(δ)_{a,b} = δ^{m(a,b)},

where m(a, b) counts the loops of the *meander* obtained by stacking a* on b and
closing. The trace tr is positive on TL_n(δ) iff G_n(δ) is positive semi-definite.

**Gram determinant** (Di Francesco–Golinelli–Guitter, the "meander determinant"):

    det G_n(δ) = ∏_{j=1}^{n} Δ_j(δ)^{a_{n,j}},
    a_{n,j} = C(2n, n-j) − 2 C(2n, n-j-1) + C(2n, n-j-2),

with Δ_j the Chebyshev polynomials Δ_0 = 1, Δ_1 = δ, Δ_{j+1} = δΔ_j − Δ_{j-1}, so that
Δ_j(2 cos θ) = sin((j+1)θ) / sin θ.
"""

from __future__ import annotations

from functools import lru_cache
from math import comb
from typing import Dict, List, Tuple

from . import diagrams as D


def star(d: D.Diagram) -> D.Diagram:
    """Reflect a diagram top ↔ bottom."""
    n = len(d) // 2
    flip = lambda p: p + n if p < n else p - n  # noqa: E731
    return tuple(flip(d[flip(p)]) for p in range(2 * n))


def trace_exponent(d: D.Diagram) -> int:
    """c(d): loops of the Markov closure, so τ(d) = δ^{c(d)}."""
    return D.closure_loops(d)


@lru_cache(maxsize=None)
def ordered_basis(n: int) -> Tuple[D.Diagram, ...]:
    return tuple(D.basis(n))


@lru_cache(maxsize=None)
def meander_exponents(n: int) -> Tuple[Tuple[int, ...], ...]:
    """Integer matrix m(a, b) with G_n(δ)_{a,b} = δ^{m(a,b)}."""
    B = ordered_basis(n)
    rows = []
    for a in B:
        sa = star(a)
        row = []
        for b in B:
            prod, loops = D.compose(sa, b)
            row.append(loops + D.closure_loops(prod))
        rows.append(tuple(row))
    return tuple(rows)


def gram_matrix(n: int, delta):
    """G_n(δ) with δ substituted (any ring element supporting ``**``)."""
    return [[delta ** e for e in row] for row in meander_exponents(n)]


def chebyshev(j: int, delta):
    """Δ_j(δ): Δ_0 = 1, Δ_1 = δ, Δ_{j+1} = δ Δ_j − Δ_{j-1}."""
    a, b = 1, delta
    if j == 0:
        return a
    for _ in range(j - 1):
        a, b = b, delta * b - a
    return b


def meander_exponent_a(n: int, j: int) -> int:
    c = lambda k: comb(2 * n, k) if 0 <= k <= 2 * n else 0  # noqa: E731
    return c(n - j) - 2 * c(n - j - 1) + c(n - j - 2)


def gram_determinant_formula(n: int, delta):
    out = 1
    for j in range(1, n + 1):
        out = out * chebyshev(j, delta) ** meander_exponent_a(n, j)
    return out


def gram_determinant_degree(n: int) -> int:
    """Degree of det G_n as a polynomial in δ (from the formula)."""
    return sum(j * meander_exponent_a(n, j) for j in range(1, n + 1))


# --- determinants modulo a prime, via FLINT -----------------------------------

def gram_det_mod_p(n: int, delta: int, p: int) -> int:
    import flint

    exps = meander_exponents(n)
    size = len(exps)
    pw: Dict[int, int] = {}
    flat: List[int] = []
    for row in exps:
        for e in row:
            if e not in pw:
                pw[e] = pow(delta, e, p)
            flat.append(pw[e])
    return int(flint.nmod_mat(size, size, flat, p).det())


def formula_mod_p(n: int, delta: int, p: int) -> int:
    out = 1
    for j in range(1, n + 1):
        out = out * pow(chebyshev(j, delta) % p, meander_exponent_a(n, j), p) % p
    return out
