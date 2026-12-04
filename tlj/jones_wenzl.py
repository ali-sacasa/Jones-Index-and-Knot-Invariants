r"""Jones–Wenzl idempotents.

In TL_k(δ), whenever Δ_1, …, Δ_{k-1} ≠ 0, there is a unique p_k with

    p_k^2 = p_k,   e_i p_k = p_k e_i = 0  (1 ≤ i ≤ k−1),   p_k − 1 ∈ ⟨e_1, …, e_{k−1}⟩,

given by Wenzl's recursion

    p_1 = 1,    p_{k+1} = p_k − (Δ_{k−1} / Δ_k) · p_k e_k p_k,

where p_k is viewed in TL_{k+1} by adding a vertical strand on the right. Its
unnormalised Markov trace is τ(p_k) = Δ_k(δ), so tr(p_k) = Δ_k(δ) / δ^k.

This is the heart of Jones' rigidity: p_k is a self-adjoint idempotent, so a
positive trace must satisfy tr(p_k) = tr(p_k^* p_k) ≥ 0, i.e. Δ_k(δ) ≥ 0 for every
k where p_k exists. For δ = 2cos θ with 0 < θ < π/2 this forces θ = π/m.
"""

from __future__ import annotations

from typing import Callable

from . import diagrams as D
from .markov import chebyshev


def embed(x: D.TL) -> D.TL:
    """TL_k → TL_{k+1}: add a vertical strand on the right."""
    k = x.n
    out = {}
    for d, c in x.terms.items():
        new = [0] * (2 * (k + 1))
        for p in range(2 * k):
            q = d[p]
            p2 = p if p < k else p + 1
            q2 = q if q < k else q + 1
            new[p2] = q2
        new[k], new[2 * k + 1] = 2 * k + 1, k
        out[tuple(new)] = c
    return D.TL(k + 1, x.delta, out)


def jones_wenzl(k: int, delta, simplify: Callable = lambda c: c) -> D.TL:
    """p_k ∈ TL_k(δ). ``simplify`` is applied to every coefficient (e.g. sympy.cancel)."""
    p = D.TL.one(1, delta)
    for j in range(1, k):
        p = embed(p)
        coeff = chebyshev(j - 1, delta) / chebyshev(j, delta)
        e = D.TL.e(j + 1, delta, j)
        p = p - (p * e * p).scale(coeff)
        p = D.TL(p.n, delta, {d: simplify(c) for d, c in p.terms.items()})
    return p


def markov_trace_unnormalised(x: D.TL):
    """τ(x) = Σ c_d δ^{c(d)}."""
    total = 0
    for d, c in x.terms.items():
        total = total + c * x.delta ** D.closure_loops(d)
    return total
