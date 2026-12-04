r"""TL_n(δ) acting on (C^2)^{⊗n}: the U_q(sl_2) (XXZ) representation.

With q = -A^2, so that δ = q + q^{-1} = -A^2 - A^{-2}, the generator e_i acts on
the tensor factors i, i+1 by the rank-one operator

    e |00> = 0,   e |11> = 0,
    e |01> = q |01> - |10>,
    e |10> = -|01> + q^{-1} |10>,

which satisfies e^2 = δ e. Placing it on neighbouring factors gives the
Temperley–Lieb relations. For generic q this representation of TL_n is
faithful: it commutes with U_q(sl_2), and by Schur–Weyl–Jimbo duality TL_n
is the full commutant.

Operators are sparse dictionaries ``{(row, col): Laurent}`` on the 2^n basis
states, indexed by integers whose binary digits are the tensor factors.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, Sequence, Tuple

from .laurent import A, Laurent

Q = -(A ** 2)          # q = -A^2
QINV = Q ** -1
Op = Dict[Tuple[int, int], Laurent]


def _bit(s: int, k: int, n: int) -> int:
    return (s >> (n - 1 - k)) & 1


def _flip_pair(s: int, k: int, n: int) -> int:
    return s ^ (1 << (n - 1 - k)) ^ (1 << (n - 2 - k))


def generator(n: int, i: int) -> Op:
    """Matrix of e_i (1 <= i <= n-1) acting on factors i-1, i (0-indexed)."""
    if not 1 <= i <= n - 1:
        raise ValueError(f"e_{i} does not exist for n = {n}")
    k = i - 1
    op: Op = {}
    for s in range(2 ** n):
        b1, b2 = _bit(s, k, n), _bit(s, k + 1, n)
        if b1 == b2:
            continue
        t = _flip_pair(s, k, n)
        diag = Q if (b1, b2) == (0, 1) else QINV
        op[(s, s)] = op.get((s, s), Laurent()) + diag     # column s: e|s> = diag|s> - |t>
        op[(t, s)] = op.get((t, s), Laurent()) + Laurent.const(-1)
    return {k_: v for k_, v in op.items() if v}


def identity(n: int) -> Op:
    return {(s, s): Laurent.const(1) for s in range(2 ** n)}


def matmul(x: Op, y: Op) -> Op:
    by_row: Dict[int, list] = {}
    for (r, c), v in y.items():
        by_row.setdefault(r, []).append((c, v))
    out: Op = {}
    for (r, k), v in x.items():
        for c, w in by_row.get(k, ()):
            out[(r, c)] = out.get((r, c), Laurent()) + v * w
    return {k_: v for k_, v in out.items() if v}


def add(x: Op, y: Op) -> Op:
    out = dict(x)
    for k, v in y.items():
        out[k] = out.get(k, Laurent()) + v
    return {k_: v for k_, v in out.items() if v}


def scale(x: Op, s) -> Op:
    s = Laurent.coerce(s)
    return {k: v * s for k, v in x.items() if v * s}


def from_word(n: int, word: Sequence[int]) -> Op:
    out = identity(n)
    for i in word:
        out = matmul(out, generator(n, i))
    return out


def quantum_trace(x: Op, n: int) -> Laurent:
    r"""Markov trace in this model: :math:`\mathrm{Tr}(K^{\otimes n} x)`, with
    :math:`K = \mathrm{diag}(q, q^{-1})`, which is unnormalised (the value on 1 is δ^n).

    The weight of a basis state with k zeros and n−k ones is q^k q^{-(n-k)}.
    """
    total = Laurent()
    for (r, c), v in x.items():
        if r == c:
            zeros = n - bin(r).count("1")
            total = total + v * Q ** (zeros - (n - zeros))
    return total


def evaluate(x: Op, a_value: Fraction, n: int):
    """Dense matrix (list of lists of Fractions) with A replaced by a rational number."""
    size = 2 ** n
    m = [[Fraction(0)] * size for _ in range(size)]
    for (r, c), v in x.items():
        m[r][c] = v.evaluate(Fraction(a_value))
    return m
