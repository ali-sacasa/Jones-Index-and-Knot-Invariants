r"""Exact arithmetic in real quadratic fields Q(√d), and exact inertia of symmetric matrices.

The critical values δ = 2cos(π/m) for m = 3, 4, 5, 6 are

    1,  √2,  (1 + √5)/2,  √3,

all in real quadratic fields. Exact arithmetic there lets us decide positivity
of Gram matrices *exactly* at the critical values, where they are singular and
floating point is least trustworthy.
"""

from __future__ import annotations

from fractions import Fraction
from typing import List, Sequence, Tuple


class QuadraticNumber:
    """a + b√d with a, b ∈ Q and d > 1 a fixed squarefree integer (d = 1 means Q)."""

    __slots__ = ("a", "b", "d")

    def __init__(self, a, b=0, d: int = 1):
        self.a, self.b, self.d = Fraction(a), Fraction(b), d
        if d == 1 and self.b:
            self.a, self.b = self.a + self.b, Fraction(0)

    def _lift(self, x) -> "QuadraticNumber":
        if isinstance(x, QuadraticNumber):
            if x.d != self.d and x.b and self.b:
                raise ValueError("different quadratic fields")
            return x if x.d == self.d or not x.b else QuadraticNumber(x.a, x.b, x.d)
        return QuadraticNumber(x, 0, self.d)

    def __add__(self, o):
        o = self._lift(o)
        return QuadraticNumber(self.a + o.a, self.b + o.b, max(self.d, o.d))

    __radd__ = __add__

    def __neg__(self):
        return QuadraticNumber(-self.a, -self.b, self.d)

    def __sub__(self, o):
        return self + (-self._lift(o))

    def __rsub__(self, o):
        return self._lift(o) - self

    def __mul__(self, o):
        o = self._lift(o)
        d = max(self.d, o.d)
        return QuadraticNumber(self.a * o.a + d * self.b * o.b, self.a * o.b + self.b * o.a, d)

    __rmul__ = __mul__

    def conj(self):
        return QuadraticNumber(self.a, -self.b, self.d)

    def norm(self) -> Fraction:
        return self.a * self.a - self.d * self.b * self.b

    def __truediv__(self, o):
        o = self._lift(o)
        n = o.norm()
        if n == 0:
            raise ZeroDivisionError
        num = self * o.conj()
        return QuadraticNumber(num.a / n, num.b / n, max(self.d, o.d))

    def __pow__(self, k: int):
        out = QuadraticNumber(1, 0, self.d)
        base = self
        while k:
            if k & 1:
                out = out * base
            base = base * base
            k >>= 1
        return out

    def is_zero(self) -> bool:
        return self.a == 0 and self.b == 0

    def sign(self) -> int:
        """Exact sign of a + b√d."""
        if self.b == 0 or self.d == 1:
            return (self.a > 0) - (self.a < 0)
        sa, sb = (self.a > 0) - (self.a < 0), (self.b > 0) - (self.b < 0)
        if sa == 0:
            return sb
        if sb == 0 or sa == sb:
            return sa
        # opposite signs: compare a^2 with d b^2
        diff = self.a * self.a - self.d * self.b * self.b
        return sa if diff > 0 else (-sa if diff < 0 else 0)

    def __float__(self):
        return float(self.a) + float(self.b) * self.d ** 0.5

    def __eq__(self, o):
        try:
            return (self - o).is_zero()
        except ValueError:
            return False

    def __repr__(self):
        return f"{self.a} + {self.b}√{self.d}" if self.b else f"{self.a}"


def critical_delta(m: int) -> QuadraticNumber:
    """2cos(π/m) exactly, for m ∈ {2, 3, 4, 6} ∪ {5} (and ∞ ↦ 2 via m = 0)."""
    table = {
        0: QuadraticNumber(2),
        2: QuadraticNumber(0),
        3: QuadraticNumber(1),
        4: QuadraticNumber(0, 1, 2),
        5: QuadraticNumber(Fraction(1, 2), Fraction(1, 2), 5),
        6: QuadraticNumber(0, 1, 3),
    }
    return table[m]


def inertia(matrix: Sequence[Sequence]) -> Tuple[int, int, int]:
    """Exact (n_+, n_0, n_−) of a symmetric matrix, by symmetric Gaussian elimination.

    Uses only congruence transformations, so Sylvester's law of inertia applies.
    Entries must support +, −, *, / and ``sign()`` (QuadraticNumber), or be Fractions.
    """
    m: List[List] = [list(row) for row in matrix]
    sign = lambda x: x.sign() if hasattr(x, "sign") else ((x > 0) - (x < 0))  # noqa: E731
    is_zero = lambda x: sign(x) == 0  # noqa: E731
    pos = neg = 0
    n = len(m)
    alive = list(range(n))
    while alive:
        piv = next((i for i in alive if not is_zero(m[i][i])), None)
        if piv is None:
            # all remaining diagonal entries vanish
            off = next(((i, j) for i in alive for j in alive if i < j and not is_zero(m[i][j])), None)
            if off is None:
                break  # remaining block is zero
            i, j = off
            # replace row/col i by i + j: new diagonal = 2 m[i][j] ≠ 0
            for k in alive:
                m[i][k] = m[i][k] + m[j][k]
            for k in alive:
                m[k][i] = m[k][i] + m[k][j]
            continue
        s = sign(m[piv][piv])
        pos += s > 0
        neg += s < 0
        pv = m[piv][piv]
        rest = [i for i in alive if i != piv]
        for i in rest:
            if is_zero(m[i][piv]):
                continue
            f = m[i][piv] / pv
            for j in rest:
                if not is_zero(m[piv][j]):
                    m[i][j] = m[i][j] - f * m[piv][j]
        alive = rest
    return pos, n - pos - neg, neg
