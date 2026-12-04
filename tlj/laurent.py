"""Exact Laurent polynomials in one variable with rational coefficients.

The Kauffman bracket and the Temperley–Lieb structure constants live in
Z[A, A^-1]. A small dedicated class keeps every computation exact and fast,
with no floating point and no general-purpose computer algebra in the inner loops.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, Iterable, Union

Number = Union[int, Fraction]


class Laurent:
    """An element of Q[x, x^-1], stored as a sparse dictionary ``{exponent: coefficient}``."""

    __slots__ = ("c",)

    def __init__(self, coeffs: Dict[int, Number] | None = None):
        self.c: Dict[int, Fraction] = {}
        if coeffs:
            for k, v in coeffs.items():
                v = Fraction(v)
                if v:
                    self.c[int(k)] = v

    # --- constructors ---------------------------------------------------------
    @classmethod
    def const(cls, a: Number) -> "Laurent":
        return cls({0: a})

    @classmethod
    def mono(cls, k: int, a: Number = 1) -> "Laurent":
        return cls({k: a})

    @staticmethod
    def coerce(x) -> "Laurent":
        return x if isinstance(x, Laurent) else Laurent.const(x)

    # --- arithmetic -----------------------------------------------------------
    def __add__(self, other):
        other = Laurent.coerce(other)
        out = dict(self.c)
        for k, v in other.c.items():
            out[k] = out.get(k, 0) + v
        return Laurent(out)

    __radd__ = __add__

    def __neg__(self):
        return Laurent({k: -v for k, v in self.c.items()})

    def __sub__(self, other):
        return self + (-Laurent.coerce(other))

    def __rsub__(self, other):
        return Laurent.coerce(other) - self

    def __mul__(self, other):
        other = Laurent.coerce(other)
        out: Dict[int, Fraction] = {}
        for k1, v1 in self.c.items():
            for k2, v2 in other.c.items():
                out[k1 + k2] = out.get(k1 + k2, 0) + v1 * v2
        return Laurent(out)

    __rmul__ = __mul__

    def __pow__(self, n: int):
        if n < 0:
            if len(self.c) != 1:
                raise ValueError("only monomials are invertible in a Laurent ring")
            (k, v), = self.c.items()
            return Laurent({k * n: Fraction(1) / v ** (-n)})
        out = Laurent.const(1)
        base = self
        while n:
            if n & 1:
                out = out * base
            base = base * base
            n >>= 1
        return out

    # --- comparison and inspection --------------------------------------------
    def __eq__(self, other):
        try:
            other = Laurent.coerce(other)
        except Exception:
            return NotImplemented
        return self.c == other.c

    def __hash__(self):
        return hash(tuple(sorted(self.c.items())))

    def __bool__(self):
        return bool(self.c)

    def is_zero(self) -> bool:
        return not self.c

    def exponents(self) -> Iterable[int]:
        return sorted(self.c)

    def substitute_power(self, m: int) -> "Laurent":
        """x -> x^m (m may be negative)."""
        return Laurent({k * m: v for k, v in self.c.items()})

    def divide_exponents(self, d: int) -> "Laurent":
        """x^k -> x^(k/d); requires every exponent divisible by d."""
        if any(k % d for k in self.c):
            raise ValueError(f"exponents not divisible by {d}: {sorted(self.c)}")
        return Laurent({k // d: v for k, v in self.c.items()})

    def evaluate(self, x):
        return sum(v * x ** k for k, v in self.c.items())

    def __repr__(self):
        if not self.c:
            return "0"
        terms = []
        for k in sorted(self.c):
            v = self.c[k]
            terms.append(f"{v}" if k == 0 else f"{v}*x^{k}")
        return " + ".join(terms)


A = Laurent.mono(1)
"""The Kauffman variable A."""

DELTA = -(A ** 2) - A ** -2
"""Loop value delta = -A^2 - A^-2 of the Kauffman bracket."""
