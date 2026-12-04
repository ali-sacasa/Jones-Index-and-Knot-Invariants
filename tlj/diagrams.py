r"""The Temperley–Lieb algebra TL_n(δ) as an algebra of planar diagrams.

A TL_n diagram is a non-crossing perfect matching of 2n points: n on a top
edge (labelled 0..n-1, left to right) and n on a bottom edge (labelled
n..2n-1, left to right). The product ``a * b`` stacks *a* on top of *b*,
identifies the bottom of *a* with the top of *b*, and replaces every closed
loop that appears by a factor δ. The generators

    e_i  (1 <= i <= n-1):  cups and caps joining strands i, i+1, the rest vertical

satisfy the Temperley–Lieb relations

    e_i^2 = δ e_i,    e_i e_{i±1} e_i = e_i,    e_i e_j = e_j e_i  (|i-j| >= 2),

and the diagrams form a basis of dimension the Catalan number C_n.

The coefficients can come from any commutative ring that supports ``+`` and ``*``:
integers, :class:`tlj.laurent.Laurent`, or SymPy expressions.
"""

from __future__ import annotations

from collections import deque
from math import comb
from typing import Dict, Iterator, List, Sequence, Tuple

Diagram = Tuple[int, ...]  # matching: d[p] = partner of point p, points 0..2n-1


# --- diagrams ---------------------------------------------------------------

def identity_diagram(n: int) -> Diagram:
    return tuple([n + i for i in range(n)] + [i for i in range(n)])


def generator_diagram(n: int, i: int) -> Diagram:
    """The diagram of e_i, 1 <= i <= n-1 (joins strands i-1 and i, 0-indexed)."""
    if not 1 <= i <= n - 1:
        raise ValueError(f"e_{i} does not exist in TL_{n}")
    d = list(identity_diagram(n))
    a, b = i - 1, i
    d[a], d[b] = b, a                    # cap on top
    d[n + a], d[n + b] = n + b, n + a    # cup on bottom
    return tuple(d)


def compose(a: Diagram, b: Diagram) -> Tuple[Diagram, int]:
    """Stack *a* on top of *b*. Returns (resulting diagram, number of closed loops)."""
    n = len(a) // 2
    if len(b) != 2 * n:
        raise ValueError("diagrams of different sizes")
    result = [-1] * (2 * n)
    visited_middle = [False] * n

    def walk(layer: str, point: int) -> int:
        """Follow a strand starting at an external point; return the external endpoint
        in the coordinates of the product diagram."""
        while True:
            if layer == "a":
                q = a[point]
                if q < n:                      # reached the top of a: external top
                    return q
                m = q - n                      # middle point m, continue in b (its top)
                visited_middle[m] = True
                layer, point = "b", m
            else:
                q = b[point]
                if q >= n:                     # reached the bottom of b: external bottom
                    return q
                m = q                          # middle point, continue in a (its bottom)
                visited_middle[m] = True
                layer, point = "a", n + m

    for i in range(n):                         # strands starting on top of a
        if result[i] == -1:
            j = walk("a", i)
            result[i], result[j] = j, i
    for i in range(n, 2 * n):                  # strands starting at the bottom of b
        if result[i] == -1:
            j = walk("b", i)
            result[i], result[j] = j, i

    loops = 0
    for m in range(n):                         # leftover middle points lie on closed loops
        if visited_middle[m]:
            continue
        loops += 1
        start = m
        cur = m
        while True:
            visited_middle[cur] = True
            nxt = b[cur]                       # inside b from its top point cur
            assert nxt < n, "closed loop cannot reach an external point"
            visited_middle[nxt] = True
            back = a[n + nxt] - n              # inside a from its bottom point nxt
            cur = back
            if cur == start:
                break
    return tuple(result), loops


def closure_loops(d: Diagram) -> int:
    """Number of loops in the Markov closure (top point i joined to bottom point n+i)."""
    n = len(d) // 2
    seen = [False] * (2 * n)
    loops = 0
    for start in range(2 * n):
        if seen[start]:
            continue
        loops += 1
        p = start
        while not seen[p]:
            seen[p] = True
            q = d[p]
            seen[q] = True
            p = q + n if q < n else q - n      # follow the closing arc
    return loops


def is_noncrossing(d: Diagram) -> bool:
    """Non-crossing with respect to the cyclic boundary order of the rectangle."""
    n = len(d) // 2
    pos = {i: i for i in range(n)}
    pos.update({n + i: 2 * n - 1 - i for i in range(n)})  # bottom read right to left
    arcs = {tuple(sorted((pos[p], pos[d[p]]))) for p in range(2 * n)}
    for (a1, b1) in arcs:
        for (a2, b2) in arcs:
            if a1 < a2 < b1 < b2:
                return False
    return all(d[d[p]] == p and d[p] != p for p in range(2 * n))


def basis(n: int) -> Dict[Diagram, Tuple[int, ...]]:
    """All TL_n diagrams, each with a word in the generators that produces it.

    Built as the closure of {1} under right multiplication by e_1..e_{n-1}.
    """
    one = identity_diagram(n)
    words: Dict[Diagram, Tuple[int, ...]] = {one: ()}
    queue = deque([one])
    gens = [generator_diagram(n, i) for i in range(1, n)]
    while queue:
        d = queue.popleft()
        for i, g in enumerate(gens, start=1):
            prod, _ = compose(d, g)
            if prod not in words:
                words[prod] = words[d] + (i,)
                queue.append(prod)
    return words


def catalan(n: int) -> int:
    return comb(2 * n, n) // (n + 1)


# --- the algebra --------------------------------------------------------------

class TL:
    """An element of TL_n(δ): a formal linear combination of diagrams."""

    __slots__ = ("n", "delta", "terms")

    def __init__(self, n: int, delta, terms: Dict[Diagram, object] | None = None):
        self.n = n
        self.delta = delta
        self.terms: Dict[Diagram, object] = {}
        for d, c in (terms or {}).items():
            if not _is_zero(c):
                self.terms[d] = c

    # constructors
    @classmethod
    def one(cls, n, delta):
        return cls(n, delta, {identity_diagram(n): 1})

    @classmethod
    def e(cls, n, delta, i):
        return cls(n, delta, {generator_diagram(n, i): 1})

    @classmethod
    def from_word(cls, n, delta, word: Sequence[int]):
        x = cls.one(n, delta)
        for i in word:
            x = x * cls.e(n, delta, i)
        return x

    # arithmetic
    def _check(self, other: "TL"):
        if self.n != other.n:
            raise ValueError("elements of different TL_n")

    def __add__(self, other):
        if not isinstance(other, TL):
            other = TL.one(self.n, self.delta).scale(other)
        self._check(other)
        out = dict(self.terms)
        for d, c in other.terms.items():
            out[d] = out[d] + c if d in out else c
        return TL(self.n, self.delta, out)

    __radd__ = __add__

    def scale(self, s):
        return TL(self.n, self.delta, {d: s * c for d, c in self.terms.items()})

    def __neg__(self):
        return self.scale(-1)

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        if not isinstance(other, TL):
            return self.scale(other)
        self._check(other)
        out: Dict[Diagram, object] = {}
        for d1, c1 in self.terms.items():
            for d2, c2 in other.terms.items():
                d, loops = compose(d1, d2)
                c = c1 * c2 * (self.delta ** loops if loops else 1)
                out[d] = out[d] + c if d in out else c
        return TL(self.n, self.delta, out)

    def __rmul__(self, s):
        return self.scale(s)

    def __eq__(self, other):
        if not isinstance(other, TL):
            return NotImplemented
        return self.n == other.n and (self - other).terms == {}

    def __repr__(self):
        return f"TL_{self.n}({len(self.terms)} terms)"


def _is_zero(c) -> bool:
    try:
        return c == 0 or (hasattr(c, "is_zero") and c.is_zero() is True)
    except Exception:
        return False


def tl_relations_hold(n: int, delta) -> bool:
    """Check e_i^2 = δe_i, e_i e_{i±1} e_i = e_i and far commutativity in TL_n(δ)."""
    e = {i: TL.e(n, delta, i) for i in range(1, n)}
    for i in range(1, n):
        if e[i] * e[i] != e[i].scale(delta):
            return False
        for j in range(1, n):
            if abs(i - j) == 1 and e[i] * e[j] * e[i] != e[i]:
                return False
            if abs(i - j) >= 2 and e[i] * e[j] != e[j] * e[i]:
                return False
    return True


def all_diagrams_noncrossing(n: int) -> List[bool]:
    return [is_noncrossing(d) for d in basis(n)]


def iter_basis(n: int) -> Iterator[Diagram]:
    yield from basis(n)
