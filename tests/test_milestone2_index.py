"""Milestone 2: Markov trace, Gram determinants, Jones–Wenzl idempotents and index rigidity."""

from fractions import Fraction

import flint
import pytest
import sympy as sp

from tlj import diagrams as D
from tlj import jones_wenzl as JW
from tlj import markov as Mk
from tlj.laurent import DELTA
from tlj.quadratic import QuadraticNumber as QN
from tlj.quadratic import critical_delta, inertia

DELTA_SYM = sp.Symbol("delta")
P1, P2 = (1 << 61) - 1, (1 << 31) - 1  # Mersenne primes


def tau(x: D.TL):
    return JW.markov_trace_unnormalised(x)


# --- the Markov trace ------------------------------------------------------------

@pytest.mark.parametrize("n", range(1, 6))
def test_trace_property(n):
    B = list(D.basis(n))
    for a in B[:10]:
        for b in B[:10]:
            x, y = D.TL(n, DELTA, {a: 1}), D.TL(n, DELTA, {b: 1})
            assert tau(x * y) == tau(y * x)


@pytest.mark.parametrize("n", range(1, 6))
def test_markov_property(n):
    """tr(x e_n) = δ^{-1} tr(x) for x ∈ TL_n ⊂ TL_{n+1}; in unnormalised form
    τ_{n+1}(x e_n) = τ_n(x)."""
    for d in D.basis(n):
        x = D.TL(n, DELTA, {d: 1})
        assert tau(JW.embed(x) * D.TL.e(n + 1, DELTA, n)) == tau(x)
        assert tau(JW.embed(x)) == tau(x) * DELTA


@pytest.mark.parametrize("n", range(1, 6))
def test_star_is_an_anti_involution(n):
    B = list(D.basis(n))
    for a in B[:12]:
        assert Mk.star(Mk.star(a)) == a
        for b in B[:12]:
            ab, la = D.compose(a, b)
            ba, lb = D.compose(Mk.star(b), Mk.star(a))
            assert ba == Mk.star(ab) and la == lb


@pytest.mark.parametrize("n", range(1, 7))
def test_gram_matrix_is_the_trace_form(n):
    E = Mk.meander_exponents(n)
    B = Mk.ordered_basis(n)
    assert all(E[i][j] == E[j][i] for i in range(len(B)) for j in range(len(B)))
    assert all(E[i][i] == n for i in range(len(B)))          # τ(d* d) = δ^n
    for i, a in enumerate(B[:8]):
        for j, b in enumerate(B[:8]):
            x = D.TL(n, DELTA, {Mk.star(a): 1}) * D.TL(n, DELTA, {b: 1})
            assert tau(x) == DELTA ** E[i][j]


# --- Gram determinants: the meander determinant formula --------------------------

@pytest.mark.parametrize("n", range(1, 8))
def test_gram_determinant_exact_over_the_integers(n):
    E = Mk.meander_exponents(n)
    size = len(E)
    for dv in (-3, -2, -1, 0, 1, 2, 3):
        M = flint.fmpz_mat(size, size, [dv ** e for row in E for e in row])
        assert int(M.det()) == Mk.gram_determinant_formula(n, dv)


@pytest.mark.parametrize("n", range(1, 7))
def test_gram_determinant_polynomial_identity_mod_p(n):
    """det G_n(δ) and the product formula are polynomials of degree ≤ n·C_n. Agreement
    at deg+1 points modulo a prime proves the identity modulo that prime."""
    deg = n * D.catalan(n)
    for p in (P1, P2):
        assert all(Mk.gram_det_mod_p(n, v, p) == Mk.formula_mod_p(n, v, p) for v in range(deg + 1))


@pytest.mark.slow
def test_gram_determinant_polynomial_identity_mod_p_n7():
    n, deg = 7, 7 * D.catalan(7)
    for p in (P1, P2):
        assert all(Mk.gram_det_mod_p(n, v, p) == Mk.formula_mod_p(n, v, p) for v in range(deg + 1))


def test_degree_of_gram_determinant():
    for n in range(1, 8):
        assert Mk.gram_determinant_degree(n) == n * D.catalan(n)


# --- Chebyshev polynomials ----------------------------------------------------------

def test_chebyshev_closed_form():
    th = sp.Symbol("theta")
    for k in range(13):
        expr = Mk.chebyshev(k, 2 * sp.cos(th)) * sp.sin(th) - sp.sin((k + 1) * th)
        assert sp.simplify(sp.expand_trig(sp.expand(expr))) == 0


# --- Jones–Wenzl idempotents ---------------------------------------------------------

@pytest.fixture(scope="module")
def jw():
    return {k: JW.jones_wenzl(k, DELTA_SYM, simplify=sp.cancel) for k in range(1, 6)}


def _zero(x: D.TL) -> bool:
    return all(sp.cancel(c) == 0 for c in x.terms.values())


@pytest.mark.parametrize("k", range(1, 6))
def test_jones_wenzl_is_idempotent(jw, k):
    assert _zero(jw[k] * jw[k] - jw[k])


@pytest.mark.parametrize("k", range(2, 6))
def test_jones_wenzl_is_annihilated_by_cups_and_caps(jw, k):
    for i in range(1, k):
        e = D.TL.e(k, DELTA_SYM, i)
        assert _zero(e * jw[k]) and _zero(jw[k] * e)


@pytest.mark.parametrize("k", range(1, 6))
def test_jones_wenzl_is_self_adjoint_with_unit_leading_term(jw, k):
    p = jw[k]
    assert sp.cancel(p.terms[D.identity_diagram(k)] - 1) == 0
    for d, c in p.terms.items():
        assert sp.cancel(p.terms.get(Mk.star(d), 0) - c) == 0


@pytest.mark.parametrize("k", range(1, 6))
def test_jones_wenzl_trace_is_chebyshev(jw, k):
    assert sp.cancel(tau(jw[k]) - Mk.chebyshev(k, DELTA_SYM)) == 0


# --- index rigidity, exactly --------------------------------------------------------

CRITICAL = {m: critical_delta(m) for m in (3, 4, 5, 6)}
ABOVE_TWO = [critical_delta(0), QN(Fraction(5, 2)), QN(3)]
GAPS = {  # δ strictly between 2cos(π/m) and 2cos(π/(m+1))
    2: QN(Fraction(1, 2)),
    3: QN(Fraction(6, 5)),
    4: QN(Fraction(3, 2)),
    5: QN(Fraction(17, 10)),
    6: QN(Fraction(7, 4)),
}


def a_paths_squared(m: int, n: int) -> int:
    """Σ_v (#paths of length n from an end vertex to v)^2 on the Dynkin graph A_{m−1}."""
    k = m - 1
    v = [1] + [0] * (k - 1)
    for _ in range(n):
        v = [(v[i - 1] if i > 0 else 0) + (v[i + 1] if i < k - 1 else 0) for i in range(k)]
    return sum(x * x for x in v)


@pytest.mark.parametrize("n", range(1, 7))
@pytest.mark.parametrize("m", (3, 4, 5, 6))
def test_trace_is_positive_at_critical_values(m, n):
    pos, zero, neg = inertia(Mk.gram_matrix(n, CRITICAL[m]))
    assert neg == 0
    # the quotient by the trace kernel has the dimension of the path algebra of A_{m−1}
    assert pos == a_paths_squared(m, n)


@pytest.mark.parametrize("n", range(1, 7))
def test_trace_is_positive_definite_from_two_on(n):
    for dv in ABOVE_TWO:
        pos, zero, neg = inertia(Mk.gram_matrix(n, dv))
        assert (zero, neg) == (0, 0)


@pytest.mark.parametrize("m", sorted(GAPS))
def test_trace_fails_positivity_in_every_gap_exactly_at_n_equals_m(m):
    dv = GAPS[m]
    for n in range(1, 7):
        _, _, neg = inertia(Mk.gram_matrix(n, dv))
        assert (neg > 0) == (n >= m), (m, n, neg)
    # the Jones–Wenzl route sees the same obstruction: Δ_m(δ) < 0 while Δ_1..Δ_{m−1} > 0
    assert Mk.chebyshev(m, dv).sign() < 0
    assert all(Mk.chebyshev(k, dv).sign() > 0 for k in range(1, m))


@pytest.mark.slow
@pytest.mark.parametrize("m", (4, 5, 6))
def test_positivity_at_critical_values_n7(m):
    pos, zero, neg = inertia(Mk.gram_matrix(7, CRITICAL[m]))
    assert neg == 0 and pos == a_paths_squared(m, 7)


@pytest.mark.slow
def test_gap_m6_still_indefinite_at_n7():
    _, _, neg = inertia(Mk.gram_matrix(7, GAPS[6]))
    assert neg > 0
