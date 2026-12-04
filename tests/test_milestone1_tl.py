"""Milestone 1: the Temperley–Lieb algebra in two models that check each other."""

from fractions import Fraction

import pytest
import sympy as sp

from tlj import diagrams as D
from tlj import matrices as M
from tlj.laurent import DELTA, Laurent
from tlj.linalg import rank


# --- diagram model ------------------------------------------------------------

@pytest.mark.parametrize("n", range(1, 8))
def test_dimension_is_catalan(n):
    assert len(D.basis(n)) == D.catalan(n)


@pytest.mark.parametrize("n", range(1, 7))
def test_every_diagram_is_a_noncrossing_perfect_matching(n):
    assert all(D.is_noncrossing(d) for d in D.basis(n))


@pytest.mark.parametrize("n", range(2, 6))
def test_tl_relations_generic_delta(n):
    delta = sp.Symbol("delta")
    assert D.tl_relations_hold(n, delta)
    assert D.tl_relations_hold(n, DELTA)


def test_loop_value():
    # e_1 e_1 produces exactly one closed loop
    d = D.generator_diagram(2, 1)
    prod, loops = D.compose(d, d)
    assert prod == d and loops == 1


@pytest.mark.parametrize("n", range(2, 6))
def test_associativity(n):
    delta = sp.Symbol("delta")
    B = list(D.basis(n))
    for a in B[:6]:
        for b in B[:6]:
            for c in B[:6]:
                x, y, z = (D.TL(n, delta, {d: 1}) for d in (a, b, c))
                assert (x * y) * z == x * (y * z)


def test_identity_is_neutral():
    delta = sp.Symbol("delta")
    for d in D.basis(4):
        x = D.TL(4, delta, {d: 1})
        one = D.TL.one(4, delta)
        assert one * x == x and x * one == x


# --- matrix model -------------------------------------------------------------

@pytest.mark.parametrize("n", range(2, 6))
def test_matrix_model_satisfies_tl_relations(n):
    e = {i: M.generator(n, i) for i in range(1, n)}
    for i in range(1, n):
        assert M.matmul(e[i], e[i]) == M.scale(e[i], DELTA)
        for j in range(1, n):
            if abs(i - j) == 1:
                assert M.matmul(M.matmul(e[i], e[j]), e[i]) == e[i]
            if abs(i - j) >= 2:
                assert M.matmul(e[i], e[j]) == M.matmul(e[j], e[i])


# --- the two models agree -----------------------------------------------------

@pytest.mark.parametrize("n", range(2, 6))
def test_diagram_to_matrix_is_a_well_defined_homomorphism(n):
    """Any word w in the generators equals c_w · d_w in the diagram model. Its matrix
    must then equal (c_w / c_ref) times the matrix of the reference word of d_w.
    This checks that the matrix model satisfies every relation the diagrams do,
    not only the defining ones."""
    import random

    rng = random.Random(n)
    B = D.basis(n)
    ref = {d: D.TL.from_word(n, DELTA, w).terms[d] for d, w in B.items()}
    for _ in range(40):
        w = tuple(rng.randint(1, n - 1) for _ in range(rng.randint(0, 7)))
        (d, c), = D.TL.from_word(n, DELTA, w).terms.items()
        lhs = M.scale(M.from_word(n, w), ref[d])
        rhs = M.scale(M.from_word(n, B[d]), c)
        assert lhs == rhs


@pytest.mark.parametrize("n", range(1, 6))
def test_matrix_representation_is_faithful_for_generic_parameter(n):
    """The C_n diagram matrices are linearly independent at a generic value of A,
    so (C^2)^{⊗n} is a faithful TL_n-module."""
    a_value = Fraction(3, 2)
    rows = []
    for d, word in D.basis(n).items():
        mat = M.evaluate(M.from_word(n, word), a_value, n)
        rows.append([x for row in mat for x in row])
    assert rank(rows) == D.catalan(n)


@pytest.mark.parametrize("n", range(1, 6))
def test_markov_closure_matches_quantum_trace(n):
    """Diagram model: closing a diagram gives δ^(#loops). Matrix model: the quantum
    trace Tr(K^{⊗n} ·). They agree on every basis diagram."""
    for d, word in D.basis(n).items():
        (dd, coeff), = D.TL.from_word(n, DELTA, word).terms.items()
        assert coeff * DELTA ** D.closure_loops(d) == M.quantum_trace(M.from_word(n, word), n)
