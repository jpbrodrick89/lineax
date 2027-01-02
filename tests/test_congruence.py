# Copyright 2023 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest
from lineax._solver.composed import _split

from .helpers import tree_allclose


congruence = lx.CongruenceLinearOperator
dtypes = pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))


class _Make:
    def __init__(self, getkey, dtype):
        self.getkey = getkey
        self.dtype = dtype

    def matrix(self, m=4, n=4):
        noise = jr.normal(self.getkey(), (m, n), self.dtype)
        return 0.3 * noise + 2 * jnp.eye(m, n, dtype=self.dtype)

    def dense(self, m=4, n=4, *tags):
        return lx.MatrixLinearOperator(self.matrix(m, n), tags)

    def function(self):
        matrix = self.matrix()
        structure = jax.eval_shape(lambda: matrix[0])
        return lx.FunctionLinearOperator(lambda x: matrix @ x, structure)

    def lower(self):
        return lx.MatrixLinearOperator(jnp.tril(self.matrix()), lx.lower_triangular_tag)

    def diagonal(self, zeros=0):
        diag = jnp.arange(1, 5).astype(self.dtype)
        return lx.DiagonalLinearOperator(diag.at[:zeros].set(0))

    def tridiagonal(self):
        return lx.TridiagonalLinearOperator(
            *(jr.normal(self.getkey(), (n,), self.dtype) + 3 for n in (4, 3, 3))
        )

    def circulant(self):
        return lx.CirculantLinearOperator(self.matrix()[0])

    def symmetric(self):
        matrix = self.matrix()
        return lx.MatrixLinearOperator(matrix + matrix.T, lx.symmetric_tag)

    def psd(self):
        matrix = self.matrix()
        return lx.MatrixLinearOperator(
            matrix @ matrix.conj().T, lx.positive_semidefinite_tag
        )

    def unitary(self):
        return lx.MatrixLinearOperator(jnp.linalg.qr(self.matrix())[0], lx.unitary_tag)

    def wide_unitary(self):
        q, _ = jnp.linalg.qr(self.matrix(6, 4))
        return lx.MatrixLinearOperator(q.T, lx.unitary_tag)


_pairs = {
    "dense": lambda m: congruence(m.dense(), m.dense()),
    "tall": lambda m: congruence(m.dense(), m.dense(4, 2)),
    "wide": lambda m: congruence(m.psd(), m.dense(4, 6)),
    "wide_unitary": lambda m: congruence(m.unitary(), m.wide_unitary()),
    "function": lambda m: congruence(m.function(), m.function()),
    "symmetric": lambda m: congruence(m.symmetric(), m.dense()),
    "psd": lambda m: congruence(m.psd(), m.dense()),
    "diagonal": lambda m: congruence(m.diagonal(), m.diagonal()),
    "diagonal_P": lambda m: congruence(m.dense(), m.diagonal()),
    "tridiagonal": lambda m: congruence(m.tridiagonal(), m.diagonal()),
    "circulant": lambda m: congruence(m.circulant(), m.circulant()),
    "lower": lambda m: congruence(m.lower(), m.diagonal()),
    "unitary": lambda m: congruence(m.unitary(), m.unitary()),
}


@dtypes
@pytest.mark.parametrize("name", _pairs)
def test_matrix(name, dtype, getkey):
    operator = _pairs[name](_Make(getkey, dtype))
    P = operator.P.as_matrix()
    matrix = P.conj().T @ operator.operator.as_matrix() @ P
    vector = jr.normal(getkey(), (operator.in_size(),), dtype)
    for op, mat in (
        (operator, matrix),
        (operator.T, matrix.T),
        (operator.H, matrix.conj().T),
        (lx.conj(operator), matrix.conj()),
        (lx.linearise(operator), matrix),
        (lx.materialise(operator), matrix),
    ):
        assert tree_allclose(op.as_matrix(), mat)
        assert tree_allclose(op.mv(vector), mat @ vector)
        assert tree_allclose(lx.diagonal(op), jnp.diag(mat))
        assert tree_allclose(
            lx.tridiagonal(op), tuple(jnp.diag(mat, k) for k in (0, -1, 1))
        )
        assert tree_allclose(lx.first_column(op), mat[:, 0])
    # Every property that is claimed must hold.
    properties = {
        lx.is_symmetric: matrix.T,
        lx.is_hermitian: matrix.conj().T,
        lx.is_diagonal: jnp.diag(jnp.diag(matrix)),
        lx.is_lower_triangular: jnp.tril(matrix),
        lx.is_upper_triangular: jnp.triu(matrix),
        lx.is_tridiagonal: jnp.triu(jnp.tril(matrix, 1), -1),
        lx.is_circulant: jax.scipy.linalg.toeplitz(matrix[:, 0], matrix[0]),
        lx.is_partial_isometry: matrix @ matrix.conj().T @ matrix,
    }
    for check, expected in properties.items():
        if check(operator):
            assert tree_allclose(matrix, expected)
    if lx.is_positive_semidefinite(operator):
        assert jnp.all(jnp.linalg.eigvalsh(matrix) > -1e-10)


@dtypes
def test_properties(dtype, getkey):
    m = _Make(getkey, dtype)
    real = dtype == jnp.float64
    # These hold without knowing anything about `P`.
    hermitian = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(m.psd().as_matrix() - 5 * jnp.eye(4, dtype=dtype)),
        lx.hermitian_tag,
    )
    assert lx.is_hermitian(congruence(hermitian, m.dense()))
    assert lx.is_positive_semidefinite(congruence(m.psd(), m.dense()))
    assert lx.is_negative_semidefinite(congruence(-m.psd(), m.dense()))
    # Unlike the above, this needs `P` to be real.
    assert lx.is_symmetric(congruence(m.symmetric(), m.dense())) == real
    assert lx.is_symmetric(congruence(m.diagonal(), m.diagonal()))
    assert not lx.is_symmetric(congruence(m.dense(), m.dense()))
    assert not lx.is_hermitian(congruence(m.dense(), m.dense()))

    # Structure needs that of both.
    assert lx.is_diagonal(congruence(m.diagonal(), m.diagonal()))
    assert not lx.is_diagonal(congruence(m.diagonal(), m.dense()))
    assert lx.is_tridiagonal(congruence(m.tridiagonal(), m.diagonal()))
    assert lx.is_circulant(congruence(m.circulant(), m.circulant()))
    assert lx.is_lower_triangular(congruence(m.lower(), m.diagonal()))
    assert not lx.is_lower_triangular(congruence(m.lower(), m.lower()))
    assert lx.is_unitary(congruence(m.unitary(), m.unitary()))
    assert not lx.is_partial_isometry(congruence(m.unitary(), m.dense()))

    # If `P` is known to be full rank then the rank is that of `A`.
    full = lx.full_rank_tag
    for tag, expected in (
        ((), (0, 4)),
        (lx.RankTag(2), (2, 2)),
        (lx.MaxRankTag(3), (0, 3)),
        (full, (4, 4)),
    ):
        A = m.dense(4, 4, tag)
        assert lx.rank_range(congruence(A, m.dense(4, 4, full))) == expected
        assert lx.rank_range(congruence(A, m.dense(4, 6, full))) == expected
        assert lx.min_rank(congruence(A, m.dense())) == 0
    # But this can lose rank if `P` is tall.
    psd = lx.positive_semidefinite_tag
    for tags, size, expected in (
        ((lx.full_rank_tag,), 3, (2, 3)),
        ((lx.full_rank_tag,), 1, (0, 1)),
        ((lx.RankTag(2),), 3, (0, 2)),
        ((psd, lx.full_rank_tag), 1, (1, 1)),
        ((psd, lx.RankTag(3)), 3, (2, 3)),
    ):
        operator = congruence(m.dense(4, 4, *tags), m.dense(4, size, full))
        assert lx.rank_range(operator) == expected
    # A Gram operator has the rank of `P`, whatever its shape.
    identity = lx.IdentityLinearOperator(jax.eval_shape(lambda: jnp.zeros(4, dtype)))
    for size in (2, 4, 6):
        for tag in ((), full, lx.RankTag(1), lx.MaxRankTag(1)):
            P = m.dense(4, size, tag)
            gram = congruence(identity, P)
            assert lx.is_positive_semidefinite(gram)
            assert lx.rank_range(gram) == lx.rank_range(P)


@dtypes
def test_tall_extremes(dtype):
    # The lower bounds on the rank are attained. (And the first is not an isometry.)
    P = lx.MatrixLinearOperator(jnp.eye(4, 3, dtype=dtype), lx.unitary_tag)
    swap = lx.MatrixLinearOperator(jnp.eye(4, dtype=dtype)[::-1], lx.unitary_tag)
    diagonal = lx.DiagonalLinearOperator(jnp.array([0, 1, 1, 1], dtype))
    semidefinite = lx.TaggedLinearOperator(
        diagonal, (lx.positive_semidefinite_tag, lx.RankTag(3))
    )
    for A in (swap, semidefinite):
        operator = congruence(A, P)
        rank = jnp.linalg.matrix_rank(operator.as_matrix())
        assert lx.min_rank(operator) == rank == 2
        assert not lx.is_partial_isometry(operator)


def test_real_to_complex(getkey):
    # As for a real FFT, `P` has full rank over the real numbers although it is wide.
    matrix = _Make(getkey, jnp.complex128).matrix(2, 4)
    P = lx.FunctionLinearOperator(
        lambda x: matrix @ x.astype(matrix.dtype), jax.eval_shape(lambda: jnp.zeros(4))
    )
    eye = lx.IdentityLinearOperator(P.out_structure())
    gram = congruence(eye, P)
    true_gram = (matrix.conj().T @ matrix).real
    assert tree_allclose(gram.as_matrix(), true_gram)
    assert lx.is_positive_semidefinite(gram)
    assert lx.max_rank(gram) == jnp.linalg.matrix_rank(true_gram) == 4
    # Taking the real part can lose rank.
    real_to_complex = lx.IdentityLinearOperator(
        jax.eval_shape(lambda: jnp.zeros(2)), P.out_structure()
    )
    zero = congruence(eye * 1j, real_to_complex)
    assert tree_allclose(zero.as_matrix(), jnp.zeros((2, 2)))
    assert lx.min_rank(zero) == 0
    assert not lx.is_partial_isometry(zero)


@pytest.mark.parametrize("fn", (lambda op: op.as_matrix(), lx.diagonal))
def test_evaluates_P_once(fn, getkey):
    make = _Make(getkey, jnp.float64)
    in_structure = jax.eval_shape(lambda: jnp.zeros(4))
    P = lx.FunctionLinearOperator(jax.lax.cumsum, in_structure)
    jaxpr = jax.make_jaxpr(lambda A: fn(congruence(A, P)))(make.dense())
    assert str(jaxpr).count("cumsum[") == 1


def test_invalid(getkey):
    m = _Make(getkey, jnp.float64)
    with pytest.raises(ValueError, match="must be square"):
        congruence(m.dense(4, 3), m.dense())
    with pytest.raises(ValueError, match="Incompatible"):
        congruence(m.dense(3, 3), m.dense())


@dtypes
def test_semidefinite_solve(dtype, getkey):
    m = _Make(getkey, dtype)
    operator = congruence(m.psd(), m.dense())
    solver = lx.AutoLinearSolver(well_posed=True)
    assert isinstance(solver.select_solver(operator), lx.Cholesky)
    vector = jr.normal(getkey(), (4,), dtype)
    expected = jnp.linalg.solve(operator.as_matrix(), vector)
    assert tree_allclose(lx.linear_solve(operator, vector, solver).value, expected)


def test_pytree(getkey):
    # `P` maps between different structures.
    matrix = _Make(getkey, jnp.float64).matrix()
    in_structure = jax.eval_shape(lambda: (jnp.zeros(1), jnp.zeros(3)))
    P = lx.FunctionLinearOperator(
        lambda x: matrix @ jnp.concatenate(x), in_structure, lx.full_rank_tag
    )
    operator = congruence(_Make(getkey, jnp.float64).psd(), P)
    assert operator.in_structure() == operator.out_structure() == in_structure
    vector = (jnp.ones(1), jnp.arange(3.0))
    expected = jnp.linalg.solve(operator.as_matrix(), jnp.concatenate(vector))
    for solver in (lx.AutoLinearSolver(True), lx.Composed(True)):
        solution = lx.linear_solve(operator, vector, solver).value
        assert tree_allclose(jnp.concatenate(solution), expected)


def _parts(operator, well_posed):
    parts, _ = lx.Composed(well_posed).init(operator, {})
    names = [
        type(state[0] if isinstance(s, lx.AutoLinearSolver) else s).__name__
        for s, state in parts
    ]
    # Which parts reuse the factorisation of a later one.
    _, shared = _split(lx.Composed(well_posed), operator)
    return names, shared


# name: (well_posed, make operator, solvers, shared)
_composed = {
    "dense": (
        True,
        lambda m: congruence(m.dense(), m.dense()),
        ["LU", "LU", "LU"],
        {0: 2},
    ),
    # `P` can itself be split, and `A` keeps its tags.
    "split_P": (
        True,
        lambda m: congruence(m.psd(), m.lower() @ m.dense()),
        ["LU", "Triangular", "Cholesky", "Triangular", "LU"],
        {0: 4, 1: 3},
    ),
    "wrapped": (
        True,
        lambda m: 2.0
        * lx.TaggedLinearOperator(congruence(m.dense(), -m.dense()), lx.full_rank_tag),
        ["LU", "LU", "LU"],
        {0: 2},
    ),
    "nested": (
        True,
        lambda m: congruence(congruence(m.dense(), m.lower()), m.dense()),
        ["LU", "Triangular", "LU", "Triangular", "LU"],
        {0: 4, 1: 3},
    ),
    "nested_P": (
        True,
        lambda m: congruence(m.lower(), congruence(m.lower(), m.dense())),
        ["LU", "Triangular", "LU", "Triangular", "LU", "Triangular", "LU"],
        {0: 6, 1: 5, 2: 4, 4: 6},
    ),
    "composed": (
        True,
        lambda m: m.lower() @ congruence(m.dense(), m.dense()),
        ["Triangular", "LU", "LU", "LU"],
        {1: 3},
    ),
    "symmetric_P": (
        True,
        lambda m: congruence(m.dense(), m.symmetric()),
        ["LU", "LU", "LU"],
        {0: 2},
    ),
    "unitary_P": (
        False,
        lambda m: congruence(m.diagonal(zeros=1), m.unitary()),
        ["_Adjoint", "Diagonal", "_Adjoint"],
        {},
    ),
    "unitary_A_scaled": (
        None,
        lambda m: 2.0 * congruence(m.unitary(), m.dense()),
        ["LU", "_Adjoint", "LU"],
        {},
    ),
    # Here `P` is not a part by itself.
    "low_rank": (
        None,
        lambda m: congruence(m.dense(4, 2) @ m.dense(2, 4), m.dense()),
        ["QR", "QR"],
        {},
    ),
    # An operator of low rank.
    "wide_P": (
        None,
        lambda m: congruence(m.psd(), m.dense(4, 6)),
        ["QR", "Cholesky", "QR"],
        {0: 2},
    ),
    # The middle part is also a congruence, so is known to be positive definite.
    "low_rank_P": (
        None,
        lambda m: congruence(m.psd(), m.dense(4, 2) @ m.dense(2, 4)),
        ["QR", "Cholesky", "QR"],
        {0: 2},
    ),
    "wide_unitary_P": (
        False,
        lambda m: congruence(m.diagonal(zeros=1), m.wide_unitary()),
        ["_Adjoint", "Diagonal", "_Adjoint"],
        {},
    ),
    # A low-rank operator is compressed to a smaller one of full rank.
    "tall_P": (
        True,
        lambda m: congruence(m.dense(4, 2) @ m.dense(2, 4), m.dense(4, 2)),
        ["LU", "LU"],
        {},
    ),
    "false": (
        False,
        lambda m: congruence(
            m.dense(4, 4, lx.full_rank_tag), m.dense(4, 4, lx.full_rank_tag)
        ),
        ["LU", "LU", "LU"],
        {0: 2},
    ),
}


@dtypes
@pytest.mark.parametrize("name", _composed)
def test_composed(name, dtype, getkey):
    well_posed, make, solvers, shared = _composed[name]
    operator = make(_Make(getkey, dtype))
    assert _parts(operator, well_posed) == (solvers, shared)

    solver = lx.Composed(well_posed)
    pinv = jnp.linalg.pinv(operator.as_matrix(), rtol=1e-10)
    vector = jr.normal(getkey(), (operator.in_size(),), dtype)
    state = solver.init(operator, {})
    state_t, _ = solver.transpose(state, {})
    state_conj, _ = solver.conj(state, {})
    assert tree_allclose(lx.linear_solve(operator, vector, solver).value, pinv @ vector)
    assert tree_allclose(solver.compute(state_t, vector, {})[0], pinv.T @ vector)
    assert tree_allclose(
        solver.compute(state_conj, vector, {})[0], pinv.conj() @ vector
    )

    if name not in ("low_rank", "low_rank_P", "unitary_P", "wide_P", "wide_unitary_P"):
        expected = tuple(jnp.linalg.slogdet(operator.as_matrix()))
        assert tree_allclose(lx.slogdet(operator, solver), expected)


@dtypes
@pytest.mark.parametrize("name", ("split_P", "low_rank", "wide_P", "tall_P"))
def test_composed_derivatives(name, dtype, getkey):
    well_posed, make, _, _ = _composed[name]
    operator = make(_Make(getkey, dtype))
    vector = jr.normal(getkey(), (operator.in_size(),), dtype)
    dynamic, static = eqx.partition(operator, eqx.is_inexact_array)
    tangent = jax.tree.map(lambda x: jr.normal(getkey(), x.shape, x.dtype), dynamic)
    # Perturb within the structure that is claimed.
    tangent = jax.tree.map(
        lambda x, t: x * jnp.real(t[0, 0]).astype(x.dtype), dynamic, tangent
    )

    @eqx.filter_jit
    def derivatives(solver):
        def solve(dynamic):
            return lx.linear_solve(eqx.combine(dynamic, static), vector, solver).value

        def loss(dynamic):
            return jnp.sum(jnp.abs(solve(dynamic)) ** 2)

        return jax.jvp(solve, (dynamic,), (tangent,)), jax.grad(loss)(dynamic)

    assert tree_allclose(derivatives(lx.Composed(well_posed)), derivatives(lx.SVD()))


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_composed_slogdet_derivative(dtype, getkey):
    # `P` and its adjoint share a factorisation, but both contribute to the derivative.
    a, p, t_p = jr.normal(getkey(), (3, 4, 4), dtype)
    a = a @ a.conj().T + jnp.eye(4, dtype=dtype)

    def slogdet(p):
        operator = lx.CongruenceLinearOperator(
            lx.MatrixLinearOperator(a, lx.positive_semidefinite_tag),
            lx.MatrixLinearOperator(p),
        )
        return lx.slogdet(operator, lx.Composed(well_posed=True))

    def expected(p):
        return tuple(jnp.linalg.slogdet(p.conj().T @ a @ p))

    out = jax.jvp(slogdet, (p,), (t_p,))
    assert tree_allclose(out, jax.jvp(expected, (p,), (t_p,)))


def test_composed_singular(getkey):
    # If `A` is singular then `(P.H @ A @ P)^+ != P^-1 @ A^+ @ P^-H`, so this must not
    # be split.
    m = _Make(getkey, jnp.float64)
    with pytest.raises(ValueError, match="cannot split"):
        lx.Composed(well_posed=False).init(congruence(m.dense(), m.dense()), {})
    # Likewise if `P` may be singular.
    singular = congruence(m.dense(4, 4, lx.full_rank_tag), m.dense())
    with pytest.raises(ValueError, match="full_rank_tag"):
        lx.Composed(well_posed=False).init(singular, {})
    # Likewise if `P` is tall.
    with pytest.raises(ValueError, match="cannot split"):
        lx.Composed(well_posed=True).init(congruence(m.psd(), m.dense(4, 2)), {})


@pytest.mark.parametrize("inner_solver", (lx.Cholesky(), lx.SVD(), lx.CG(1e-10, 1e-10)))
@pytest.mark.parametrize("shape", ((5, 3), (3, 5)))
def test_normal_nontransposable(shape, inner_solver, getkey):
    # Reverse-mode autodiff, and so transposition, does not support `lax.while_loop`.
    matrix = _Make(getkey, jnp.float64).matrix(*shape)

    def fn(x):
        def body(carry):
            i, out = carry
            return i + 1, out.at[i].set(matrix[i] @ x)

        init = (0, jnp.zeros(shape[0]))
        return jax.lax.while_loop(lambda carry: carry[0] < shape[0], body, init)[1]

    operator = lx.FunctionLinearOperator(fn, jax.eval_shape(lambda: matrix[0]))
    vector = jr.normal(getkey(), (shape[0],))
    solver = lx.Normal(inner_solver)
    if isinstance(inner_solver, lx.CG):
        # Raise an error rather than silently materialising the operator.
        with pytest.raises(ValueError, match="Reverse-mode differentiation"):
            lx.linear_solve(operator, vector, solver)
    else:
        solution = lx.linear_solve(operator, vector, solver).value
        assert tree_allclose(solution, jnp.linalg.pinv(matrix) @ vector)
