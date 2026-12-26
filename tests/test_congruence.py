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

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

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
    for solver in (lx.AutoLinearSolver(True), lx.LU()):
        solution = lx.linear_solve(operator, vector, solver).value
        assert tree_allclose(jnp.concatenate(solution), expected)
