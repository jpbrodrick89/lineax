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

from .helpers import tree_allclose


def _solvers(operator, well_posed):
    """The names of the solvers used for each part, in the order of the composition."""
    parts, _ = lx.Composed(well_posed).init(operator, {})
    return [
        type(state[0] if isinstance(s, lx.AutoLinearSolver) else s).__name__
        for s, state in parts
    ]


class _Make:
    def __init__(self, getkey, dtype):
        self.getkey = getkey
        self.dtype = dtype

    def matrix(self, m, n):
        noise = jr.normal(self.getkey(), (m, n), self.dtype)
        return 0.3 * noise + 2 * jnp.eye(m, n, dtype=self.dtype)

    def dense(self, m, n, *tags):
        return lx.MatrixLinearOperator(self.matrix(m, n), tags)

    def lower(self, n):
        return lx.MatrixLinearOperator(
            jnp.tril(self.matrix(n, n)), lx.lower_triangular_tag
        )

    def diagonal(self, n, zeros=0):
        diag = 1 + jr.uniform(self.getkey(), (n,)).astype(self.dtype)
        return lx.DiagonalLinearOperator(diag.at[:zeros].set(0))

    def isometry(self, m, n):
        q, _ = jnp.linalg.qr(self.matrix(m, n))
        return lx.MatrixLinearOperator(q, lx.unitary_tag)


full = lx.full_rank_tag
psd = lx.positive_semidefinite_tag
tagged = lx.TaggedLinearOperator


def _gram(x, *tags):
    return tagged(x @ x.H, (psd, *tags))


# name: (well_posed, make operator, solvers)
_cases = {
    "square_chain": (
        True,
        lambda m: m.dense(4, 4) @ m.dense(4, 4) @ m.dense(4, 4),
        ["LU", "LU", "LU"],
    ),
    "tall": (None, lambda m: m.dense(6, 4) @ m.lower(4), ["QR", "Triangular"]),
    "wide": (None, lambda m: m.lower(4) @ m.dense(4, 6), ["Triangular", "QR"]),
    "low_rank": (None, lambda m: m.dense(6, 2) @ m.dense(2, 5), ["QR", "QR"]),
    # Splitting between the first two would be invalid.
    "partial_split": (
        None,
        lambda m: m.dense(6, 6) @ m.dense(6, 4) @ m.dense(4, 4),
        ["QR", "LU"],
    ),
    "low_rank_grouping1": (
        None,
        lambda m: m.dense(5, 5) @ (m.dense(5, 2) @ m.dense(2, 5)),
        ["QR", "QR"],
    ),
    "low_rank_grouping2": (
        None,
        lambda m: (m.dense(5, 5) @ m.dense(5, 2)) @ m.dense(2, 5),
        ["QR", "QR"],
    ),
    "psd_unwrapped": (True, lambda m: _gram(m.lower(4)), ["Triangular", "Triangular"]),
    # This is not split, so must keep its tag.
    "psd_kept": (
        True,
        lambda m: _gram(m.dense(4, 6)) @ m.dense(4, 4),
        ["Cholesky", "LU"],
    ),
    "scalars": (
        None,
        lambda m: -(3.0 * (m.dense(5, 2) @ (m.dense(2, 5) / jnp.array(2.0, m.dtype)))),
        ["QR", "QR"],
    ),
    "fast_merged": (
        True,
        lambda m: m.diagonal(4) @ (m.diagonal(4) @ m.dense(4, 4)),
        ["Diagonal", "LU"],
    ),
    "fast_whole": (True, lambda m: m.diagonal(4) @ m.diagonal(4), ["Diagonal"]),
    "unitary": (
        True,
        lambda m: m.isometry(4, 4) @ m.lower(4).T,
        ["_Adjoint", "Triangular"],
    ),
    # Here 5 is not the rank, but this split is still valid.
    "unitary_tall": (
        None,
        lambda m: m.isometry(5, 5) @ m.dense(5, 3),
        ["_Adjoint", "QR"],
    ),
    "isometries_scaled": (
        None,
        lambda m: 2.0 * (m.isometry(6, 3) @ m.isometry(5, 3).H),
        ["_Adjoint", "Diagonal", "_Adjoint"],
    ),
    # The cut is inside a product that is itself an isometry.
    "isometry_product": (
        None,
        lambda m: m.dense(4, 4) @ (m.isometry(4, 3) @ m.isometry(3, 3)),
        ["QR", "_Adjoint"],
    ),
    # Flattening this would lose the tag of the core.
    "false_psd_core": (
        False,
        lambda m: m.isometry(4, 4) @ _gram(m.dense(4, 2)),
        ["_Adjoint", "HEVD"],
    ),
    "false_tagged": (
        False,
        lambda m: m.dense(6, 2, full) @ m.dense(2, 5, full),
        ["QR", "QR"],
    ),
    "false_product_tagged": (
        False,
        lambda m: tagged(m.dense(4, 4) @ m.lower(4), full),
        ["LU", "Triangular"],
    ),
    "false_singular": (
        False,
        lambda m: m.isometry(4, 4) @ m.diagonal(4, zeros=1) @ m.isometry(6, 4).H,
        ["_Adjoint", "Diagonal", "_Adjoint"],
    ),
    "false_singular_core": (
        False,
        lambda m: m.isometry(4, 4) @ (m.diagonal(4, zeros=2) @ m.dense(4, 4)),
        ["_Adjoint", "SVD"],
    ),
}


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize("name", _cases)
def test_solve(name, dtype, getkey):
    well_posed, make, solvers = _cases[name]
    operator = make(_Make(getkey, dtype))
    solver = lx.Composed(well_posed)
    assert _solvers(operator, well_posed) == solvers
    assert _solvers(operator.T, well_posed) == solvers[::-1]

    # (`rtol` to give the singular operators their exact rank.)
    pinv = jnp.linalg.pinv(operator.as_matrix(), rtol=1e-10)
    vector = jr.normal(getkey(), (operator.out_size(),), dtype)
    state = solver.init(operator, {})
    state_t, _ = solver.transpose(state, {})
    state_conj, _ = solver.conj(state, {})
    vector_t = jr.normal(getkey(), (operator.in_size(),), dtype)
    assert tree_allclose(lx.linear_solve(operator, vector, solver).value, pinv @ vector)
    assert tree_allclose(solver.compute(state_t, vector_t, {})[0], pinv.T @ vector_t)
    assert tree_allclose(
        solver.compute(state_conj, vector, {})[0], pinv.conj() @ vector
    )


# In particular for "low_rank" this needs the pseudoinverse terms of the JVP.
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "name", ("square_chain", "tall", "wide", "low_rank", "scalars", "false_tagged")
)
def test_derivatives(name, dtype, getkey):
    well_posed, make, _ = _cases[name]
    operator = make(_Make(getkey, dtype))
    vector = jr.normal(getkey(), (operator.out_size(),), dtype)
    dynamic, static = eqx.partition(operator, eqx.is_inexact_array)
    tangent = jax.tree.map(lambda x: jr.normal(getkey(), x.shape, x.dtype), dynamic)

    def solve(dynamic, solver):
        return lx.linear_solve(eqx.combine(dynamic, static), vector, solver).value

    @eqx.filter_jit
    def derivatives(solver):
        def loss(x):
            return jnp.sum(jnp.abs(solve(x, solver)) ** 2)

        jvp = jax.jvp(lambda x: solve(x, solver), (dynamic,), (tangent,))
        return jvp, jax.grad(loss)(dynamic)

    assert tree_allclose(derivatives(lx.Composed(well_posed)), derivatives(lx.SVD()))


def test_zero_scalar(getkey):
    make = _Make(getkey, jnp.float64)
    product = make.isometry(4, 4) @ make.dense(4, 4)
    vector = jr.normal(getkey(), (4,))

    @jax.jit
    def solve(scalar):
        operator = scalar * product
        return lx.linear_solve(operator, vector, lx.Composed(well_posed=False)).value

    assert tree_allclose(solve(jnp.array(0.0)), jnp.zeros(4))
    expected = jnp.linalg.solve(2 * product.as_matrix(), vector)
    assert tree_allclose(solve(jnp.array(2.0)), expected)


def test_unsplittable(getkey):
    make = _Make(getkey, jnp.float64)
    wide_tall = make.dense(4, 6) @ make.dense(6, 4)
    for operator in (make.dense(4, 4), wide_tall):
        with pytest.raises(ValueError, match="cannot split"):
            lx.Composed(well_posed=None).init(operator, {})
    # The rank of a projector is not that of its size, so it is not an isometry.
    q = make.isometry(4, 2)
    projector = tagged(
        lx.MatrixLinearOperator((q @ q.H).as_matrix(), lx.partial_isometry_tag),
        lx.RankTag(2),
    )
    with pytest.raises(ValueError, match="cannot split"):
        lx.Composed(well_posed=False).init(projector @ make.dense(4, 4), {})
    # Without tags, either factor may be singular.
    untagged = make.dense(4, 4) @ make.dense(4, 4)
    with pytest.raises(ValueError, match="full_rank_tag"):
        lx.Composed(well_posed=False).init(untagged, {})


def test_low_rank_tag(getkey):
    make = _Make(getkey, jnp.float64)
    # The upper bound on the rank is only on the composition, not on the core.
    operator = tagged(make.isometry(4, 4) @ make.dense(4, 4), lx.MaxRankTag(2))
    with pytest.raises(ValueError, match="rank at most 2"):
        lx.Composed(well_posed=None).init(operator, {})
    low_rank = make.dense(4, 2) @ make.dense(2, 4)
    lx.Composed(well_posed=None).init(low_rank, {})
    with pytest.raises(ValueError, match="rank at most 2"):
        lx.Composed(well_posed=True).init(low_rank, {})
    with pytest.raises(ValueError, match="non-square"):
        lx.Composed(well_posed=True).init(make.isometry(6, 4) @ make.dense(4, 4), {})


def test_wrong_min_rank_tag_raises(getkey):
    # Every core has the rank of the composition, so its solver can check this claim.
    make = _Make(getkey, jnp.float64)
    product = make.isometry(4, 4) @ make.diagonal(4, zeros=2)
    operator = tagged(product, lx.MinRankTag(3))
    with pytest.raises(eqx.EquinoxRuntimeError, match="rank at least 3"):
        lx.linear_solve(operator, jnp.ones(4), lx.Composed(well_posed=False))


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "name",
    (
        "square_chain",
        "psd_kept",
        "unitary",
        "tall",
        "low_rank",
        "isometries_scaled",
        "false_singular",
    ),
)
def test_slogdet(name, dtype, getkey):
    well_posed, make, _ = _cases[name]
    operator = make(_Make(getkey, dtype))
    sign, logabsdet = lx.slogdet(operator, lx.Composed(well_posed))
    matrix = operator.as_matrix()
    s = jnp.linalg.svd(matrix, compute_uv=False)
    s = jnp.where(s > 1e-10 * s[0], s, 1)
    assert tree_allclose(logabsdet, jnp.sum(jnp.log(s)))
    if name in ("square_chain", "psd_kept", "unitary"):
        assert tree_allclose(sign, jnp.linalg.slogdet(matrix)[0])
    else:
        assert jnp.isnan(sign)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "name",
    ("square_chain", "scalars", "tall", "low_rank", "fast_merged"),
)
def test_slogdet_derivatives(name, dtype, getkey):
    well_posed, make, _ = _cases[name]
    operator = make(_Make(getkey, dtype))
    dynamic, static = eqx.partition(operator, eqx.is_inexact_array)
    # Preserve zeros, and so any structure.
    t_dynamic = jax.tree.map(
        lambda x: jnp.where(x == 0, 0, jr.normal(getkey(), x.shape, x.dtype)), dynamic
    )
    square = name in ("square_chain", "fast_merged")

    def operator_at(t):
        dynamic_t = jax.tree.map(
            lambda x, y: x + jnp.asarray(t, x.dtype) * y, dynamic, t_dynamic
        )
        return eqx.combine(dynamic_t, static)

    def slogdet(t):
        out = lx.slogdet(operator_at(t), lx.Composed(well_posed))
        return out if square else out[1]

    def expected(t):
        matrix = operator_at(t).as_matrix()
        if square:
            return tuple(jnp.linalg.slogdet(matrix))
        return lx.slogdet(lx.MatrixLinearOperator(matrix), lx.SVD())[1]

    def logabsdet(fn):
        return lambda t: jax.tree.leaves(fn(t))[-1]

    out = jax.jvp(slogdet, (0.0,), (1.0,))
    assert tree_allclose(out, jax.jvp(expected, (0.0,), (1.0,)))
    grad, grad_expected = jax.grad(logabsdet(slogdet)), jax.grad(logabsdet(expected))
    assert tree_allclose(grad(0.0), grad_expected(0.0))
    assert tree_allclose(jax.grad(grad)(0.0), jax.grad(grad_expected)(0.0))


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_slogdet_derivative_unitary(dtype, getkey):
    # Rotate the unitary factor, so that it stays unitary.
    make = _Make(getkey, dtype)
    noise = make.matrix(4, 4)
    generator = noise - noise.conj().T
    q, r = make.isometry(4, 4).matrix, make.lower(4).matrix
    t_r = make.lower(4).matrix

    def matrices(t):
        t = jnp.asarray(t, dtype)
        return q @ jax.scipy.linalg.expm(t * generator), r + t * t_r

    def slogdet(t):
        q, r = matrices(t)
        operator = lx.MatrixLinearOperator(q, lx.unitary_tag) @ lx.MatrixLinearOperator(
            r, lx.lower_triangular_tag
        )
        return lx.slogdet(operator, lx.Composed(well_posed=True))

    def expected(t):
        q, r = matrices(t)
        return tuple(jnp.linalg.slogdet(q @ r))

    out = jax.jvp(slogdet, (0.0,), (1.0,))
    assert tree_allclose(out, jax.jvp(expected, (0.0,), (1.0,)))


def test_slogdet_derivative_uses_factors(getkey):
    # The gradient for triangular factors only needs their diagonals.
    make = _Make(getkey, jnp.float64)
    operator = make.lower(4) @ make.lower(4).T
    solver = lx.Composed(well_posed=True)
    grad = eqx.filter_grad(lambda op: lx.slogdet(op, solver)[1])
    jaxpr = str(eqx.filter_make_jaxpr(grad)(operator)[0])
    assert "triangular_solve" not in jaxpr
    assert "dot_general" not in jaxpr


def test_slogdet_unitary_sign_dce(getkey):
    # The sign of a unitary factor needs an LU, which should only be used if asked for.
    make = _Make(getkey, jnp.float64)
    q, r = make.isometry(4, 4).matrix, make.lower(4).matrix

    def slogdet(q, r):
        operator = lx.MatrixLinearOperator(q, lx.unitary_tag) @ lx.MatrixLinearOperator(
            r, lx.lower_triangular_tag
        )
        return lx.slogdet(operator, lx.Composed(well_posed=True))

    def has_lu(fn):
        text = jax.jit(fn).lower(q, r).compile().as_text()
        assert text is not None
        return "getrf" in text

    assert not has_lu(lambda q, r: slogdet(q, r)[1])
    assert has_lu(slogdet)


@pytest.mark.parametrize("well_posed", (True, None, False))
@pytest.mark.parametrize("sizes", ((0, 3, 0), (3, 0, 3)))
def test_empty(sizes, well_posed):
    m, k, n = sizes
    operator = lx.MatrixLinearOperator(jnp.ones((m, k))) @ lx.MatrixLinearOperator(
        jnp.ones((k, n))
    )
    if well_posed is True and k == 0:
        with pytest.raises(ValueError, match="rank at most 0"):
            lx.linear_solve(operator, jnp.ones(m), lx.Composed(well_posed))
    else:
        solution = lx.linear_solve(operator, jnp.ones(m), lx.Composed(well_posed))
        assert tree_allclose(solution.value, jnp.zeros(n))


def test_pytree_and_vmap(getkey):
    # A function operator between pytrees, whose adjoint is never materialised.
    make = _Make(getkey, jnp.float64)
    in_structure = jax.eval_shape(lambda: jnp.zeros(4))
    split = lx.FunctionLinearOperator(
        lambda x: (x[:1], x[1:]), in_structure, lx.unitary_tag
    )
    matrices = jnp.stack([make.matrix(4, 4) for _ in range(3)])
    vector = jr.normal(getkey(), (4,))

    def solve(matrix):
        operator = split @ lx.MatrixLinearOperator(matrix)
        rhs = (vector[:1], vector[1:])
        return lx.linear_solve(operator, rhs, lx.Composed(well_posed=True)).value

    expected = jax.vmap(lambda a: jnp.linalg.solve(a, vector))(matrices)
    assert tree_allclose(jax.vmap(solve)(matrices), expected)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize("well_posed", (None, False))
def test_slogdet_semidefinite_sign(well_posed, dtype, getkey):
    # The sign is known even if singular, unlike in general.
    make = _Make(getkey, dtype)
    gram = _gram(make.dense(5, 3, full))
    solver = lx.Composed(well_posed)
    for operator in (gram, -gram):
        assert tree_allclose(
            lx.slogdet(operator, solver), lx.slogdet(operator, lx.HEVD())
        )
    # With `well_posed=False` the rank, and so the sign, may not be known.
    unknown = _gram(make.isometry(4, 4) @ make.diagonal(4, zeros=1))
    assert tree_allclose(
        lx.slogdet(unknown, lx.Composed(False))[0], jnp.ones((), dtype)
    )
    assert jnp.isnan(lx.slogdet(-unknown, lx.Composed(False))[0])


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize("well_posed", (None, False))
def test_slogdet_zero_map(well_posed, dtype):
    zero = lx.MatrixLinearOperator(jnp.zeros((3, 0), dtype)) @ lx.MatrixLinearOperator(
        jnp.zeros((0, 3), dtype)
    )
    sign, logabsdet = lx.slogdet(zero, lx.Composed(well_posed))
    _, expected = lx.slogdet(zero, lx.SVD())
    assert jnp.isnan(sign)
    assert tree_allclose(logabsdet, expected)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_slogdet_structured_unitary(dtype, getkey):
    # The sign of a unitary factor uses its structure, rather than always an LU.
    phase = jnp.array(1j if dtype == jnp.complex128 else -1, dtype)
    unitary = lx.TaggedLinearOperator(
        lx.CirculantLinearOperator(phase * jnp.eye(4, dtype=dtype)[1]), lx.unitary_tag
    )
    triangular = jnp.triu(jr.normal(getkey(), (4, 4), dtype))
    operator = unitary @ lx.MatrixLinearOperator(triangular, lx.upper_triangular_tag)
    solver = lx.Composed(True)
    expected = tuple(jnp.linalg.slogdet(operator.as_matrix()))
    assert tree_allclose(lx.slogdet(operator, solver), expected)
    jaxpr = jax.make_jaxpr(lambda op: lx.slogdet(op, solver))(operator)
    assert "= lu " not in str(jaxpr)


def test_real_and_complex(getkey):
    # Here `(AB)^+` is not `B^+ A^+`, even though every matrix is nonsingular.
    make_real, make_complex = _Make(getkey, jnp.float64), _Make(getkey, jnp.complex128)
    to_complex = lx.IdentityLinearOperator(
        jax.ShapeDtypeStruct((3,), jnp.float64),
        jax.ShapeDtypeStruct((3,), jnp.complex128),
    )
    vector = jnp.ones(3)
    real_to_real = to_complex.T @ make_complex.dense(3, 3) @ to_complex
    with pytest.raises(ValueError, match="cannot split"):
        lx.linear_solve(real_to_real, vector, lx.Composed(None))
    # The other factors can still be split.
    real = make_real.dense(3, 3)
    # (`as_matrix` mixes dtypes, which older versions of JAX do not allow when strict.)
    with jax.numpy_dtype_promotion("standard"):
        solution = lx.linear_solve(real @ real_to_real, vector, lx.Composed(None)).value
        true_solution = jnp.linalg.solve((real @ real_to_real).as_matrix(), vector)
    assert tree_allclose(solution, true_solution)
    real_to_complex = make_complex.dense(3, 3) @ to_complex @ make_real.dense(3, 3)
    with pytest.raises(ValueError, match="`Composed` may only be used"):
        lx.linear_solve(
            real_to_complex, vector.astype(jnp.complex128), lx.Composed(None)
        )
