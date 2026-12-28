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

import functools as ft
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from .helpers import _zero_circulant_modes, tree_allclose


_shape = (4, 5)
_dtypes = (jnp.float64, jnp.complex128)


def _fourier_modes(structure=jax.ShapeDtypeStruct(_shape, jnp.complex128)):
    return lx.FunctionLinearOperator(ft.partial(jnp.fft.ifft2, norm="ortho"), structure)


def _half_spectrum_modes(shape, norm="ortho", dtype=jnp.complex128):
    axes = tuple(range(len(shape)))
    return lx.FunctionLinearOperator(
        ft.partial(jnp.fft.irfftn, s=shape, axes=axes, norm=norm),
        jax.ShapeDtypeStruct((*shape[:-1], shape[-1] // 2 + 1), dtype),
    )


def _convolution(getkey, dtype, tags=()):
    """A singular 2D periodic convolution, and its matrix."""
    spectrum = jnp.fft.fft2(jr.normal(getkey(), _shape, dtype=dtype))
    spectrum = spectrum.at[1, 2].set(0).at[-1, -2].set(0)

    def fn(x):
        y = jnp.fft.ifft2(spectrum * jnp.fft.fft2(x))
        return y if dtype == jnp.complex128 else y.real

    structure = jax.ShapeDtypeStruct(_shape, dtype)
    operator = lx.FunctionLinearOperator(fn, structure, tags)
    return operator, operator.as_matrix()


@pytest.mark.parametrize("tags", ((), (lx.MinRankTag(15),), (lx.RankTag(18),)))
@pytest.mark.parametrize("dtype", _dtypes)
def test_fourier(tags, dtype, getkey):
    operator, matrix = _convolution(getkey, dtype, tags)
    vector = jr.normal(getkey(), _shape, dtype=dtype)
    solver = lx.Eigenbasis(_fourier_modes())
    state = solver.init(operator, {})
    for transform, op, transformed_state in (
        (lambda x: x, operator, state),
        (lambda x: x.T, operator.T, solver.transpose(state, {})[0]),
        (jnp.conj, lx.conj(operator), solver.conj(state, {})[0]),
    ):
        a = transform(matrix)
        pinv = jnp.linalg.pinv(a, rtol=1e-10)
        x = lx.linear_solve(op, vector, solver, state=transformed_state).value
        assert tree_allclose(x.reshape(-1), pinv @ vector.reshape(-1))
        for space, projection in (
            (lx.row_space, pinv @ a),
            (lx.null_space, jnp.eye(20) - pinv @ a),
        ):
            z = space(op, solver, state=transformed_state).as_matrix()
            assert z.dtype == dtype
            assert tree_allclose(z @ z.conj().T, projection)
            if space is lx.null_space:
                assert z.shape[1] == 20 - lx.min_rank(op)


@pytest.mark.parametrize("dtype", _dtypes)
def test_invalid(dtype, getkey):
    operator, _ = _convolution(getkey, dtype)
    vector = jnp.ones(_shape, dtype)

    def solve(modes, **kwargs):
        return lx.linear_solve(operator, vector, lx.Eigenbasis(modes, **kwargs)).value

    if dtype == jnp.float64:
        # Then the exact conjugate of this mode is not a mode.
        structure = jax.ShapeDtypeStruct(_shape, jnp.complex128)
        fn = lambda c: jnp.fft.ifft2(c.at[1, 1].multiply(jnp.exp(0.7j)), norm="ortho")
        with pytest.raises(eqx.EquinoxRuntimeError, match="differ by a phase"):
            solve(lx.FunctionLinearOperator(fn, structure))
    with pytest.raises(ValueError, match="same structure"):
        solve(lx.MatrixLinearOperator(jnp.eye(20)))
    fewer = lx.MatrixLinearOperator(jnp.eye(20)[:, :3])
    square = lx.MatrixLinearOperator(jnp.eye(20))
    with pytest.raises(ValueError, match="given 3 modes"):
        lx.linear_solve(square, jnp.ones(20), lx.Eigenbasis(fewer, well_posed=True))


@pytest.mark.parametrize("dtype", _dtypes)
def test_fewer_modes(dtype, getkey):
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (8, 3), dtype=dtype))
    w = jr.uniform(getkey(), (3,), minval=1, maxval=2).astype(dtype)
    operator = lx.MatrixLinearOperator((q * w[None]) @ q.conj().T)
    solver = lx.Eigenbasis(lx.MatrixLinearOperator(q))
    vector = jr.normal(getkey(), (8,), dtype=dtype)
    expected = lx.linear_solve(operator, vector, lx.SVD()).value
    assert tree_allclose(lx.linear_solve(operator, vector, solver).value, expected)
    z = lx.null_space(operator, solver).as_matrix()
    assert tree_allclose(z @ z.conj().T, jnp.eye(8) - q @ q.conj().T)


@pytest.mark.parametrize("dtype", _dtypes)
def test_jvp_modes_depend_on_operator(dtype, getkey):
    a, t_a = (jr.normal(getkey(), (6, 6), dtype=dtype) for _ in range(2))
    a, t_a = a + a.conj().T, t_a + t_a.conj().T
    vector = jr.normal(getkey(), (6,), dtype=dtype)

    def solve(a):
        _, v = jnp.linalg.eigh(a)
        solver = lx.Eigenbasis(lx.MatrixLinearOperator(v), well_posed=True)
        return lx.linear_solve(lx.MatrixLinearOperator(a), vector, solver).value

    out, t_out = eqx.filter_jvp(solve, (a,), (t_a,))
    expected, t_expected = eqx.filter_jvp(
        lambda a: jnp.linalg.solve(a, vector), (a,), (t_a,)
    )
    assert tree_allclose(out, expected)
    assert tree_allclose(t_out, t_expected)


def test_recompilation(getkey):
    num_traces = 0

    @eqx.filter_jit
    def solve(operator, vector, solver, state):
        nonlocal num_traces
        num_traces += 1
        return lx.linear_solve(operator, vector, solver, state=state).value

    q, _ = jnp.linalg.qr(jr.normal(getkey(), (6, 6)))
    for modes in (lx.MatrixLinearOperator(q), _fourier_modes()):
        solver = lx.Eigenbasis(modes)
        num_traces = 0
        for _ in range(2):
            if isinstance(modes, lx.MatrixLinearOperator):
                w = jr.normal(getkey(), (6,))
                operator = lx.MatrixLinearOperator((q * w[None]) @ q.T)
                vector = jnp.ones(6)
            else:
                w = jr.normal(getkey(), ())
                operator = (
                    lx.IdentityLinearOperator(jax.ShapeDtypeStruct(_shape, jnp.float64))
                    * w
                )
                vector = jnp.ones(_shape)
            solve(operator, vector, solver, solver.init(operator, {}))
        assert num_traces == 1


@pytest.mark.parametrize("tags", ((), (lx.MinRankTag(1),)))
@pytest.mark.parametrize("shape", ((1,), (2,), (7,), (8,), (4, 5), (4, 6), (3, 4, 2)))
def test_half_spectrum(shape, tags, getkey):
    spectrum = jnp.fft.fftn(jr.normal(getkey(), shape))
    # The second is a conjugate pair with a coefficient each in the half spectrum, if
    # there is more than one dimension.
    for index in ((1,) * len(shape), (1,) + (0,) * (len(shape) - 1)):
        if math.prod(shape) > 2:
            spectrum = spectrum.at[index].set(0).at[tuple(-i for i in index)].set(0)
    structure = jax.ShapeDtypeStruct(shape, jnp.float64)
    operator = lx.FunctionLinearOperator(
        lambda x: jnp.fft.ifftn(spectrum * jnp.fft.fftn(x)).real, structure, tags
    )
    matrix = operator.as_matrix()
    vector = jr.normal(getkey(), shape)
    solver = lx.Eigenbasis(_half_spectrum_modes(shape))
    state = solver.init(operator, {})
    for transform, op, transformed_state in (
        (lambda x: x, operator, state),
        (lambda x: x.T, operator.T, solver.transpose(state, {})[0]),
    ):
        a = transform(matrix)
        pinv = jnp.linalg.pinv(a, rtol=1e-10)
        solution = lx.linear_solve(op, vector, solver, state=transformed_state)
        assert tree_allclose(solution.value.reshape(-1), pinv @ vector.reshape(-1))
        assert solution.stats["rank"] == jnp.linalg.matrix_rank(a, rtol=1e-10)
        n = len(a)
        for space, projection in (
            (lx.row_space, pinv @ a),
            (lx.null_space, jnp.eye(n) - pinv @ a),
        ):
            z = space(op, solver, state=transformed_state).as_matrix()
            assert z.dtype == jnp.float64
            assert tree_allclose(z @ z.T, projection)
            assert z.shape[1] == (n if space is lx.row_space else n - lx.min_rank(op))
    s = jnp.linalg.svd(matrix, compute_uv=False)
    s = jnp.where(s > 1e-10 * s[0], s, 1)
    _, logabsdet = lx.slogdet(operator, solver)
    assert tree_allclose(logabsdet, jnp.sum(jnp.log(s)))


@pytest.mark.parametrize("n", (7, 8))
def test_matches_circulant(n, getkey):
    column, t_column = jr.normal(getkey(), (n,)), jr.normal(getkey(), (n,))
    vector = jr.normal(getkey(), (n,))

    def solve(solver):
        def fn(column):
            operator = lx.CirculantLinearOperator(column)
            x = lx.linear_solve(operator, vector, solver).value
            return x, lx.slogdet(operator, solver)

        (x, slogdet), (t_x, (_, t_logabsdet)) = eqx.filter_jvp(
            fn, (column,), (t_column,)
        )
        return x, slogdet, t_x, t_logabsdet

    def eigenvalues(operator):
        return jnp.fft.rfft(lx.first_column(operator))

    for well_posed, norm, fn in (
        (True, "ortho", None),
        (False, "backward", None),
        (True, "backward", eigenvalues),
        (False, "ortho", eigenvalues),
    ):
        modes = _half_spectrum_modes((n,), norm)
        out = solve(lx.Eigenbasis(modes, eigenvalues=fn, well_posed=well_posed))
        assert tree_allclose(out, solve(lx.Circulant(well_posed=well_posed)))


def test_invalid_half_spectrum(getkey):
    operator = lx.CirculantLinearOperator(jr.normal(getkey(), (6,)))
    vector = jnp.ones(6)
    fn = lambda c: jnp.fft.irfft(c.at[1].multiply(1.1), n=6)
    structure = jax.ShapeDtypeStruct((4,), jnp.complex128)
    with pytest.raises(eqx.EquinoxRuntimeError, match="have the same norm"):
        lx.Eigenbasis(lx.FunctionLinearOperator(fn, structure))
    solver = lx.Eigenbasis(_half_spectrum_modes((6,)))
    operator = lx.CirculantLinearOperator(jr.normal(getkey(), (6,), jnp.complex128))
    with pytest.raises(ValueError, match="only be used for a real operator"):
        lx.linear_solve(operator, vector.astype(jnp.complex128), solver)


def _cosine_modes(shape, dtype=jnp.float64):
    fn = ft.partial(jax.scipy.fft.idctn, norm="ortho")
    return lx.FunctionLinearOperator(fn, jax.ShapeDtypeStruct(shape, dtype))


def _neumann_laplacian(x):
    p = jnp.pad(x, 1, mode="edge")
    return 4 * x - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]


def _neumann_eigenvalues(shape):
    x, y = (4 * jnp.sin(jnp.pi * jnp.arange(0.0, n) / (2 * n)) ** 2 for n in shape)
    return x[:, None] + y[None]


@pytest.mark.parametrize("known", (False, True))
@pytest.mark.parametrize("modes_scale", (1.0, 3.0))
def test_neumann_laplacian(known, modes_scale, getkey):
    shape = (6, 7)
    structure = jax.ShapeDtypeStruct(shape, jnp.float64)
    tags = (lx.symmetric_tag, lx.RankTag(41))
    operator = lx.FunctionLinearOperator(_neumann_laplacian, structure, tags)
    vector = jr.normal(getkey(), shape)
    modes = _cosine_modes(shape)
    scaled = lx.FunctionLinearOperator(lambda c: modes_scale * modes.mv(c), structure)
    if known:
        solver = lx.Eigenbasis(
            scaled, eigenvalues=lambda _: _neumann_eigenvalues(shape), rcond=0
        )
    else:
        solver = lx.Eigenbasis(scaled)
    x = lx.linear_solve(operator, vector, solver).value
    assert tree_allclose(_neumann_laplacian(x), vector - jnp.mean(vector))
    assert tree_allclose(jnp.mean(x), jnp.array(0.0))
    z = lx.null_space(operator, solver).as_matrix()
    assert tree_allclose(z @ z.T, jnp.full((42, 42), 1 / 42))


def test_invalid_eigenvalues():
    operator = lx.MatrixLinearOperator(jnp.eye(3))
    solver = lx.Eigenbasis(operator, eigenvalues=lambda _: jnp.ones(2))
    with pytest.raises(ValueError, match="return the same structure"):
        lx.linear_solve(operator, jnp.ones(3), solver)


class _Screened(lx.FunctionLinearOperator):
    c: jax.Array

    def __init__(self, c, shape):
        structure = jax.ShapeDtypeStruct(shape, jnp.float64)
        super().__init__(_neumann_laplacian, structure, lx.symmetric_tag)
        self.c = c

    def mv(self, vector):
        return self.c * vector + super().mv(vector)


@pytest.mark.parametrize("known", (False, True))
def test_slogdet_derivative_closed_form(known):
    shape = (4, 5)
    w = _neumann_eigenvalues(shape)

    @jax.jit
    def fn(c, w):
        # This closes over `w`, which is a tracer, but not one with a derivative.
        eigenvalues = (lambda operator: w + operator.c) if known else None
        solver = lx.Eigenbasis(_cosine_modes(shape), eigenvalues=eigenvalues)
        return lx.slogdet(_Screened(c, shape), solver)[1]

    c = jnp.array(0.7)
    assert tree_allclose(fn(c, w), jnp.sum(jnp.log(w + c)))
    assert tree_allclose(jax.grad(fn)(c, w), jnp.sum(1 / (w + c)))
    assert tree_allclose(jax.grad(jax.grad(fn))(c, w), -jnp.sum(1 / (w + c) ** 2))
    batch_c = jnp.array([0.7, 1.1])
    out = jax.vmap(jax.grad(fn), in_axes=(0, None))(batch_c, w)
    assert tree_allclose(out, jnp.stack([jnp.sum(1 / (w + c)) for c in batch_c]))


@pytest.mark.parametrize("jit", (False, True))
def test_slogdet_eigenvalues_close_over_derivative(jit):
    shape = (4, 5)
    w = _neumann_eigenvalues(shape)

    def fn(c, space):
        solver = lx.Eigenbasis(_cosine_modes(shape), eigenvalues=lambda _: w + c)
        operator = _Screened(c, shape)
        if space == "solve":
            return jnp.sum(lx.linear_solve(operator, w, solver).value)
        return lx.slogdet(operator, solver)[1]

    transform = jax.jit if jit else lambda x: x
    c = jnp.array(0.7)
    with pytest.raises(RuntimeError, match="solver"):
        jax.grad(transform(lambda c: fn(c, "slogdet")))(c)
    # The derivative of a solve does not use the eigenvalues, so this is fine. The sum
    # of the solution is that of `w`, divided by the eigenvalue of the constant mode.
    grad = jax.grad(transform(lambda c: fn(c, "solve")))(c)
    assert tree_allclose(grad, -jnp.sum(w) / c**2)


@pytest.mark.parametrize("known", (False, True))
@pytest.mark.parametrize("half", (False, True))
@pytest.mark.parametrize("transform", ("none", "transpose", "conj"))
@pytest.mark.parametrize("dtype", _dtypes)
def test_slogdet_derivative_nonsymmetric(dtype, transform, half, known, getkey):
    if half and dtype == jnp.complex128:
        pytest.skip("A half spectrum is only for real operators.")
    n = 6
    column = _zero_circulant_modes(jr.normal(getkey(), (n,), dtype))
    t_column = _zero_circulant_modes(jr.normal(getkey(), (n,), dtype))
    if half:
        modes = _half_spectrum_modes((n,), "backward")
    else:
        structure = jax.ShapeDtypeStruct((n,), jnp.complex128)
        modes = lx.FunctionLinearOperator(jnp.fft.ifft, structure)

    def slogdet(solver):
        def fn(column):
            # Untagged, so that nothing else can use that this is circulant.
            matrix = lx.CirculantLinearOperator(column).as_matrix()
            operator = lx.MatrixLinearOperator(matrix)
            state = None
            if transform != "none":
                init = jax.lax.stop_gradient(matrix)
                state = solver.init(lx.MatrixLinearOperator(init), {})
                if transform == "transpose":
                    operator, state = operator.T, solver.transpose(state, {})[0]
                else:
                    operator, state = lx.conj(operator), solver.conj(state, {})[0]
            if state is None:
                return lx.slogdet(operator, solver)
            return lx.slogdet(operator, solver, state=state)

        (sign, lad), (t_sign, t_lad) = eqx.filter_jvp(fn, (column,), (t_column,))
        t_sign = jnp.zeros_like(sign) if t_sign is None else t_sign
        return lad, t_lad, sign, t_sign

    def reference(column):
        w = jnp.fft.fft(column)
        nonzero = jnp.abs(w) > 1e-8
        w = jnp.where(nonzero, w, 1)
        w = w.conj() if transform == "conj" else w
        lad = jnp.sum(jnp.log(jnp.abs(w)))
        sign = jnp.exp(1j * jnp.sum(jnp.angle(w)))
        return (sign if dtype == jnp.complex128 else sign.real), lad

    (sign, lad), (t_sign, t_lad) = jax.jvp(reference, (column,), (t_column,))
    fft = jnp.fft.rfft if half else jnp.fft.fft
    eigenvalues = (lambda op: fft(op.as_matrix()[:, 0])) if known else None
    out = slogdet(lx.Eigenbasis(modes, eigenvalues=eigenvalues))
    assert tree_allclose(out, (lad, t_lad, sign, t_sign))


@pytest.mark.parametrize("space", (lx.null_space, lx.row_space))
def test_basis_is_constant(space):
    shape = (4, 5)
    solver = lx.Eigenbasis(_cosine_modes(shape))

    def fn(scale):
        structure = jax.ShapeDtypeStruct(shape, jnp.float64)
        tags = (lx.symmetric_tag, lx.RankTag(19))
        operator = lx.FunctionLinearOperator(
            lambda x: scale * _neumann_laplacian(x), structure, tags
        )
        return space(operator, solver).as_matrix()

    _, t_out = eqx.filter_jvp(fn, (jnp.array(1.0),), (jnp.array(1.0),))
    assert t_out is None or jnp.all(t_out == 0)


@pytest.mark.parametrize("fn", (lx.slogdet, lx.null_space, lx.row_space))
def test_modes_from_operator_raise(fn, getkey):
    # The modes are not constant, but these derivatives assume that they are.
    a, t_a = jr.normal(getkey(), (4, 4)), jr.normal(getkey(), (4, 4))

    def run(a):
        a = a + a.T
        solver = lx.Eigenbasis(lx.MatrixLinearOperator(jnp.linalg.eigh(a)[1]))
        out = fn(lx.MatrixLinearOperator(a), solver)
        return out[1] if fn is lx.slogdet else out.as_matrix()

    run(a)
    with pytest.raises(RuntimeError, match="solver"):
        jax.jvp(run, (a,), (t_a,))
