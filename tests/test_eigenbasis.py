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

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from .helpers import tree_allclose


_shape = (4, 5)
_dtypes = (jnp.float64, jnp.complex128)


def _fourier_modes(structure=jax.ShapeDtypeStruct(_shape, jnp.complex128)):
    return lx.FunctionLinearOperator(ft.partial(jnp.fft.ifft2, norm="ortho"), structure)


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
