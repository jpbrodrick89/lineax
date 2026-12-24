import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from .helpers import tree_allclose


# These errors are often a user's first encounter with tags, `invert`, etc., so check
# that each says how to fix the problem, and that the fix works.


def _psd_matrix(getkey):
    matrix = jr.normal(getkey(), (4, 4))
    return matrix @ matrix.T + jnp.eye(4)


@pytest.mark.parametrize(
    "solver, tag",
    (
        (lx.CG(rtol=1e-10, atol=1e-10), "positive_semidefinite_tag"),
        (lx.Cholesky(), "positive_semidefinite_tag"),
        (lx.HEVD(), "hermitian_tag"),
    ),
)
def test_untagged_solver(getkey, solver, tag):
    matrix = _psd_matrix(getkey)
    vector = jr.normal(getkey(), (4,))
    with pytest.raises(ValueError, match=tag):
        lx.linear_solve(lx.MatrixLinearOperator(matrix), vector, solver)
    operator = lx.MatrixLinearOperator(matrix, getattr(lx, tag))
    out = lx.linear_solve(operator, vector, solver).value
    assert tree_allclose(out, jnp.linalg.solve(matrix, vector), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("tag", ("positive_semidefinite_tag", "hermitian_tag"))
def test_untagged_inv_quad(getkey, tag):
    matrix = _psd_matrix(getkey)
    vector = jr.normal(getkey(), (4,))
    with pytest.raises(ValueError, match=tag):
        lx.inv_quad(lx.MatrixLinearOperator(matrix), vector)
    out = lx.inv_quad(lx.MatrixLinearOperator(matrix, getattr(lx, tag)), vector)
    assert tree_allclose(out, vector @ jnp.linalg.solve(matrix, vector))


def test_non_square_default_solver(getkey):
    operator = lx.MatrixLinearOperator(jr.normal(getkey(), (5, 3)))
    with pytest.raises(ValueError, match="well_posed=None.*well_posed=False"):
        lx.linear_solve(operator, jnp.ones(5))


@pytest.mark.parametrize("pytree", (False, True))
def test_matrix_right_hand_side(getkey, pytree):
    matrix = _psd_matrix(getkey)
    rhs = jr.normal(getkey(), (4, 2))
    operator = lx.MatrixLinearOperator(matrix)
    true_out = jnp.linalg.solve(matrix, rhs)
    if pytree:
        struct = {"a": jax.ShapeDtypeStruct((4,), matrix.dtype)}
        operator = lx.FunctionLinearOperator(lambda x: {"a": matrix @ x["a"]}, struct)
        rhs = {"a": rhs}
        true_out = {"a": true_out}
    solver = lx.AutoLinearSolver(well_posed=True)
    with pytest.raises(ValueError, match="invert"):
        lx.linear_solve(operator, rhs, solver)
    out = jax.vmap(lx.invert(operator, solver).mv, in_axes=-1, out_axes=-1)(rhs)
    assert tree_allclose(out, true_out)


def test_mismatched_right_hand_side():
    # Not a matrix of right-hand sides, so `vmap` isn't suggested.
    operator = lx.MatrixLinearOperator(jnp.eye(4))
    with pytest.raises(ValueError, match="structures do not match") as info:
        lx.linear_solve(operator, jnp.ones((3, 2)))
    assert "vmap" not in str(info.value)


@pytest.mark.parametrize(
    "solver",
    (
        lx.CG(rtol=1e-6, atol=1e-6),
        lx.GMRES(rtol=1e-6, atol=1e-6),
        lx.BiCGStab(rtol=1e-6, atol=1e-6),
        lx.Normal(lx.CG(rtol=1e-6, atol=1e-6)),
    ),
)
def test_raw_array_preconditioner(getkey, solver):
    operator = lx.MatrixLinearOperator(
        _psd_matrix(getkey), lx.positive_semidefinite_tag
    )
    options = {"preconditioner": jnp.eye(4)}
    with pytest.raises(ValueError, match="MatrixLinearOperator"):
        lx.linear_solve(operator, jnp.ones(4), solver, options=options)


def test_untagged_preconditioner(getkey):
    operator = lx.MatrixLinearOperator(
        _psd_matrix(getkey), lx.positive_semidefinite_tag
    )
    options = {"preconditioner": lx.MatrixLinearOperator(jnp.eye(4))}
    with pytest.raises(ValueError, match="positive_semidefinite_tag"):
        lx.linear_solve(
            operator, jnp.ones(4), lx.CG(rtol=1e-6, atol=1e-6), options=options
        )
