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

import math
import typing
import warnings
from collections.abc import Callable
from typing import Any, Literal, NewType, TYPE_CHECKING

import equinox.internal as eqxi
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array, Bool, PyTree, Shaped

from .._misc import strip_weak_dtype, structure_equal
from .._operator import (
    AbstractLinearOperator,
    FunctionLinearOperator,
    IdentityLinearOperator,
    linearise,
    max_rank,
)
from .._tags import partial_isometry_tag, unitary_tag
from .ormqr import ormqr


if TYPE_CHECKING:
    from .base import AbstractLinearSolver


def preconditioner_and_y0(
    operator: AbstractLinearOperator, vector: PyTree[Array], options: dict[str, Any]
):
    structure = operator.in_structure()
    try:
        preconditioner = linearise(options["preconditioner"])
    except KeyError:
        preconditioner = IdentityLinearOperator(structure)
    else:
        if not isinstance(preconditioner, AbstractLinearOperator):
            raise ValueError("The preconditioner must be a linear operator.")
        if not structure_equal(preconditioner.in_structure(), structure):
            raise ValueError(
                "The preconditioner must have `in_structure` that matches the "
                "operator's `in_strucure`."
            )
        if not structure_equal(preconditioner.out_structure(), structure):
            raise ValueError(
                "The preconditioner must have `out_structure` that matches the "
                "operator's `in_structure`."
            )
    try:
        y0 = options["y0"]
    except KeyError:
        y0 = jtu.tree_map(jnp.zeros_like, vector)
    else:
        if not structure_equal(y0, vector):
            raise ValueError(
                "`y0` must have the same structure, shape, and dtype as `vector`"
            )
    return preconditioner, y0


def without_y0(options: dict[str, Any]) -> dict[str, Any]:
    """`options` minus the initial guess `y0`, which belongs to a single solve."""
    return {key: value for key, value in options.items() if key != "y0"}


# This seems to introduce some spurious failure at docgen time.
if hasattr(typing, "GENERATING_DOCUMENTATION") and not TYPE_CHECKING:
    PackedStructures = lambda x: x
else:
    PackedStructures = NewType("PackedStructures", eqxi.Static)


def pack_structures(operator: AbstractLinearOperator) -> PackedStructures:
    structures = (
        strip_weak_dtype(operator.out_structure()),
        strip_weak_dtype(operator.in_structure()),
    )
    leaves, treedef = jtu.tree_flatten(structures)  # handle nonhashable pytrees
    return PackedStructures(eqxi.Static((leaves, treedef)))


def ravel_vector(
    pytree: PyTree[Array], packed_structures: PackedStructures
) -> Shaped[Array, " size"]:
    leaves, treedef = packed_structures.value
    out_structure, _ = jtu.tree_unflatten(treedef, leaves)
    if not structure_equal(pytree, out_structure):
        raise ValueError("pytree does not match out_structure")
    # not using `ravel_pytree` as that doesn't come with guarantees about order
    leaves = jtu.tree_leaves(pytree)
    dtype = jnp.result_type(*leaves)
    return jnp.concatenate([x.astype(dtype).reshape(-1) for x in leaves])


def unravel_solution(
    solution: Shaped[Array, " size"], packed_structures: PackedStructures
) -> PyTree[Array]:
    leaves, treedef = packed_structures.value
    _, in_structure = jtu.tree_unflatten(treedef, leaves)
    leaves, treedef = jtu.tree_flatten(in_structure)
    sizes = np.cumsum([math.prod(x.shape) for x in leaves[:-1]])
    split = jnp.split(solution, sizes)
    assert len(split) == len(leaves)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ignore complex-to-real cast warning
        shaped = [x.reshape(y.shape).astype(y.dtype) for x, y in zip(split, leaves)]
    return jtu.tree_unflatten(treedef, shaped)


def transpose_packed_structures(
    packed_structures: PackedStructures,
) -> PackedStructures:
    leaves, treedef = packed_structures.value
    out_structure, in_structure = jtu.tree_unflatten(treedef, leaves)
    leaves, treedef = jtu.tree_flatten((in_structure, out_structure))
    return PackedStructures(eqxi.Static((leaves, treedef)))


def ravel_columns(matrix: PyTree[Array]) -> Shaped[Array, "size k"]:
    """Flattens a "matrix" of vectors (see `lineax._operator.matmat`): returns a
    `(size, k)` array whose columns are its `k` vectors, each flattened as by
    `ravel_vector`. All leaves must have the same dtype.
    """
    leaves = jtu.tree_leaves(matrix)
    # Not `-1` rows, which can't be inferred if there are no columns.
    return jnp.concatenate(
        [x.reshape(math.prod(x.shape[:-1]), x.shape[-1]) for x in leaves]
    )


def unravel_columns(
    matrix: Shaped[Array, "size k"], structure: PyTree[jax.ShapeDtypeStruct]
) -> PyTree[Array]:
    """The inverse of `ravel_columns`: splits each column of `matrix` into a vector with
    the structure `structure` (e.g. `operator.in_structure()`), and returns these `k`
    vectors as a "matrix" of vectors, with one trailing axis on every leaf.
    """
    leaves, treedef = jtu.tree_flatten(structure)
    sizes = [math.prod(x.shape) for x in leaves]
    split = jnp.split(matrix, np.cumsum(sizes)[:-1])
    num_columns = matrix.shape[-1]
    shaped = [x.reshape(*y.shape, num_columns) for x, y in zip(split, leaves)]
    return jtu.tree_unflatten(treedef, shaped)


def min_rank_message(solver: str, lo: int, values: str) -> str:
    """The error raised when fewer than `lo` of the `values` (e.g. "singular values")
    lie above the rcond cutoff of `solver`.
    """
    return (
        f"lineax.{solver}: the operator was declared (by its rank tags, or by "
        f"composition rules) to have rank at least {lo}, but fewer than {lo} of its "
        f"{values} lie above the rcond threshold in magnitude. Either the rank claim "
        "is incorrect, or the operator is too ill-conditioned for its rank to be "
        "resolved at this `rcond` (e.g. a composition of individually well-conditioned "
        "factors). Remove/loosen the rank tag, decrease `rcond`, or set "
        "`EQX_ON_ERROR=off` to skip this check."
    )


def max_rank_message(solver: str, hi: int, value: str) -> str:
    """The error raised when a `value` (e.g. "singular value") beyond the first `hi`
    lies above the rcond cutoff of `solver`.
    """
    return (
        f"lineax.{solver}: the operator was declared (by its rank tags, or by "
        f"composition rules) to have rank at most {hi}, but it has a {value} above "
        "the rcond threshold beyond that rank. Truncating to the declared rank would "
        "change the solution, so the rank claim appears to be incorrect. "
        "Remove/loosen the rank tag, increase `rcond` if you intend a low-rank "
        "approximation, or set `EQX_ON_ERROR=off` to skip this check."
    )


def check_rank_compat(solver: "AbstractLinearSolver", operator: AbstractLinearOperator):
    """Raises if `solver` assumes full rank but `operator` could not be full rank based
    on its tags or structure. Called in the `init` of each solver that cannot handle
    rank-deficient operators.
    """
    if solver.assume_full_rank():
        dim_bound = min(operator.in_size(), operator.out_size())
        if max_rank(operator) < dim_bound:
            raise ValueError(
                f"Operator is declared to have rank at most {max_rank(operator)}, "
                f"which is less than its full rank of {dim_bound}. This solver "
                f"({type(solver).__name__}) assumes the operator is full rank. Use a "
                "solver with `assume_full_rank() == False` (e.g. "
                "`AutoLinearSolver(well_posed=False)` or `lineax.SVD()`) to handle "
                "rank-deficient systems via the pseudoinverse."
            )


def flat_basis(
    fn: Callable[[Shaped[Array, " k"]], Shaped[Array, " n"]],
    k: int,
    dtype: Any,
    packed_structures: PackedStructures,
    mask: Bool[Array, " k"] | None = None,
) -> AbstractLinearOperator:
    """Wraps `fn`, a linear map from `k` coefficients to the raveled domain with
    orthonormal columns, as a basis operator onto the (possibly PyTree-structured)
    domain.

    If passed, `mask` zeroes out the columns that turned out not to lie in the subspace.
    """

    def mv(c):
        if mask is not None:
            c = jnp.where(mask, c, 0)
        return unravel_solution(fn(c), packed_structures)

    tags = unitary_tag if mask is None else partial_isometry_tag
    return FunctionLinearOperator(mv, jax.ShapeDtypeStruct((k,), dtype), tags)


def spectral_basis(
    v: Shaped[Array, "n k"],
    kept: Bool[Array, " k"],
    ranks: tuple[int, int],
    is_sorted: bool,
    space: Literal["row", "null"],
    packed_structures: PackedStructures,
) -> AbstractLinearOperator:
    """The basis for the row space or null space of an operator, from orthonormal
    columns `v`, of which those that are `kept` span its row space.

    `ranks` is the static `(lo, hi)`, where `compute` uses at most `hi` of the columns,
    and at least `lo` are kept. If `is_sorted` then the kept ones come first, and
    `compute` uses only the leading `hi`. Otherwise `hi` must be `k`.
    """
    n, k = v.shape
    lo, hi = ranks
    # We only know statically that `lo <= rank <= hi`, so take every column that might
    # be in the subspace, and zero out those that are not.
    if space == "row":
        columns = slice(None, hi)
    elif is_sorted or lo == k:
        columns = slice(lo, None)
    else:
        columns = slice(None)
    if lo == hi:
        mask = None  # The rank is known, and was checked in `init`.
    else:
        # With a smaller `target_rank`, there may be columns above the cutoff that
        # `compute` still does not use. They are in the null space of the approximation
        # that it solves with.
        mask = kept & (jnp.arange(k) < hi)
        if space == "null":
            mask = jnp.invert(mask)
        mask = mask[columns]
    basis = v[:, columns]
    num_basis = basis.shape[1]

    if space == "row" or k == n:
        return flat_basis(
            lambda c: jnp.matmul(basis, c, precision=lax.Precision.HIGHEST),
            num_basis,
            v.dtype,
            packed_structures,
            mask,
        )

    # The null space also holds everything orthogonal to `v`. The first `k` columns of
    # the `n x n` unitary `Q`, from a QR decomposition of `v`, span the same space as
    # `v`. So its other `n - k` columns are the rest of the basis, whatever the rank.
    # They are applied without forming them, as that would need `n²` memory.
    h, taus = jnp.linalg.qr(v, mode="raw")  # pyright: ignore
    a = h.T
    if mask is not None:
        mask = jnp.concatenate([mask, jnp.ones(n - k, dtype=bool)])

    def synthesis(c):
        c_v, c_q = c[:num_basis], c[num_basis:]
        z = jnp.pad(c_q, (k, 0))
        qz = ormqr(a, taus, z[:, None], left=True, transpose=False)[:, 0]
        return jnp.matmul(basis, c_v, precision=lax.Precision.HIGHEST) + qz

    return flat_basis(synthesis, num_basis + n - k, v.dtype, packed_structures, mask)
