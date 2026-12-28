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

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array, Bool, PyTree, Shaped

from .._misc import resolve_rcond, strip_weak_dtype, structure_equal
from .._operator import (
    AbstractLinearOperator,
    FunctionLinearOperator,
    IdentityLinearOperator,
    linearise,
    max_rank,
    rank_range,
)
from .._tags import partial_isometry_tag, unitary_tag
from .ormqr import ormqr


if TYPE_CHECKING:
    from .base import AbstractLinearSolver
    from .circulant import Circulant
    from .diagonal import Diagonal
    from .hevd import AbstractHEVD
    from .svd import AbstractSVD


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


def above_cutoff(magnitudes: Array, cutoff: Array) -> Array:
    """The mask of the values (e.g. singular values) that a pseudoinverse should not
    treat as zero, given their `magnitudes`.

    This is `magnitudes > cutoff`, except that it is true if either is `nan`. A `nan`
    among the values usually makes the cutoff `nan` too, and `>` would then treat every
    value as zero, and so hide it.
    """
    # Not <, or this fails with a matrix of all-zeros.
    return jnp.invert(magnitudes <= cutoff)


def check_rank_range(
    solver: "AbstractHEVD | AbstractSVD | Circulant | Diagonal",
    operator: AbstractLinearOperator,
    values: Array,
    kept_rank: int | None = None,
) -> Array:
    """Returns `values`, but raises if the number of them that `solver` treats as
    nonzero is not within the declared rank range of `operator`. These must be all of
    its singular values (or its eigenvalues, if it is normal), or those of a sketch of
    it, in any order. Does not raise for `nan`s, about which nothing is known.

    If `kept_rank` is less than the declared upper bound then `solver` truncates to it
    on purpose, so the upper bound is not checked, and a lower bound above it is checked
    only up to it: if the operator has rank at least `lo > kept_rank`, then the
    `kept_rank` values that a sketch keeps all lie above the cutoff (almost surely).

    With `rcond=0`, no value is negligible because of its size, so there is no tolerance
    with which to judge those that `solver` leaves out. So the upper bound is not
    checked then either, unless `kept_rank` is `None`, for a solver that does not
    truncate.
    """
    (size,) = values.shape
    lo, hi = rank_range(operator)
    if kept_rank is not None and kept_rank < hi:
        lo, hi = min(lo, kept_rank), size
    if solver.assume_full_rank() or (lo == 0 and hi >= size):
        return values
    name = type(solver).__name__
    magnitudes = jnp.abs(values)
    rcond = resolve_rcond(
        solver.rcond, operator.in_size(), operator.out_size(), magnitudes.dtype
    )
    cutoff = rcond * jnp.max(magnitudes)
    if lo == kept_rank:
        hint = "use `rcond=0` if you are certain of the rank, "
    else:
        hint = ""
    if lo > 0:
        values = eqx.error_if(
            values,
            jnp.sum(magnitudes <= cutoff) > size - lo,
            f"lineax.{name}: the operator was declared (by its rank tags, or by "
            f"composition rules) to have rank at least {lo}, but fewer than {lo} of "
            "its singular values lie above the rcond threshold. Either the rank claim "
            "is incorrect, or the operator is too ill-conditioned for its rank to be "
            "resolved at this `rcond` (e.g. a composition of individually "
            "well-conditioned factors). Remove/loosen the rank tag, decrease `rcond`, "
            f"{hint}or set `EQX_ON_ERROR=off` to skip this check.",
        )
    if hi < size:
        too_many = jnp.sum(magnitudes > cutoff) > hi
        if kept_rank is not None:
            # If `rcond` is a constant zero then XLA removes the check altogether.
            too_many = too_many & (rcond > 0)
        values = eqx.error_if(
            values,
            too_many,
            f"lineax.{name}: the operator was declared (by its rank tags, or by "
            f"composition rules) to have rank at most {hi}, but more than {hi} of its "
            "singular values lie above the rcond threshold. Truncating to the declared "
            "rank would change the solution, so the rank claim appears to be "
            "incorrect. Remove/loosen the rank tag, increase `rcond` if you intend a "
            f"low-rank approximation, {hint}or set `EQX_ON_ERROR=off` to skip this "
            "check.",
        )
    return values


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
    space: Literal["row", "null"],
    packed_structures: PackedStructures,
) -> AbstractLinearOperator:
    """The basis for the row space or null space of an operator, from orthonormal
    columns `v`, of which those that are `kept` span its row space.

    `ranks` is the static `(lo, hi)`, where `compute` uses only the leading `hi`
    columns. For the null space, at least the leading `lo` must be kept.
    """
    n, k = v.shape
    lo, hi = ranks
    # We only know statically that `lo <= rank <= hi`, so take every column that might
    # be in the subspace, and zero out those that are not.
    columns = slice(None, hi) if space == "row" else slice(lo, None)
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
