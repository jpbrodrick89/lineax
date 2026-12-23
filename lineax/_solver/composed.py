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
import operator as op
from collections.abc import Callable
from typing import Any, TypeAlias

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree

from .._operator import (
    AbstractLinearOperator,
    ComposedLinearOperator,
    conj,
    DivLinearOperator,
    IdentityLinearOperator,
    in_dtype,
    is_circulant,
    is_diagonal,
    is_lower_triangular,
    is_negative_semidefinite,
    is_partial_isometry,
    is_positive_semidefinite,
    is_tridiagonal,
    is_upper_triangular,
    linearise,
    max_rank,
    min_rank,
    MulLinearOperator,
    NegLinearOperator,
    rank_range,
    TaggedLinearOperator,
)
from .._solution import RESULTS
from .._tags import RankRangeTag
from .auto import AutoLinearSolver
from .base import AbstractDirectLinearSolver
from .lu import LU
from .misc import adjoint_is_traceable, assumed_rank


class _Adjoint(AbstractDirectLinearSolver[AbstractLinearOperator]):
    """Solves with a partial isometry, whose pseudoinverse is its adjoint."""

    def init(self, operator, options):
        del options
        return linearise(operator.H)

    def compute(self, state, vector, options):
        del options
        return state.mv(vector), RESULTS.successful, {}

    def transpose(self, state, options):
        del options
        return state.T, {}

    def conj(self, state, options):
        del options
        return conj(state), {}

    def slogdet(self, state, options):
        del options
        dtype = in_dtype(state)
        logabsdet = jnp.zeros((), jnp.finfo(dtype).dtype)
        if state.in_size() != state.out_size():
            return jnp.full((), jnp.nan, dtype), logabsdet
        # Only the sign needs a factorisation. It is computed here, rather than in
        # `init`, so that under JIT it is eliminated by DCE if the sign is unused.
        lu = LU()
        sign, _ = lu.slogdet(lu.init(state, {}), {})
        return sign.conj(), logabsdet

    def assume_full_rank(self):
        return False


#
# Splitting. Below, a "chain" is a list of operators, representing their composition.
#

_Rescale: TypeAlias = Callable[[AbstractLinearOperator], AbstractLinearOperator]


def _inner_sizes(operator: AbstractLinearOperator) -> frozenset[int]:
    """The size of every inner dimension of a (possibly wrapped) composition."""
    if isinstance(
        operator,
        TaggedLinearOperator
        | MulLinearOperator
        | DivLinearOperator
        | NegLinearOperator,
    ):
        return _inner_sizes(operator.operator)
    if isinstance(operator, ComposedLinearOperator):
        op1, op2 = operator.operator1, operator.operator2
        return _inner_sizes(op1) | {op1.in_size()} | _inner_sizes(op2)
    return frozenset()


def _is_banded(operator: AbstractLinearOperator) -> bool:
    return is_diagonal(operator) or is_tridiagonal(operator) or is_circulant(operator)


def _is_isometry(operator: AbstractLinearOperator) -> bool:
    """Whether `A^H A = I`, so that `(AB)^+ = B^+ A^H` for any `B`. (This does not hold
    for every partial isometry `A`, e.g. a projector.)"""
    return (
        is_partial_isometry(operator)
        and min_rank(operator) == operator.in_size()
        and adjoint_is_traceable(operator)
    )


def _is_coisometry(operator: AbstractLinearOperator) -> bool:
    """Whether `B B^H = I`, so that `(AB)^+ = B^H A^+` for any `A`."""
    return (
        is_partial_isometry(operator)
        and min_rank(operator) == operator.out_size()
        and adjoint_is_traceable(operator)
    )


def _keep_whole(operator: AbstractLinearOperator) -> bool:
    """Whether `operator` is cheaper to solve as a whole than by splitting it."""
    if _is_banded(operator) or _is_isometry(operator) or _is_coisometry(operator):
        return True
    # A product of triangular operators is cheaper to split, but not one that is only
    # known to be triangular by its tags.
    return isinstance(operator, TaggedLinearOperator) and any(
        check(operator) and not check(operator.operator)
        for check in (is_lower_triangular, is_upper_triangular)
    )


def _flatten(
    operator: AbstractLinearOperator, stop: Callable[[AbstractLinearOperator], bool]
) -> tuple[list[AbstractLinearOperator], list[_Rescale]]:
    """Flattens `operator` into a chain, along with the scalings taken out of it. Does
    not look inside operators for which `stop` is true, as this would lose their tags.
    """
    if not stop(operator):
        if isinstance(operator, TaggedLinearOperator):
            return _flatten(operator.operator, stop)
        if isinstance(operator, NegLinearOperator):
            chain, scalings = _flatten(operator.operator, stop)
            return chain, [*scalings, op.neg]
        if isinstance(operator, MulLinearOperator | DivLinearOperator):
            chain, scalings = _flatten(operator.operator, stop)
            fn = op.mul if isinstance(operator, MulLinearOperator) else op.truediv
            scalar = operator.scalar
            return chain, [*scalings, lambda x: fn(x, scalar)]
        if isinstance(operator, ComposedLinearOperator):
            chain1, scalings1 = _flatten(operator.operator1, stop)
            chain2, scalings2 = _flatten(operator.operator2, stop)
            return chain1 + chain2, scalings1 + scalings2
    return [operator], []


def _compose(chain: list[AbstractLinearOperator]) -> AbstractLinearOperator:
    return ft.reduce(op.matmul, chain)


def _cut(
    operator: AbstractLinearOperator, rank: int
) -> tuple[list[AbstractLinearOperator], list[_Rescale]]:
    """Cuts `operator`, of rank `rank`, wherever an inner dimension has size `rank`.

    Each piece then has full rank, and a piece on the left of a cut has full column rank
    whilst one on the right has full row rank, for which `(AB)^+ = B^+ A^+`.
    """
    chain, scalings = _flatten(
        operator, lambda x: rank not in _inner_sizes(x) or _keep_whole(x)
    )
    pieces = [chain[0]]
    for x in chain[1:]:
        merged = pieces[-1] @ x
        # Banded products are cheaper to solve as a whole.
        if x.out_size() != rank or _is_banded(merged):
            pieces[-1] = merged
        else:
            pieces.append(x)
    return pieces, scalings


def _peel(
    piece: AbstractLinearOperator,
) -> tuple[
    list[AbstractLinearOperator],
    AbstractLinearOperator | None,
    list[AbstractLinearOperator],
    list[_Rescale],
]:
    """Takes isometries off the left of `piece`, and coisometries off its right. This is
    valid whatever the rank of the rest, the "core", which has the same rank as `piece`.
    """
    chain, scalings = _flatten(piece, _keep_whole)
    left, right = [], []
    while chain and _is_isometry(chain[0]):
        left.append(chain.pop(0))
    while chain and _is_coisometry(chain[-1]):
        right.insert(0, chain.pop())
    if not left and not right:
        return [], piece, [], []  # Not flattened, to preserve any tags.
    return left, _compose(chain) if chain else None, right, scalings


def _static_sign(operator: AbstractLinearOperator, rank: int | None) -> int | None:
    """The sign of the (pseudo)determinant of `operator`, i.e. the product of its
    nonzero eigenvalues, if this follows from its tags and structure.
    """
    if is_positive_semidefinite(operator):
        return 1
    if is_negative_semidefinite(operator) and rank is not None:
        return (-1) ** rank
    return None


def _split(
    solver: "Composed", operator: AbstractLinearOperator
) -> list[tuple[AbstractDirectLinearSolver, AbstractLinearOperator]]:
    """Splits `operator` into a chain, along with the solver to use for each part."""
    dim_bound = min(operator.in_size(), operator.out_size())
    inner_sizes = _inner_sizes(operator)
    if solver.well_posed is True:
        if operator.in_size() != operator.out_size():
            raise ValueError(
                "Cannot use `Composed(well_posed=True)` with a non-square operator. "
                "Use `well_posed=None` instead."
            )
        if max_rank(operator) < dim_bound:
            raise ValueError(
                f"Cannot use `Composed(well_posed=True)` with an operator of rank at "
                f"most {max_rank(operator)}, which is less than its full rank of "
                f"{dim_bound}. Use `well_posed=None` instead."
            )

    if dim_bound == 0 or 0 in inner_sizes:
        return [(_Adjoint(), operator)]  # The zero map.

    rank = assumed_rank(solver, operator)
    pieces, scalings = _cut(operator, rank)
    chain = []
    for piece in pieces:
        left, core, right, scalings_i = _peel(piece)
        scalings = scalings + scalings_i
        chain.extend((_Adjoint(), x) for x in left)
        if core is not None:
            chain.append((None, core))
        chain.extend((_Adjoint(), x) for x in right)
    has_adjoint = any(s is not None for s, _ in chain)
    if rank not in inner_sizes and not has_adjoint:
        msg = (
            "`Composed` cannot split this operator. It must be a composition with an "
            f"inner dimension of size {rank}, its "
        )
        if solver.well_posed is False:
            msg += (
                "minimum rank based on its tags and structure, or start or end with a "
                "(co)isometry. If its factors are full rank, then tag them with "
                "`lineax.full_rank_tag`, or use `Composed(well_posed=None)`. Otherwise "
                "use `AutoLinearSolver(well_posed=False)`."
            )
        else:
            msg += (
                "maximum rank based on its tags and structure, or start or end with a "
                "(co)isometry. Use `AutoLinearSolver` instead."
            )
        raise ValueError(msg)

    if scalings:
        # Give the scalars to a single core, whose solver then handles one that is zero.
        if all(s is not None for s, _ in chain):
            # Between the isometries and the coisometries, where the size is the rank.
            index = next(
                (i for i, (_, x) in enumerate(chain) if not _is_isometry(x)), None
            )
            if index is None:
                structure = chain[-1][1].in_structure()
                chain.append((None, IdentityLinearOperator(structure)))
            else:
                structure = chain[index][1].out_structure()
                chain.insert(index, (None, IdentityLinearOperator(structure)))
        index = [s is None for s, _ in chain].index(True)
        _, core = chain[index]
        for rescale in scalings:
            core = rescale(core)
        chain[index] = (None, core)

    # Splitting loses any rank tags on the composition. Every core has the same rank as
    # the composition, so add them back: the upper bound may not follow from the core
    # itself, and with `well_posed=False` the lower bound gives a cheaper solver if it
    # is full rank, and is otherwise checked.
    rank_tag = RankRangeTag(*rank_range(operator))
    out = []
    for piece_solver, x in chain:
        if piece_solver is None:
            x = TaggedLinearOperator(x, rank_tag)
            piece_solver = AutoLinearSolver(solver.well_posed)
        out.append((piece_solver, x))
    return out


# `(parts, (nonsingular, sign))`. For each part, in the order that they are solved,
# `parts` has its solver and state. `nonsingular` is whether the operator is square, and
# either guaranteed or assumed to be nonsingular. `sign` is that of its
# (pseudo)determinant, if known statically.
_ComposedState: TypeAlias = tuple[
    tuple[tuple[AbstractDirectLinearSolver, Any], ...], eqxi.Static
]


class Composed(AbstractDirectLinearSolver[_ComposedState]):
    """Solver for compositions of linear operators, e.g. `A @ B @ C`, that solves with
    one factor at a time where this is valid, using [`lineax.AutoLinearSolver`][] for
    each.

    !!! warning

        This solver is experimental, and may change without notice.

    This can be much cheaper than multiplying the factors together, as it makes use of
    the structure of each one. For example if `L` and `U` are triangular, then `L @ U`
    takes two triangular solves; if `U` and `V` are tall, then the low-rank `U @ V.T`
    takes two QR decompositions.

    In general $(AB)^\\dagger \\neq B^\\dagger A^\\dagger$, so not every composition
    can be split. This solver splits

    - at every inner dimension whose size is the rank of the operator;
    - after an operator with orthonormal columns, or before one with orthonormal rows
        (e.g. tagged with [`lineax.unitary_tag`][]), whatever the other factors are.
        Solving with these takes only a matrix-vector product.

    Any other factors are multiplied together. So are those whose product is diagonal,
    tridiagonal or circulant, as this is cheaper. An error is raised if the operator
    cannot be split at all.

    What is assumed about the rank of the operator depends on `well_posed`:

    - `well_posed=True`: the operator is square and nonsingular.
    - `well_posed=None`: the operator has the maximum rank possible based on its tags
        and structure, [`lineax.max_rank`][]. Unlike for [`lineax.AutoLinearSolver`][],
        this need not be full rank, e.g. for `U @ V.T` as above.
    - `well_posed=False`: nothing. The operator is only split where its tags and
        structure guarantee that this is valid, which usually means tagging the factors
        with [`lineax.full_rank_tag`][]. The pseudoinverse solution is returned.

    If these assumptions or tags are wrong then this usually results in an error, but
    this is not guaranteed: it may instead silently give an incorrect solution.
    """

    well_posed: bool | None

    def init(
        self, operator: AbstractLinearOperator, options: dict[str, Any]
    ) -> _ComposedState:
        del options
        parts = tuple((s, s.init(x, {})) for s, x in _split(self, operator))
        rank = assumed_rank(self, operator)
        nonsingular = rank == operator.in_size() == operator.out_size()
        exact = self.assume_full_rank() or rank == max_rank(operator)
        sign = _static_sign(operator, rank if exact else None)
        return parts, eqxi.Static((nonsingular, sign))

    def compute(
        self, state: _ComposedState, vector: PyTree[Array], options: dict[str, Any]
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        del options
        result = RESULTS.successful
        parts, _ = state
        for solver, solver_state in parts:
            vector, new_result, _ = solver.compute(solver_state, vector, {})
            result = RESULTS.where(result == RESULTS.successful, new_result, result)
        return vector, result, {}

    def transpose(self, state: _ComposedState, options: dict[str, Any]):
        del options
        parts, static = state
        parts = tuple((s, s.transpose(x, {})[0]) for s, x in reversed(parts))
        return (parts, static), {}

    def conj(self, state: _ComposedState, options: dict[str, Any]):
        del options
        parts, static = state
        parts = tuple((s, s.conj(x, {})[0]) for s, x in parts)
        return (parts, static), {}

    def slogdet(
        self, state: _ComposedState, options: dict[str, Any]
    ) -> tuple[Array, Array]:
        del options
        # The absolute (pseudo)determinant is the product of the nonzero singular
        # values, which is multiplicative over every split that we make. The sign is
        # only multiplicative if the parts are all square and nonsingular.
        parts, static = state
        nonsingular, static_sign = static.value
        signs, logabsdets = zip(*[s.slogdet(x, {}) for s, x in parts])
        with jax.numpy_dtype_promotion("standard"):  # Real and complex factors.
            sign = ft.reduce(op.mul, signs)
            logabsdet = ft.reduce(op.add, logabsdets)
        if static_sign is not None:
            sign = jnp.full_like(sign, static_sign)
        elif not nonsingular:
            sign = jnp.full_like(sign, jnp.nan)
        return sign, logabsdet

    def assume_full_rank(self):
        return self.well_posed is not False


Composed.__init__.__doc__ = """**Arguments:**

- `well_posed`: what to assume about the rank of the operator, as discussed above.
"""
