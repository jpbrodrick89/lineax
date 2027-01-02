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


import dataclasses
import functools as ft
import operator as op
from typing import Any, TypeAlias

import equinox as eqx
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
    maps_complex_to_real,
    maps_real_to_complex,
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
from .misc import (
    adjoint_is_traceable,
    assumed_rank,
    check_rank_compat,
    check_real_or_complex,
)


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
        if max_rank(state) < max(state.in_size(), state.out_size()):
            # Non-square, or the zero map.
            return jnp.array(jnp.nan, dtype), logabsdet
        # Only the sign needs a factorisation. It is computed here, rather than in
        # `init`, so that under JIT it is eliminated by DCE if the sign is unused.
        solver = AutoLinearSolver(well_posed=True)
        sign, _ = solver.slogdet(solver.init(state, {}), {})
        return sign.conj(), logabsdet

    def slogdet_jvp(self, operator, t_operator, state, options):
        del operator, t_operator, state, options
        return None

    def assume_full_rank(self):
        # The adjoint is the pseudoinverse whatever the rank.
        return False


#
# Splitting. Below, a "chain" is a list of operators, representing their composition.
#

_Chain: TypeAlias = list[AbstractLinearOperator]
_Scaled: TypeAlias = MulLinearOperator | DivLinearOperator | NegLinearOperator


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


def _mixes_real_complex(operator: AbstractLinearOperator) -> bool:
    """Whether `operator` maps real to complex, or complex to real. A composition with
    one of these cannot be split, as the rank of its matrix does not say whether it is
    injective or surjective.
    """
    return maps_real_to_complex(operator) or maps_complex_to_real(operator)


def _has_fast_solver(operator: AbstractLinearOperator) -> bool:
    """Whether solving with `operator` is cheaper than even a triangular solve."""
    return is_diagonal(operator) or is_tridiagonal(operator) or is_circulant(operator)


def _keep_whole(operator: AbstractLinearOperator) -> bool:
    """Whether `operator` is cheaper to solve as a whole than by splitting it."""
    if _has_fast_solver(operator):
        return True
    # If these follow from the factors then it is no worse to split them, but if they
    # are only known from a tag, then that would lose them.
    return isinstance(operator, TaggedLinearOperator) and any(
        check(operator) and not check(operator.operator)
        for check in (
            _is_isometry,
            _is_coisometry,
            is_lower_triangular,
            is_upper_triangular,
        )
    )


def _compose(chain: _Chain) -> AbstractLinearOperator:
    return ft.reduce(op.matmul, chain)


def _can_split(chain: _Chain, rank: int) -> bool:
    return (
        any(x.out_size() == rank for x in chain[1:])
        or _is_isometry(chain[0])
        or _is_coisometry(chain[-1])
    )


def _flatten(
    operator: AbstractLinearOperator, rank: int
) -> tuple[_Chain, list[_Scaled]]:
    """Flattens `operator` into a chain, along with the scaled operators that were
    unwrapped to do so. An operator is only unwrapped if the result can be split, as
    this loses its tags, and the order in which it is multiplied together.
    """
    if _keep_whole(operator):
        return [operator], []
    if isinstance(operator, TaggedLinearOperator):
        chain, scaled = _flatten(operator.operator, rank)
    elif isinstance(operator, _Scaled):
        chain, scaled = _flatten(operator.operator, rank)
        scaled = [*scaled, operator]
    elif isinstance(operator, ComposedLinearOperator):
        if any(map(_mixes_real_complex, (operator.operator1, operator.operator2))):
            return [operator], []
        chain1, scaled1 = _flatten(operator.operator1, rank)
        chain2, scaled2 = _flatten(operator.operator2, rank)
        chain, scaled = chain1 + chain2, scaled1 + scaled2
    else:
        return [operator], []
    return (chain, scaled) if _can_split(chain, rank) else ([operator], [])


def _cut(chain: _Chain, rank: int) -> list[_Chain]:
    """Cuts a chain, whose composition has rank `rank`, wherever an inner dimension has
    size `rank`.

    Each piece then has full rank, and a piece on the left of a cut has full column rank
    whilst one on the right has full row rank, for which `(AB)^+ = B^+ A^+`.
    """
    pieces = [chain[:1]]
    for x in chain[1:]:
        whole = _compose([*pieces[-1], x])
        if _has_fast_solver(whole):
            pieces[-1] = [whole]
        elif x.out_size() == rank:
            pieces.append([x])
        else:
            pieces[-1].append(x)
    return pieces


def _peel(piece: _Chain) -> tuple[_Chain, _Chain, _Chain]:
    """Takes isometries off the left of `piece`, and coisometries off its right. This is
    valid whatever the rank of the rest, the "core", which has the same rank as `piece`.
    """
    start, stop = 0, len(piece)
    while start < stop and _is_isometry(piece[start]):
        start += 1
    while start < stop and _is_coisometry(piece[stop - 1]):
        stop -= 1
    return piece[:start], piece[start:stop], piece[stop:]


def _static_sign(operator: AbstractLinearOperator, rank: int) -> int | None:
    """The sign of the (pseudo)determinant of `operator`, i.e. the product of its
    nonzero eigenvalues, if this follows from its tags and structure. `rank` is its
    assumed rank, of which only the maximum possible can be its exact rank.
    """
    if is_positive_semidefinite(operator):
        return 1
    if is_negative_semidefinite(operator) and rank == max_rank(operator):
        return (-1) ** rank
    return None


def _split(
    solver: "Composed", operator: AbstractLinearOperator
) -> list[tuple[AbstractDirectLinearSolver, AbstractLinearOperator]]:
    """Splits `operator` into a chain, along with the solver to use for each part."""
    if solver.well_posed is True:
        if operator.in_size() != operator.out_size():
            raise ValueError(
                "Cannot use `Composed(well_posed=True)` with a non-square operator. "
                "Use `well_posed=None` instead."
            )
        check_rank_compat(solver, operator)
    if max_rank(operator) == 0:
        return [(_Adjoint(), operator)]  # The zero map.

    if not is_diagonal(operator):
        # As for `AutoLinearSolver`.
        check_real_or_complex(solver, operator)

    rank = assumed_rank(solver, operator)
    chain, scaled = _flatten(operator, rank)
    if not _can_split(chain, rank) and not _keep_whole(operator):
        kind, hint = (
            (
                "minimum",
                "If its factors are full rank, then tag them with "
                "`lineax.full_rank_tag`, or use `Composed(well_posed=None)`. Otherwise "
                "use `AutoLinearSolver(well_posed=False)`.",
            )
            if solver.well_posed is False
            else ("maximum", "Use `AutoLinearSolver` instead.")
        )
        raise ValueError(
            "`Composed` cannot split this operator. It must be a composition with an "
            f"inner dimension of size {rank}, its {kind} rank based on its tags and "
            f"structure, or start or end with a (co)isometry. It must not convert "
            f"between real and complex. {hint}"
        )
    pieces = [_peel(piece) for piece in _cut(chain, rank)]

    if scaled:
        # Give the scalars to a single core, whose solver then handles one that is zero.
        # If there are none, then use the identity: between the isometries and the
        # coisometries, the size is the rank.
        index = next((i for i, (_, core, _) in enumerate(pieces) if core), 0)
        left, core, right = pieces[index]
        if core:
            x = _compose(core)
        else:
            x = IdentityLinearOperator(
                left[-1].in_structure() if left else right[0].out_structure()
            )
        for y in scaled:
            x = dataclasses.replace(y, operator=x)
        pieces[index] = left, [x], right

    # Splitting loses any rank tags on the composition. Every core has the same rank as
    # the composition, so add them back: the upper bound may not follow from the core
    # itself, and with `well_posed=False` the lower bound gives a cheaper solver if it
    # is full rank, and is otherwise checked.
    rank_tag = RankRangeTag(*rank_range(operator))
    core_solver = AutoLinearSolver(solver.well_posed)
    out = []
    for left, core, right in pieces:
        out.extend((_Adjoint(), x) for x in left)
        if core:
            out.append((core_solver, TaggedLinearOperator(_compose(core), rank_tag)))
        out.extend((_Adjoint(), x) for x in right)
    return out


# `(parts, (nonsingular, sign))`. For each part, in the order that they are solved,
# `parts` has its solver and state. `nonsingular` is whether the operator is square, and
# either guaranteed or assumed to be nonsingular. `sign` is that of its
# (pseudo)determinant, if known statically.
_ComposedState: TypeAlias = tuple[
    tuple[tuple[AbstractDirectLinearSolver, Any], ...], eqxi.Static
]


def _combine_slogdets(
    slogdets: list[tuple[Array, Array]], static: eqxi.Static
) -> tuple[Array, Array]:
    # The absolute (pseudo)determinant is the product of the nonzero singular values,
    # which is multiplicative over every split that we make. The sign is only
    # multiplicative if the parts are all square and nonsingular.
    nonsingular, static_sign = static.value
    signs, logabsdets = zip(*slogdets)
    with jax.numpy_dtype_promotion("standard"):  # Factors of different precisions.
        sign = ft.reduce(op.mul, signs)
        logabsdet = ft.reduce(op.add, logabsdets)
    if static_sign is not None:
        sign = jnp.array(static_sign, sign.dtype)
    elif not nonsingular:
        sign = jnp.array(jnp.nan, sign.dtype)
    return sign, logabsdet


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
        return parts, eqxi.Static((nonsingular, _static_sign(operator, rank)))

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
        parts, static = state
        return _combine_slogdets([s.slogdet(x, {}) for s, x in parts], static)

    def slogdet_jvp(self, operator, t_operator, state, options):
        # Differentiate the determinant of each part, using the rule of its solver. The
        # default rule would instead solve with every part, for each column.
        from .._determinant import slogdet  # Avoid a circular import.

        del options
        states, static = state

        def fn(operator):
            parts = _split(self, operator)
            slogdets = [
                slogdet(x, solver, state=solver_state)
                for (solver, x), (_, solver_state) in zip(parts, states, strict=True)
            ]
            return _combine_slogdets(slogdets, static)

        return eqx.filter_jvp(fn, (operator,), (t_operator,))

    def assume_full_rank(self):
        return self.well_posed is not False


Composed.__init__.__doc__ = """**Arguments:**

- `well_posed`: what to assume about the rank of the operator, as discussed above.
"""
