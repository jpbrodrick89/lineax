# Copyright 2026 Google LLC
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

import abc
import math
from typing import Any, Literal, TypeAlias

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, Bool, PyTree, Real, Shaped

from .._misc import resolve_rcond, unit_phase
from .._operator import AbstractLinearOperator, rank_range
from .._solution import RESULTS
from .base import AbstractDirectLinearSolver
from .misc import (
    above_cutoff,
    check_rank_compat,
    check_rank_range,
    pack_structures,
    PackedStructures,
    ravel_vector,
    transpose_packed_structures,
    unravel_solution,
)


# `(eigenvalues, modes), (lo, used), packed_structures`. `compute` uses the first `used`
# eigenvalues, of which at least `lo` are known to lie above the rcond cutoff: certified
# in `init`, or assumed if the solver is `well_posed`. So if `lo == used` then it skips
# masking. The others are kept for the null space. What `modes` holds is up to the
# solver.
EigenbasisState: TypeAlias = tuple[
    tuple[Array, PyTree[Any]], eqxi.Static[tuple[int, int]], PackedStructures
]


class AbstractEigenbasisLinearSolver(AbstractDirectLinearSolver[EigenbasisState]):
    """Abstract base class for solvers that diagonalise the operator with a unitary
    change of basis: `A = Q Λ Q^H`. The columns of `Q` are the "modes". There may be
    fewer of them than the size of the operator, if this is only an approximation.
    """

    rcond: eqx.AbstractVar[Real[ArrayLike, ""] | None]

    @abc.abstractmethod
    def _check_operator(self, operator: AbstractLinearOperator) -> None:
        """Raises if this solver does not support `operator`, based on its tags and
        structure.
        """

    @abc.abstractmethod
    def _kept_rank(self, operator: AbstractLinearOperator) -> int | None:
        """Returns how many eigenvalues `compute` uses, or `None` for all of them."""

    @abc.abstractmethod
    def _decompose(
        self, operator: AbstractLinearOperator
    ) -> tuple[Shaped[Array, " k"], PyTree[Any]]:
        """Returns every eigenvalue, and whatever describes the modes. If `compute` does
        not use them all, then those with the largest magnitudes should be first.
        """

    @abc.abstractmethod
    def _conj_modes(self, modes: PyTree[Any]) -> PyTree[Any]:
        """Returns the complex conjugate of the modes."""

    @abc.abstractmethod
    def _divide(
        self,
        modes: PyTree[Any],
        divisor: Shaped[Array, " used"],
        vector: Shaped[Array, " n"],
    ) -> Shaped[Array, " n"]:
        """Returns `Q ((Q^H vector) / divisor)`, using only as many modes as there are
        elements of `divisor`.
        """

    @abc.abstractmethod
    def _span(
        self,
        modes: PyTree[Any],
        magnitudes: Shaped[Array, " k"],
        nonzero: Bool[Array, " k"],
        ranks: tuple[int, int],
        space: Literal["row", "null"],
        packed_structures: PackedStructures,
    ) -> AbstractLinearOperator:
        """Returns the basis for `basis`. The row space is spanned by the modes that are
        `nonzero`, of which there are between `ranks[0]` and `ranks[1]`. `magnitudes`
        are those of the eigenvalues.
        """

    def init(
        self, operator: AbstractLinearOperator, options: dict[str, Any]
    ) -> EigenbasisState:
        del options
        check_rank_compat(self, operator)
        self._check_operator(operator)
        w, modes = self._decompose(operator)
        kept_rank = self._kept_rank(operator)
        w = check_rank_range(self, operator, w, kept_rank)
        used = len(w) if kept_rank is None else kept_rank
        lo, _ = rank_range(operator)
        lo = used if self.assume_full_rank() else min(lo, used)
        return (w, modes), eqxi.Static((lo, used)), pack_structures(operator)

    def _nonzero(self, state: EigenbasisState) -> Bool[Array, " used"]:
        (w, modes), ranks, packed_structures = state
        del modes
        lo, used = ranks.value
        if lo == used:
            return jnp.ones(used, dtype=bool)
        n, _ = size_and_dtype(packed_structures)
        magnitudes = jnp.abs(w)
        rcond = resolve_rcond(self.rcond, n, n, magnitudes.dtype)
        cutoff = rcond * jnp.max(magnitudes, initial=0)
        return above_cutoff(magnitudes[:used], cutoff)

    def compute(
        self,
        state: EigenbasisState,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        del options
        (w, modes), ranks, packed_structures = state
        lo, used = ranks.value
        vector = ravel_vector(vector, packed_structures)
        divisor = w[:used]
        nonzero = self._nonzero(state)
        if lo != used:
            divisor = jnp.where(nonzero, divisor, jnp.inf)
        solution = self._divide(modes, divisor, vector)
        solution = unravel_solution(solution, packed_structures)
        return solution, RESULTS.successful, {"rank": jnp.sum(nonzero)}

    def transpose(self, state: EigenbasisState, options: dict[str, Any]):
        del options
        (w, modes), ranks, packed_structures = state
        # `A^T = conj(Q) Λ conj(Q)^H`
        packed_structures = transpose_packed_structures(packed_structures)
        return ((w, self._conj_modes(modes)), ranks, packed_structures), {}

    def conj(self, state: EigenbasisState, options: dict[str, Any]):
        del options
        (w, modes), ranks, packed_structures = state
        # `conj(A) = conj(Q) conj(Λ) conj(Q)^H`
        return ((w.conj(), self._conj_modes(modes)), ranks, packed_structures), {}

    def slogdet(
        self, state: EigenbasisState, options: dict[str, Any]
    ) -> tuple[Array, Array]:
        del options
        (w, _), ranks, packed_structures = state
        _, used = ranks.value
        # Match `compute`: leave out (near-)zero eigenvalues, to return the
        # pseudodeterminant.
        nonzero = self._nonzero(state)
        w = jnp.where(nonzero, w[:used], 1)
        lad = jnp.sum(jnp.log(jnp.abs(w)))
        sign = jnp.prod(unit_phase(w))
        _, dtype = size_and_dtype(packed_structures)
        if jnp.iscomplexobj(w) and not jnp.issubdtype(dtype, jnp.complexfloating):
            # The complex eigenvalues of a real operator come in conjugate pairs.
            sign = jnp.sign(sign.real)
        return sign.astype(dtype), lad

    def basis(
        self,
        state: EigenbasisState,
        options: dict[str, Any],
        space: Literal["row", "null"],
    ) -> AbstractLinearOperator | None:
        del options
        (w, modes), ranks, packed_structures = state
        lo, used = ranks.value
        n, _ = size_and_dtype(packed_structures)
        if lo == n:
            return None  # Never needed: the columns are independent.
        nonzero = self._nonzero(state)
        nonzero = jnp.concatenate([nonzero, jnp.zeros(len(w) - used, dtype=bool)])
        return self._span(
            modes, jnp.abs(w), nonzero, ranks.value, space, packed_structures
        )


def size_and_dtype(packed_structures: PackedStructures) -> tuple[int, Any]:
    leaves, treedef = packed_structures.value
    _, in_structure = jtu.tree_unflatten(treedef, leaves)
    leaves = jtu.tree_leaves(in_structure)
    with jax.numpy_dtype_promotion("standard"):
        dtype = jnp.result_type(*leaves)
    return sum(math.prod(x.shape) for x in leaves), dtype
