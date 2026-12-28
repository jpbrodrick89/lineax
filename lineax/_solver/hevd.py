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

import abc
from typing import Any, Literal, TypeAlias

import equinox as eqx
import equinox.internal as eqxi
import jax.lax as lax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, PRNGKeyArray, PyTree, Real

from .._misc import resolve_rcond
from .._norm import quad_form
from .._operator import (
    AbstractLinearOperator,
    is_hermitian,
    is_negative_semidefinite,
    is_positive_semidefinite,
    is_semidefinite,
    linearise,
    matmat,
    max_rank,
    min_rank,
)
from .._solution import RESULTS
from .base import AbstractDirectLinearSolver
from .misc import (
    above_cutoff,
    check_rank_range,
    pack_structures,
    PackedStructures,
    ravel_columns,
    ravel_vector,
    spectral_basis,
    unravel_solution,
)
from .randomised import AbstractSketchingSolver, orth, randomised_init_doc


# The static pair is the operator's rank range `(lo, hi)`, as certified in `init`.
# With a smaller `target_rank`, `hi` is that instead, and `lo` is 0 if it was larger.
# `compute` uses only the leading `hi` eigenpairs (when `hi` is less than the number of
# eigenpairs, `init` orders them by descending magnitude so that these are a leading
# slice), and when `lo == hi` every one of those is known to lie above the rcond cutoff,
# so it skips masking. The trailing eigenpairs are kept, for the null space.
_HEVDState: TypeAlias = tuple[
    tuple[Array, Array], eqxi.Static[tuple[int, int]], PackedStructures
]


def _retained(state: _HEVDState) -> tuple[Array, Array]:
    (w, v), ranks, _ = state
    _, hi = ranks.value
    return w[:hi], v[:, :hi]


def _check_semidefinite(
    solver: "AbstractHEVD", operator: AbstractLinearOperator, w: Array, num_used: int
) -> Array:
    """Returns the eigenvalues `w`, but raises if `operator` is declared to be
    semidefinite and they are inconsistent with that. `w` should be ordered by magnitude
    on the assumption that it is, and `compute` uses only the first `num_used`.
    """
    if not is_semidefinite(operator) or w.size == 0:
        return w
    name = type(solver).__name__
    m = operator.in_size()
    rcond = resolve_rcond(solver.rcond, m, m, w.dtype)
    cutoff = rcond * jnp.max(jnp.abs(w))
    used, unused = w[:num_used], w[num_used:]
    # As for the rank (see `check_rank_range`), those left out must be negligible,
    # except with a smaller `target_rank` or `rcond=0`.
    check_unused = (num_used == max_rank(operator)) & (rcond > 0)
    any_negative = jnp.any(used < -cutoff) | (check_unused & jnp.any(unused < -cutoff))
    any_positive = jnp.any(used > cutoff) | (check_unused & jnp.any(unused > cutoff))
    if is_positive_semidefinite(operator):
        wrong, tag, found = any_negative, "positive semidefinite", "negative ones"
    elif is_negative_semidefinite(operator):
        wrong, tag, found = any_positive, "negative semidefinite", "positive ones"
    else:
        wrong, tag, found = any_negative & any_positive, "semidefinite", "both signs"
    w = eqx.error_if(
        w,
        wrong,
        f"lineax.{name}: the operator was declared (by its tags, or by composition "
        f"rules) to be {tag}, but its eigenvalues above the rcond threshold in "
        f"magnitude include {found}. Either the tag is incorrect, or these are due to "
        "roundoff error and should be treated as zero. Remove the tag, increase "
        "`rcond`, or set `EQX_ON_ERROR=off` to skip this check.",
    )
    if 0 < num_used < len(w):
        # The order relied on the tag, so check that `compute` uses the largest.
        largest_unused = jnp.max(jnp.abs(unused))
        smallest_used = jnp.min(jnp.abs(used))
        w = eqx.error_if(
            w,
            (largest_unused > smallest_used) & (largest_unused > cutoff),
            f"lineax.{name}: the operator was declared (by its tags, or by composition "
            f"rules) to be {tag}, but one of the eigenvalues beyond the first "
            f"{num_used} (its declared rank, or `target_rank`) is larger in magnitude "
            "than one of those. Either a tag is incorrect, or its smallest eigenvalues "
            "can't be distinguished from roundoff error. In that case use a higher "
            "precision, or increase `rcond` to treat them as zero (which needs a tag "
            "that allows a lower rank, such as `lineax.MaxRankTag`, rather than "
            "`lineax.RankTag`). Set `EQX_ON_ERROR=off` to skip this check.",
        )
    return w


class AbstractHEVD(AbstractDirectLinearSolver[_HEVDState]):
    """Abstract base class for solvers that use the eigenvalue decomposition of a
    Hermitian operator. These differ only in how they compute it.
    """

    rcond: Real[ArrayLike, ""] | None = None

    @abc.abstractmethod
    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        """Returns eigenvalues `w`, in ascending (signed) order, and eigenvectors `v`,
        such that `operator` is (approximately) `v @ diag(w) @ v^H`. There may be fewer
        of them than the size of the operator.
        """

    @abc.abstractmethod
    def _kept_rank(self, operator: AbstractLinearOperator) -> int:
        """Returns how many eigenpairs `compute` uses: at most the declared upper bound
        on the rank of `operator`.
        """

    def init(self, operator: AbstractLinearOperator, options: dict[str, Any]):
        del options
        if not is_hermitian(operator):
            raise ValueError(
                f"`{type(self).__name__}` may only be used for linear solves with "
                "Hermitian matrices."
            )
        # Ascending (signed) order. A sketch may hold fewer than `m` eigenpairs.
        w, v = self._eigh(operator)
        r = self._kept_rank(operator)
        w = check_rank_range(self, operator, w, r)
        if r < len(w):
            # `compute` uses only the first `r`, so put the largest first, as cheaply as
            # the tags (checked below) allow.
            if is_positive_semidefinite(operator):
                w, v = w[::-1], v[:, ::-1]
            elif is_negative_semidefinite(operator):
                pass  # Already descending in magnitude.
            elif is_semidefinite(operator):
                # The largest magnitudes are at one end or the other.
                is_nsd = jnp.abs(w[0]) > jnp.abs(w[-1])
                w = jnp.where(is_nsd, w, w[::-1])
                v = jnp.where(is_nsd, v, v[:, ::-1])
            else:
                order = jnp.argsort(jnp.abs(w))[::-1]
                w, v = w[order], v[:, order]
        w = _check_semidefinite(self, operator, w, r)
        ranks = min(min_rank(operator), r), r
        packed_structures = pack_structures(operator)
        return (w, v), eqxi.Static(ranks), packed_structures

    def compute(
        self,
        state: _HEVDState,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        del options
        _, ranks, packed_structures = state
        w, v = _retained(state)
        vector = ravel_vector(vector, packed_structures)
        lo, hi = ranks.value
        if lo == hi:
            # Every retained eigenvalue was certified above the cutoff in `init`.
            rank = jnp.array(hi, dtype=int)
            w_inv = (jnp.array(1.0) / w).astype(v.dtype)
        else:
            m = v.shape[0]
            rcond = resolve_rcond(self.rcond, m, m, w.dtype)
            rcond = jnp.array(rcond, dtype=w.dtype)
            abs_w = jnp.abs(w)
            if w.size > 0:
                # Eigenvalues are signed and not magnitude-sorted; scale by max |w|.
                rcond = rcond * jnp.max(abs_w)
            mask = above_cutoff(abs_w, rcond)
            rank = mask.sum()
            safe_w = jnp.where(mask, w, 1)
            w_inv = jnp.where(mask, jnp.array(1.0) / safe_w, 0).astype(v.dtype)
        vHb = jnp.matmul(v.conj().T, vector, precision=lax.Precision.HIGHEST)
        solution = jnp.matmul(v, w_inv * vHb, precision=lax.Precision.HIGHEST)
        solution = unravel_solution(solution, packed_structures)
        return solution, RESULTS.successful, {"rank": rank}

    def transpose(self, state: _HEVDState, options: dict[str, Any]):
        del options
        (w, v), ranks, packed_structures = state
        # `A` is Hermitian, so `A^T = conj(A)` (with `w` real). The structure is
        # square symmetric, so the packed structures are unchanged.
        transpose_state = (w, v.conj()), ranks, packed_structures
        transpose_options = {}
        return transpose_state, transpose_options

    def conj(self, state: _HEVDState, options: dict[str, Any]):
        del options
        (w, v), ranks, packed_structures = state
        # `A` is Hermitian, so `conj(A) = conj(V) diag(w) conj(V)^H` (with `w` real).
        conj_state = (w, v.conj()), ranks, packed_structures
        conj_options = {}
        return conj_state, conj_options

    def slogdet(
        self, state: _HEVDState, options: dict[str, Any]
    ) -> tuple[Array, Array]:
        del options
        w, v = _retained(state)
        m = v.shape[0]
        rcond = resolve_rcond(self.rcond, m, m, w.dtype)
        abs_w = jnp.abs(w)
        if w.size > 0:
            threshold = jnp.array(rcond, dtype=w.dtype) * jnp.max(abs_w)
        else:
            threshold = jnp.array(rcond, dtype=w.dtype)
        mask = above_cutoff(abs_w, threshold)
        safe_w = jnp.where(mask, w, 1.0)
        # Eigenvalues are real, so `sign` is +/-1; take the eigenvectors' dtype so a
        # complex (Hermitian) operator yields a complex `sign`, matching
        # `numpy.linalg.slogdet` (and the complex `sign` returned by the other solvers).
        sign = jnp.prod(jnp.sign(safe_w)).astype(v.dtype)
        lad = jnp.sum(jnp.where(mask, jnp.log(abs_w), 0.0))
        return sign, lad

    def slogdet_jvp(self, operator, t_operator, state, options):
        del operator, t_operator, state, options
        return None

    def basis(
        self,
        state: _HEVDState,
        options: dict[str, Any],
        space: Literal["row", "null"],
    ) -> AbstractLinearOperator | None:
        del options
        (w, v), ranks, packed_structures = state
        n, k = v.shape
        lo, hi = ranks.value
        # The same cutoff as `compute`. (There may be no eigenvalues.)
        abs_w = jnp.abs(w)
        rcond = resolve_rcond(self.rcond, n, n, w.dtype)
        kept = abs_w > rcond * jnp.max(abs_w, initial=0)
        if space == "null" and hi == k and 0 < lo < k:
            # `init` has not ordered the eigenpairs. Put the largest first, as at least
            # `lo` of them are not in the null space.
            order = jnp.argsort(abs_w)[::-1]
            v, kept = v[:, order], kept[order]
        return spectral_basis(
            v,
            kept,
            ranks.value,
            space=space,
            packed_structures=packed_structures,
        )

    def assume_full_rank(self):
        return False


class HEVD(AbstractHEVD):
    """Eigenvalue decomposition solver for Hermitian linear systems.

    The operator must be square and Hermitian (self-adjoint), but need not be
    definite or even nonsingular: in the singular case this solver returns
    the pseudoinverse solution. This is the optimised Hermitian analogue of
    [`lineax.SVD`][].

    If the operator is tagged as positive/negative semidefinite, then an error is raised
    if any eigenvalue of the wrong sign is above the `rcond` threshold in magnitude.

    If the operator is large and known to be low-rank then [`lineax.RandomisedHEVD`][]
    is usually faster, and uses only matrix-vector products.
    """

    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        w, v = jnp.linalg.eigh(operator.as_matrix())
        return w, v

    def _kept_rank(self, operator: AbstractLinearOperator) -> int:
        return max_rank(operator)


HEVD.__init__.__doc__ = """**Arguments**:

- `rcond`: the relative cutoff for the pseudoinverse: eigenvalues whose magnitude is at
    most `rcond` times the largest are treated as zero. Defaults to a small multiple
    (currently 2) of `eps * N`, where `eps` is machine epsilon and `(N, N)` is the shape
    of the operator. This is not small for large operators in single precision (about
    0.02 for `N = 100000`), so consider passing a smaller value for those. A negative
    value is replaced with machine epsilon. If the
    exact rank `r` of the operator is declared (with [`lineax.RankTag`][]), then pass
    `0` to always use the `r` largest, however small. The others are then assumed to be
    roundoff error, and are not checked. Don't do this with only an upper bound on the
    rank, as any roundoff error within it is then used.
"""


class RandomisedHEVD(AbstractSketchingSolver[_HEVDState], AbstractHEVD):
    """Randomised eigendecomposition solver for low-rank Hermitian linear systems.

    This sketches the operator (see [`lineax.AbstractSketchingSolver`][]), and computes
    the eigendecomposition of its projection. For each random vector, this takes two
    matrix-vector products with the operator, and two more per power iteration.

    The operator must be square and Hermitian (self-adjoint), but need not be definite.
    For any other low-rank operator, use [`lineax.RandomisedSVD`][].

    As a rule of thumb, this is faster than [`lineax.HEVD`][] if the declared rank (or a
    smaller `target_rank`) plus `oversample` is less than about half of `N`, where
    `(N, N)` is the shape of the operator. For a large operator whose matrix-vector
    products are cheap, or a large [`lineax.MatrixLinearOperator`][], it can be faster
    up to about three quarters of `N`. If the operator is not declared to be low-rank,
    and there is no smaller `target_rank`, then this covers the whole operator, and
    [`lineax.HEVD`][] is usually faster.

    This uses Algorithm 5.3 of
    [Halko, Martinsson and Tropp (2011)](https://arxiv.org/abs/0909.4061).
    """

    target_rank: int | None = None
    oversample: int | None = None
    power_iterations: int = 0
    key: PRNGKeyArray | None = None
    probes: PyTree[Array] | None = None

    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        operator = linearise(operator)
        q = orth(matmat(operator, self._test_matrix(operator)))
        w, v = jnp.linalg.eigh(quad_form(operator, q))
        return w, jnp.matmul(ravel_columns(q), v, precision=lax.Precision.HIGHEST)


RandomisedHEVD.__init__.__doc__ = randomised_init_doc.format(
    values="eigenvalues whose magnitude is",
    size="N",
    shape="(N, N)",
    power_cost="two more matrix-vector products with the operator",
    min_size="`N`",
)
