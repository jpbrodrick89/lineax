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
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, Bool, PyTree, Real, Shaped

from .._misc import filter_stop_gradient, resolve_rcond, unit_phase
from .._operator import (
    AbstractLinearOperator,
    conj,
    FunctionLinearOperator,
    is_diagonal,
    MatrixLinearOperator,
    min_rank,
    TaggedLinearOperator,
)
from .._solution import RESULTS
from .._tags import diagonal_tag
from .base import AbstractDirectLinearSolver
from .misc import (
    above_cutoff,
    check_rank_compat,
    check_rank_range,
    flat_basis,
    pack_structures,
    PackedStructures,
    ravel_vector,
    spectral_basis,
    transpose_packed_structures,
    unravel_solution,
)


class EigenbasisState(eqx.Module):
    """The factorisation `A = Q Λ Q^H`.

    `compute` uses the first `used` eigenvalues, of which at least `lo` are known to lie
    above the rcond cutoff: certified in `init`, or assumed if the solver is
    `well_posed`. So if `lo == used` then it skips masking. The others are kept for the
    null space. What `factors` holds is up to the solver.
    """

    eigenvalues: Array
    factors: PyTree[Any]
    lo: int = eqx.field(static=True)
    used: int = eqx.field(static=True)
    # Whether `factors` describe the complex conjugate of `Q`.
    conjugated: bool = eqx.field(static=True)
    packed_structures: PackedStructures


class AbstractEigenbasisLinearSolver(AbstractDirectLinearSolver[EigenbasisState]):
    """Abstract base class for solvers that diagonalise the operator with a unitary
    change of basis: `A = Q Λ Q^H`. The columns of `Q` are the "modes". There may be
    fewer of them than the size of the operator, if this is only an approximation.
    """

    rcond: eqx.AbstractVar[Real[ArrayLike, ""] | None]

    @abc.abstractmethod
    def _decompose(
        self, operator: AbstractLinearOperator
    ) -> tuple[Shaped[Array, " k"], PyTree[Any], int]:
        """Returns every eigenvalue, whatever describes the modes, and how many of the
        eigenvalues `compute` uses. If that is not all of them, then those with the
        largest magnitudes should be first. Raises if this solver does not support
        `operator`, based on its tags and structure.
        """

    @abc.abstractmethod
    def _divide(
        self,
        factors: PyTree[Any],
        divisor: Shaped[Array, " used"],
        vector: Shaped[Array, " n"],
    ) -> Shaped[Array, " n"]:
        """Returns `Q ((Q^H vector) / divisor)`, using only as many modes as there are
        elements of `divisor`.
        """

    @abc.abstractmethod
    def _modes(
        self, eigenvalues: Shaped[Array, " k"], factors: PyTree[Any]
    ) -> AbstractLinearOperator:
        """Returns the modes as a linear operator between flat arrays, with orthonormal
        columns, one for each eigenvalue.

        They may be complex even if the operator is real, but then the exact complex
        conjugate of every mode must also be a mode.
        """

    def init(
        self, operator: AbstractLinearOperator, options: dict[str, Any]
    ) -> EigenbasisState:
        del options
        check_rank_compat(self, operator)
        w, factors, used = self._decompose(operator)
        w = check_rank_range(self, operator, w, used)
        lo = used if self.assume_full_rank() else min(min_rank(operator), used)
        return EigenbasisState(w, factors, lo, used, False, pack_structures(operator))

    def _nonzero(self, state: EigenbasisState) -> Bool[Array, " used"]:
        if state.lo == state.used:
            return jnp.ones(state.used, dtype=bool)
        n, _ = size_and_dtype(state.packed_structures)
        magnitudes = jnp.abs(state.eigenvalues)
        rcond = resolve_rcond(self.rcond, n, n, magnitudes.dtype)
        cutoff = rcond * jnp.max(magnitudes, initial=0)
        return above_cutoff(magnitudes[: state.used], cutoff)

    def compute(
        self,
        state: EigenbasisState,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        del options
        vector = ravel_vector(vector, state.packed_structures)
        divisor = state.eigenvalues[: state.used]
        nonzero = self._nonzero(state)
        if state.lo != state.used:
            divisor = jnp.where(nonzero, divisor, jnp.inf)
        if state.conjugated:
            # `conj(Q) D conj(Q)^H b = conj(Q conj(D) Q^H conj(b))`
            solution = self._divide(state.factors, divisor.conj(), vector.conj()).conj()
        else:
            solution = self._divide(state.factors, divisor, vector)
        solution = unravel_solution(solution, state.packed_structures)
        return solution, RESULTS.successful, {"rank": jnp.sum(nonzero)}

    def transpose(self, state: EigenbasisState, options: dict[str, Any]):
        del options
        # `A^T = conj(Q) Λ conj(Q)^H`
        transpose_state = EigenbasisState(
            state.eigenvalues,
            state.factors,
            state.lo,
            state.used,
            not state.conjugated,
            transpose_packed_structures(state.packed_structures),
        )
        return transpose_state, {}

    def conj(self, state: EigenbasisState, options: dict[str, Any]):
        del options
        # `conj(A) = conj(Q) conj(Λ) conj(Q)^H`
        conj_state = EigenbasisState(
            state.eigenvalues.conj(),
            state.factors,
            state.lo,
            state.used,
            not state.conjugated,
            state.packed_structures,
        )
        return conj_state, {}

    def slogdet(
        self, state: EigenbasisState, options: dict[str, Any]
    ) -> tuple[Array, Array]:
        del options
        # Match `compute`: leave out (near-)zero eigenvalues, to return the
        # pseudodeterminant.
        nonzero = self._nonzero(state)
        w = jnp.where(nonzero, state.eigenvalues[: state.used], 1)
        lad = jnp.sum(jnp.log(jnp.abs(w)))
        sign = jnp.prod(unit_phase(w))
        _, dtype = size_and_dtype(state.packed_structures)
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
        n, dtype = size_and_dtype(state.packed_structures)
        if state.lo == n:
            return None  # Never needed: the columns are independent.
        basis = _eigenbasis(
            self._modes(state.eigenvalues, state.factors),
            jnp.abs(state.eigenvalues),
            self._nonzero(state),
            state.lo,
            space,
            state.packed_structures,
        )
        if state.conjugated and jnp.issubdtype(dtype, jnp.complexfloating):
            basis = conj(basis)
        return basis


class Eigenbasis(AbstractEigenbasisLinearSolver):
    """Solver for operators with a known orthonormal basis of eigenvectors.

    Requires that `A = Q Λ Q^H`, for the given modes `Q` and a diagonal `Λ`. This only
    needs to be told `Q`: it finds the eigenvalues with a single matrix-vector product
    with `A`. Then `Ax = b` is solved by dividing by them, in the basis of the modes.

    For example, the modes of a multi-dimensional periodic convolution are Fourier
    modes. This is also useful for several operators that share the same eigenvectors.

    This trusts that the operator does have these modes. If not, then the solution will
    silently be incorrect.

    This solver can handle singular operators (i.e. zero eigenvalues).
    """

    modes: AbstractLinearOperator
    well_posed: bool
    rcond: Real[ArrayLike, ""] | None

    def __init__(
        self,
        modes: AbstractLinearOperator,
        *,
        well_posed: bool = False,
        rcond: Real[ArrayLike, ""] | None = None,
    ):
        """**Arguments:**

        - `modes`: the linear operator `Q`, whose columns are the eigenvectors. These
            must be orthonormal. Its output should have the structure of the vector `x`,
            except that it may be complex even if that is real, as for Fourier modes. In
            that case, the exact complex conjugate of every column must also be a
            column. There may be fewer columns than the size of `x`, if the operator is
            zero on everything orthogonal to them.
        - `well_posed`: if `False`, then singular operators are accepted, and the
            pseudoinverse solution is returned. If `True` then passing a singular
            operator will cause an error to be raised instead.
        - `rcond`: the relative cutoff for the pseudoinverse: eigenvalues whose
            magnitude is at most `rcond` times the largest are treated as zero. Defaults
            to a small multiple (currently 2) of `eps * N`, where `eps` is machine
            epsilon and `N` is the size of the operator. Only used if
            `well_posed=False`.

        Derivatives are not taken through `modes`. This is still correct if they depend
        on the operator, as derivatives of the solution come from the operator itself.
        """
        self.modes = filter_stop_gradient(modes)
        self.well_posed = well_posed
        self.rcond = rcond

    def _decompose(self, operator: AbstractLinearOperator):
        n = operator.in_size()
        if n != operator.out_size():
            raise ValueError(
                "`Eigenbasis` may only be used for linear solves with square matrices"
            )
        shapes = lambda x: jtu.tree_map(lambda y: y.shape, x)
        if not (
            shapes(self.modes.out_structure())
            == shapes(operator.in_structure())
            == shapes(operator.out_structure())
        ):
            raise ValueError(
                "The output of the `modes` of `Eigenbasis` must have the same "
                "structure as the input and output of the operator, other than its "
                "dtype."
            )
        k = self.modes.in_size()
        if k > n or (k < n and self.well_posed):
            raise ValueError(
                f"`Eigenbasis` was given {k} modes, but the operator has size {n}. "
                "There may only be fewer if the operator is singular, and "
                "`well_posed=False`."
            )
        packed_structures = pack_structures(operator)
        _, dtype = size_and_dtype(packed_structures)
        modes = self._flat_modes()
        # The sum of all the modes. Multiplying it by the operator multiplies each mode
        # by its eigenvalue.
        x = _mv(modes, jnp.ones(k, dtype))
        if jnp.iscomplexobj(x) and not jnp.issubdtype(dtype, jnp.complexfloating):
            tol = math.sqrt(jnp.finfo(dtype).eps)
            x = eqx.error_if(
                x.real,
                jnp.max(jnp.abs(x.imag), initial=0)
                > tol * jnp.max(jnp.abs(x.real), initial=0),
                "lineax.Eigenbasis: the operator is real, but the conjugates of its "
                "modes are not all modes. (They may differ by a phase.)",
            )
        y = operator.mv(unravel_solution(x, packed_structures))
        y = ravel_vector(y, packed_structures)
        return _mv(conj(modes).T, y), None, k

    def _divide(self, factors, divisor, vector):
        modes = self._flat_modes()
        x = _mv(modes, _mv(conj(modes).T, vector) / divisor)
        return x if jnp.iscomplexobj(vector) else x.real

    def _modes(self, eigenvalues, factors):
        return self._flat_modes()

    def _flat_modes(self) -> AbstractLinearOperator:
        modes = self.modes
        if isinstance(modes, MatrixLinearOperator):
            return modes
        packed_structures = pack_structures(modes)
        k, dtype = size_and_dtype(packed_structures)
        structure = jax.ShapeDtypeStruct((k,), dtype)

        def fn(c):
            x = modes.mv(unravel_solution(c, packed_structures))
            return ravel_vector(x, packed_structures)

        return FunctionLinearOperator(fn, structure)

    def slogdet_jvp(self, operator, t_operator, state, options):
        del operator, t_operator, state, options
        return None

    def assume_full_rank(self):
        return self.well_posed


def _eigenbasis(
    modes: AbstractLinearOperator,
    magnitudes: Shaped[Array, " k"],
    nonzero: Bool[Array, " used"],
    lo: int,
    space: Literal["row", "null"],
    packed_structures: PackedStructures,
) -> AbstractLinearOperator:
    """The basis for the row space or null space. Uses as few of the modes as possible,
    given that at least the `lo` with the largest eigenvalues are in the row space.
    """
    (k,) = magnitudes.shape
    (used,) = nonzero.shape
    n, dtype = size_and_dtype(packed_structures)
    is_real = not jnp.issubdtype(dtype, jnp.complexfloating)
    nonzero = jnp.pad(nonzero, (0, k - used))

    if is_diagonal(modes):
        # Leaving out some of the modes would lose this structure, which is worth more.
        mask = nonzero if space == "row" else jnp.invert(nonzero)
        basis = flat_basis(lambda c: c, k, dtype, packed_structures, mask)
        return TaggedLinearOperator(basis, diagonal_tag)

    order = None
    if space == "null" and used == k and 0 < lo < k:
        # They are not known to be ordered already, so put the largest first.
        order = jnp.argsort(magnitudes)[::-1]
        nonzero = nonzero[order]

    if isinstance(modes, MatrixLinearOperator) or (space == "null" and k < n):
        # In the latter case, the null space also holds everything orthogonal to the
        # modes. Finding that takes a QR decomposition of them.
        v = modes.as_matrix()
        if is_real and jnp.iscomplexobj(v):
            v = _real_modes(v)
        v = v if order is None else v[:, order]
        return spectral_basis(v, nonzero, (lo, used), space, packed_structures)

    columns = slice(None, used) if space == "row" else slice(lo, None)
    indices = (jnp.arange(k) if order is None else order)[columns]
    if lo == used:
        mask = None  # The rank is known, and was checked in `init`.
    else:
        mask = nonzero[columns]
        mask = mask if space == "row" else jnp.invert(mask)

    def fn(c):
        if order is not None or len(indices) < k:
            c = jnp.zeros(k, c.dtype).at[indices].set(c, unique_indices=True)
        x = _mv(modes, c)
        return _real_modes(x) if is_real and jnp.iscomplexobj(x) else x

    return flat_basis(fn, len(indices), dtype, packed_structures, mask)


def _real_modes(x: Array) -> Array:
    """Given `Q c` for the complex modes `Q` of a real operator, and real coefficients
    `c`, returns `R c` for real modes `R = Re Q + Im Q`. These are also orthonormal, and
    those with nonzero eigenvalues span the same space.

    This requires that the exact complex conjugate of every mode is also a mode. Such a
    pair becomes `Re q + Im q` and `Re q - Im q`, which are orthogonal as `q` is
    orthogonal to `conj(q)`. For Fourier modes this is the Hartley transform.
    """
    return x.real + x.imag


def _mv(modes: AbstractLinearOperator, x: Array) -> Array:
    """Applies `modes` to a real or complex vector, whichever they are."""
    dtype = modes.in_structure().dtype
    if jnp.iscomplexobj(x) and not jnp.issubdtype(dtype, jnp.complexfloating):
        return modes.mv(x.real) + 1j * modes.mv(x.imag)
    return modes.mv(x.astype(dtype))


def size_and_dtype(packed_structures: PackedStructures) -> tuple[int, Any]:
    leaves, treedef = packed_structures.value
    _, in_structure = jtu.tree_unflatten(treedef, leaves)
    leaves = jtu.tree_leaves(in_structure)
    with jax.numpy_dtype_promotion("standard"):
        dtype = jnp.result_type(*leaves)
    return sum(math.prod(x.shape) for x in leaves), dtype
