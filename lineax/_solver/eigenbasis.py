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
from collections.abc import Callable
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, Bool, PyTree, Real, Shaped

from .._misc import resolve_rcond, unit_phase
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
        conjugate of every mode must also be a mode. Or they may be a half spectrum: see
        `_is_half_spectrum`. Then they correspond to the first eigenvalues only, and the
        others are the conjugates of those that stand for a pair.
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
        if isinstance(self.rcond, (int, float)) and self.rcond == 0:
            # Skip finding the largest, which is slow compared to e.g. an FFT.
            return state.eigenvalues[: state.used] != 0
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
        modes = self._modes(state.eigenvalues, state.factors)
        magnitudes = jnp.abs(state.eigenvalues)
        nonzero = self._nonzero(state)
        if _is_half_spectrum(modes):
            modes, indices = _expand_half_spectrum(modes, n)
            magnitudes, nonzero = magnitudes[indices], nonzero[indices]
        basis = _eigenbasis(
            modes,
            magnitudes,
            nonzero,
            state.lo,
            space,
            state.packed_structures,
        )
        if state.conjugated and jnp.issubdtype(dtype, jnp.complexfloating):
            basis = conj(basis)
        return basis


class Eigenbasis(AbstractEigenbasisLinearSolver):
    """Solver for operators with a known orthogonal basis of eigenvectors.

    Requires that `A = Q Λ Q^-1`, for the given orthogonal modes `Q` and a diagonal `Λ`.
    Then `Ax = b` is solved by dividing by the eigenvalues `Λ`, in the basis of the
    modes. For example, the modes of a multi-dimensional periodic convolution are
    Fourier modes. This is also useful for several operators that share the same
    eigenvectors.

    This trusts that the operator does have these modes. If not, then the solution will
    silently be incorrect.

    The derivatives of [`lineax.slogdet`][], [`lineax.null_space`][] and
    [`lineax.row_space`][] also trust that it has the same modes whatever the values of
    the inputs being differentiated, as for e.g. Fourier modes. This is not true of
    modes computed from the operator, such as with `jax.numpy.linalg.eigh`: then these
    raise an error if the modes have a derivative. (Do not avoid this by computing them
    elsewhere or using `jax.lax.stop_gradient`, or the derivative will silently be
    incorrect.) The derivatives of [`lineax.linear_solve`][] are correct either way.

    This solver can handle singular operators (i.e. zero eigenvalues).

    !!! tip

        Creating this solver applies the modes, to find their norm. So create it once
        and reuse it, rather than creating it inside a loop.
    """

    modes: AbstractLinearOperator
    eigenvalues: Callable[[AbstractLinearOperator], PyTree[Array]] | None
    well_posed: bool
    rcond: Real[ArrayLike, ""] | None
    # `Q^H`. This is built only once as e.g. that of `jax.scipy.fft.idct` has constants
    # that are expensive to compute, and would otherwise be recomputed for every solve.
    _adjoint: AbstractLinearOperator
    # `Q 1`. Multiplying this by an operator with these modes multiplies each by its
    # eigenvalue.
    _sum: Array
    _sum_is_real: Bool[Array, ""]
    # The square of the norm of every mode.
    _square_norm: Real[Array, ""]
    # Only for a half spectrum: how many modes each coefficient stands for, and the
    # indices of those that stand for two.
    _multiplicity: Array | None
    _pairs: Array | None

    def __init__(
        self,
        modes: AbstractLinearOperator,
        *,
        eigenvalues: Callable[[AbstractLinearOperator], PyTree[Array]] | None = None,
        well_posed: bool = False,
        rcond: Real[ArrayLike, ""] | None = None,
    ):
        """**Arguments:**

        - `modes`: the linear operator `Q`, whose columns are the eigenvectors. These
            must be orthogonal to within roundoff error, and all have the same norm.
            Its output should have the structure of the vector `x`, except that it may
            be complex even if that is real, as for Fourier modes. In that case, the
            exact complex conjugate of every column must also be a column. There may be
            fewer columns than the size of `x`, if the operator is zero on everything
            orthogonal to them. For Fourier modes and a real operator, this may also be
            the inverse of a real FFT, such as `jax.numpy.fft.irfft`, which is up to
            twice as fast.
        - `eigenvalues`: a function that takes the operator and returns its eigenvalues,
            with the structure of the input of `modes`. By default, these are found with
            one matrix-vector product with the operator, and one with the adjoint of the
            modes. So pass this if there is a faster way, or if they are known exactly.
            E.g. for a circulant operator and `jax.numpy.fft.irfft`, this could be
            `lambda operator: jnp.fft.rfft(lineax.first_column(operator))`.
        - `well_posed`: if `False`, then singular operators are accepted, and the
            pseudoinverse solution is returned. If `True` then passing a singular
            operator will cause an error to be raised instead.
        - `rcond`: the relative cutoff for the pseudoinverse: eigenvalues whose
            magnitude is at most `rcond` times the largest are treated as zero. Defaults
            to a small multiple (currently 2) of `eps * N`, where `eps` is machine
            epsilon and `N` is the size of the operator. This is not small for large
            operators in single precision (about 0.02 for `N = 100000`), so consider
            passing a smaller value for those. If `eigenvalues` returns exact zeros,
            then this may be `0`. Only used if `well_posed=False`.

        [`lineax.slogdet`][] differentiates through `eigenvalues`, so this must get
        anything that is being differentiated from the operator that it is passed:
        anything else is treated as a constant. (Or raises an error, if that has a
        derivative.) The derivatives of [`lineax.linear_solve`][] do not use this.
        """
        self.modes = modes
        self.eigenvalues = eigenvalues
        self.well_posed = well_posed
        self.rcond = rcond

        flat_modes = self._flat_modes()
        n, k = flat_modes.out_size(), flat_modes.in_size()
        is_half_spectrum = _is_half_spectrum(flat_modes)
        if is_half_spectrum and not (k <= n <= 2 * k):
            raise ValueError(
                "`Eigenbasis` was given modes with a complex input and a real output, "
                "but they are not a half spectrum of modes, such as "
                f"`jax.numpy.fft.irfft`: the output has size {n} and the input {k}."
            )
        x = _mv(flat_modes, jnp.ones(k, flat_modes.in_structure().dtype))
        self._adjoint = conj(flat_modes).T
        square_norms = _mv(self._adjoint, x).real
        # Twice as large for a coefficient that stands for a conjugate pair of modes.
        square_norm = jnp.sum(square_norms) / max(n if is_half_spectrum else k, 1)
        relative = square_norms / square_norm
        tol = math.sqrt(jnp.finfo(relative.dtype).eps)
        multiplicity = jnp.round(relative)
        max_multiplicity = 2 if is_half_spectrum else 1
        square_norm = eqx.error_if(
            square_norm,
            jnp.any(jnp.abs(relative - multiplicity) > tol)
            | jnp.any((multiplicity < 1) | (multiplicity > max_multiplicity)),
            "lineax.Eigenbasis: the modes must be orthogonal, and have the same norm.",
        )
        self._sum = x
        self._sum_is_real = jnp.max(jnp.abs(x.imag), initial=0) <= tol * jnp.max(
            jnp.abs(x.real), initial=0
        )
        self._square_norm = square_norm
        if is_half_spectrum:
            # There are `n - k` pairs, unless the above raises an error.
            self._multiplicity = multiplicity
            (self._pairs,) = jnp.nonzero(multiplicity == 2, size=n - k, fill_value=0)
        else:
            self._multiplicity = self._pairs = None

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
        packed_structures = pack_structures(operator)
        _, dtype = size_and_dtype(packed_structures)
        is_complex = jnp.issubdtype(dtype, jnp.complexfloating)
        modes = self._flat_modes()
        k = modes.in_size()
        is_half_spectrum = _is_half_spectrum(modes)
        if is_half_spectrum:
            if is_complex:
                raise ValueError(
                    "`Eigenbasis` was given modes with a complex input and a real "
                    "output, such as those of `jax.numpy.fft.irfft`. These may only be "
                    "used for a real operator."
                )
        elif k > n or (k < n and self.well_posed):
            raise ValueError(
                f"`Eigenbasis` was given {k} modes, but the operator has size {n}. "
                "There may only be fewer if the operator is singular, and "
                "`well_posed=False`."
            )
        if self.eigenvalues is None:
            w = self._eigenvalues_from_product(operator)
        else:
            w = self._eigenvalues_from_function(operator)
        if not is_complex and not is_half_spectrum:
            w = eqx.error_if(
                w,
                jnp.invert(self._sum_is_real),
                "lineax.Eigenbasis: the operator is real, but the conjugates of its "
                "modes are not all modes. (They may differ by a phase.)",
            )
        return self._expand_eigenvalues(w), None, n if is_half_spectrum else k

    def _eigenvalues_from_product(
        self, operator: AbstractLinearOperator, conjugated: bool = False
    ) -> Array:
        """The eigenvalues of `operator`, if it has these modes (or their conjugates).
        One for each coefficient. This is linear in `operator`.
        """
        packed_structures = pack_structures(operator)
        _, dtype = size_and_dtype(packed_structures)
        x = self._sum
        if jnp.issubdtype(dtype, jnp.complexfloating):
            x = x.astype(jnp.result_type(x.dtype, dtype))
        else:
            x = x.real
        y = operator.mv(
            unravel_solution(x.conj() if conjugated else x, packed_structures)
        )
        y = ravel_vector(y, packed_structures)
        w = _mv(self._adjoint, y.conj() if conjugated else y)
        w = w / self._square_norms(y.real.dtype)
        return w.conj() if conjugated else w

    def _eigenvalues_from_function(self, operator: AbstractLinearOperator) -> Array:
        """As `_eigenvalues_from_product`, but using `self.eigenvalues`."""
        assert self.eigenvalues is not None
        _, dtype = size_and_dtype(pack_structures(operator))
        w = self.eigenvalues(operator)
        shapes = lambda x: jtu.tree_map(lambda y: jnp.shape(y), x)
        if shapes(w) != shapes(self.modes.in_structure()):
            raise ValueError(
                "The function passed as the `eigenvalues` of `Eigenbasis` must return "
                "the same structure as the input of its `modes`."
            )
        real_dtype = jnp.finfo(dtype).dtype
        with jax.numpy_dtype_promotion("standard"):
            complex_dtype = jnp.result_type(real_dtype, jnp.complex64)
        w = [jnp.asarray(x).reshape(-1) for x in jtu.tree_leaves(w)]
        any_complex = any(jnp.iscomplexobj(x) for x in w)
        w = [x.astype(complex_dtype if any_complex else real_dtype) for x in w]
        return jnp.concatenate(w)

    def hoist_closure(
        self, operator: AbstractLinearOperator, state: EigenbasisState
    ) -> "Eigenbasis":
        """Makes any arrays that `self.eigenvalues` closes over part of this PyTree, so
        that it can be called when differentiating. Then it is an error to differentiate
        with respect to them, as for any other part of a solver.
        """
        if self.eigenvalues is None:
            return self
        return eqx.tree_at(
            lambda s: s.eigenvalues,
            self,
            eqx.filter_closure_convert(self.eigenvalues, _with_modes(operator, state)),
            is_leaf=lambda x: x is self.eigenvalues,
        )

    def _expand_eigenvalues(self, w: Array) -> Array:
        if self._pairs is None:
            return w
        # The conjugates of those that stand for a pair are eigenvalues too.
        return jnp.concatenate([w, w[self._pairs].conj()])

    def _square_norms(self, dtype) -> Array:
        """The diagonal of `Q^H Q` (or its equivalent for a half spectrum)."""
        out = self._square_norm.astype(dtype)
        if self._multiplicity is not None:
            out = out * self._multiplicity.astype(dtype)
        return out

    def _divide(self, factors, divisor, vector):
        del factors
        modes = self._flat_modes()
        divisor = divisor[: modes.in_size()]
        x = _mv(self._adjoint, vector)
        x = _mv(modes, x / (self._square_norms(divisor.real.dtype) * divisor))
        return x if jnp.iscomplexobj(vector) else x.real

    def _modes(self, eigenvalues, factors):
        modes = self._flat_modes()
        dtype = modes.in_structure().dtype
        scale = (1 / jnp.sqrt(self._square_norm)).astype(dtype)
        if isinstance(modes, MatrixLinearOperator):
            return MatrixLinearOperator(modes.matrix * scale)
        return FunctionLinearOperator(
            lambda c: modes.mv(c * scale), modes.in_structure()
        )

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
        # As the modes are fixed, this only needs the derivatives of the eigenvalues,
        # and no solves.
        def fn(operator):
            if self.eigenvalues is None:
                w = self._eigenvalues_from_product(operator, state.conjugated)
            else:
                operator = _with_modes(operator, state)
                w = self._eigenvalues_from_function(operator)
            w = self._expand_eigenvalues(w)
            new_state = eqx.tree_at(lambda s: s.eigenvalues, state, w)
            return self.slogdet(new_state, options)

        return eqx.filter_jvp(fn, (operator,), (t_operator,))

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


def _with_modes(
    operator: AbstractLinearOperator, state: EigenbasisState
) -> AbstractLinearOperator:
    """Returns an operator with the same eigenvalues as `state`, for the modes `Q` of
    the solver, given the operator with that state.
    """
    # `(conj(Q) Λ conj(Q)^H)^T = Q Λ Q^H`
    return operator.T if state.conjugated else operator


def _is_half_spectrum(modes: AbstractLinearOperator) -> bool:
    """Whether `modes` are like `irfft`: they map complex coefficients to a real vector,
    so that one coefficient can stand for a pair of conjugate modes.

    As a linear map between real vector spaces, this is not injective: e.g. it ignores
    the imaginary part of the coefficient of a real mode. And in more than one
    dimension, some conjugate pairs have a coefficient each. Then `irfftn` uses only the
    part of these that is conjugate-symmetric.
    """
    return jnp.issubdtype(
        modes.in_structure().dtype, jnp.complexfloating
    ) and not jnp.issubdtype(modes.out_structure().dtype, jnp.complexfloating)


def _expand_half_spectrum(
    modes: AbstractLinearOperator, n: int
) -> tuple[AbstractLinearOperator, Shaped[Array, " n"]]:
    """Returns `n` real orthonormal modes that span the same space as the half spectrum
    `modes`, and the index of a coefficient with the same eigenvalue (up to conjugation)
    as each.
    """
    k = modes.in_size()
    adjoint = conj(modes).T

    def project(c):
        return _mv(adjoint, _mv(modes, c)).real

    # How many modes each coefficient stands for: itself, or a conjugate pair.
    multiplicity = jnp.round(project(jnp.ones(k)))
    index = jnp.arange(k)
    # If the other mode of a pair has a coefficient of its own, then `project` averages
    # the two. So applying it to the index of each gives the index of the other. (In two
    # parts, as large ones are not exact in single precision.)
    partner = jnp.zeros_like(index)
    for part, scale in ((index % 1024, 1), (index // 1024, 1024)):
        part = part.astype(multiplicity.dtype)
        average = project(part) / multiplicity
        partner = partner + scale * jnp.round(2 * average - part).astype(index.dtype)
    # Every coefficient has a real and an imaginary part, and we need `n` in total. A
    # pair with one coefficient needs both. A pair with two coefficients needs the real
    # part of one and the imaginary part of the other. A real mode needs the real part.
    is_pair = multiplicity == 2
    needs_real = is_pair | (index <= partner)
    needs_imag = is_pair | (index > partner)
    needed = jnp.concatenate([needs_real, needs_imag])
    (chosen,) = jnp.nonzero(needed, size=n, fill_value=0)
    chosen = eqx.error_if(
        chosen,
        jnp.sum(needed) != n,
        "lineax: could not find the conjugate pairs of a half spectrum of modes.",
    )
    scale = 1 / jnp.sqrt(jnp.where(partner == index, multiplicity, multiplicity / 2))

    def fn(c):
        parts = jnp.zeros(2 * k, c.dtype).at[chosen].set(c, unique_indices=True)
        return _mv(modes, scale * (parts[:k] + 1j * parts[k:]))

    return FunctionLinearOperator(fn, modes.out_structure()), chosen % k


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
