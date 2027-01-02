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

from .._misc import structure_equal
from .base import (
    AbstractLinearOperator,
    conj,
    diagonal,
    first_column,
    has_matching_structures,
    has_real_dtype,
    is_circulant,
    is_diagonal,
    is_hermitian,
    is_lower_triangular,
    is_negative_semidefinite,
    is_partial_isometry,
    is_positive_semidefinite,
    is_semidefinite,
    is_symmetric,
    is_tridiagonal,
    is_unitary,
    is_upper_triangular,
    linearise,
    maps_complex_to_real,
    maps_real_to_complex,
    materialise,
    rank_range,
    tridiagonal,
)
from .binary import ComposedLinearOperator
from .core import try_structured_materialise


class CongruenceLinearOperator(AbstractLinearOperator):
    """A linear operator representing `P.H @ A @ P`, for a square operator `A` and any
    operator `P`.

    This is a (star) congruence, except that `P` need not be square or nonsingular. For
    example:

    - if `A` is the identity, then this is the Gram operator of `P`;
    - if `P` is tall, then this compresses `A` to a smaller operator, e.g. to its
        restriction to the subspace spanned by the columns of `P`;
    - if `P` is wide, then this is a larger operator of low rank, e.g. `U @ S @ U.H` for
        `P = U.H`.

    This represents the same matrix as composing the three operators, but more is known
    about it:

    - it is Hermitian, or positive or negative semidefinite, if `A` is;
    - for real dtypes, it is symmetric if `A` is.

    If `P` is square or wide then this has the same rank as `A`, so long as `P` has full
    rank. Tag it with [`lineax.full_rank_tag`][] to declare this.

    In addition [`lineax.Composed`][] only has to factorise `P` once.

    !!! Example

        ```python
        A = MatrixLinearOperator(matrix1, positive_semidefinite_tag)
        P = MatrixLinearOperator(matrix2)
        operator = CongruenceLinearOperator(A, P)
        assert is_positive_semidefinite(operator)
        assert jnp.allclose(operator.as_matrix(), matrix2.conj().T @ matrix1 @ matrix2)
        ```
    """

    operator: AbstractLinearOperator
    P: AbstractLinearOperator

    def __check_init__(self):
        if not has_matching_structures(self.operator):
            raise ValueError(
                "The operator `A` of a congruence `P.H @ A @ P` must be square, with "
                "matching input and output structures."
            )
        if not structure_equal(self.operator.in_structure(), self.P.out_structure()):
            raise ValueError("Incompatible linear operator structures")

    def mv(self, vector):
        return self.P.H.mv(self.operator.mv(self.P.mv(vector)))

    def as_matrix(self):
        # Materialise `P` so that e.g. a function is not evaluated again for `P.H`.
        return _as_composed(self.operator, materialise(self.P)).as_matrix()

    def transpose(self):
        # `(P.H @ A @ P).T == P.T @ A.T @ conj(P)`
        return CongruenceLinearOperator(self.operator.T, conj(self.P))

    def in_structure(self):
        return self.P.in_structure()

    def out_structure(self):
        return self.P.in_structure()


CongruenceLinearOperator.__init__.__doc__ = """**Arguments:**

- `operator`: the operator `A`. Must be square, with the same input and output
    structure.
- `P`: the operator `P`. Need not be square.
"""


def _as_composed(
    A: AbstractLinearOperator, P: AbstractLinearOperator
) -> ComposedLinearOperator:
    return ComposedLinearOperator(P.H, ComposedLinearOperator(A, P))


def _mixes_real_complex(operator: AbstractLinearOperator) -> bool:
    return maps_real_to_complex(operator) or maps_complex_to_real(operator)


for transform in (linearise, conj):

    @transform.register(CongruenceLinearOperator)
    def _(operator, transform=transform):
        return CongruenceLinearOperator(
            transform(operator.operator), transform(operator.P)
        )


@materialise.register(CongruenceLinearOperator)
def _(operator):
    maybe_structured_op = try_structured_materialise(operator)
    if maybe_structured_op is not operator:
        return maybe_structured_op
    return CongruenceLinearOperator(
        materialise(operator.operator), materialise(operator.P)
    )


for extract in (diagonal, tridiagonal):

    @extract.register(CongruenceLinearOperator)  # pyright: ignore
    def _(operator, extract=extract):
        return extract(_as_composed(operator.operator, materialise(operator.P)))


@first_column.register(CongruenceLinearOperator)
def _(operator):
    # This only needs one matrix-vector product with each, so don't materialise `P`.
    return first_column(_as_composed(operator.operator, operator.P))


@is_symmetric.register(CongruenceLinearOperator)
def _(operator):
    # `P.H` is only known to be the transpose of `P` if its dtype is real.
    return is_diagonal(operator) or (
        has_real_dtype(operator.P) and is_symmetric(operator.operator)
    )


for check in (is_hermitian, is_positive_semidefinite, is_negative_semidefinite):

    @check.register(CongruenceLinearOperator)
    def _(operator, check=check):
        return check(operator.operator)


@is_circulant.register(CongruenceLinearOperator)
def _(operator):
    return is_circulant(operator.operator) and is_circulant(operator.P)


@is_diagonal.register(CongruenceLinearOperator)
def _(operator):
    if operator.in_size() == 1:
        return True
    return is_diagonal(operator.operator) and is_diagonal(operator.P)


# If `P` is triangular then `P.H` is triangular the other way, so it must be diagonal.
for check in (is_lower_triangular, is_upper_triangular, is_tridiagonal):

    @check.register(CongruenceLinearOperator)
    def _(operator, check=check):
        return is_diagonal(operator) or (
            is_diagonal(operator.P) and check(operator.operator)
        )


# `has_unit_diagonal` is not registered (so `False` via the default): it is not
# preserved, even if `P` has a unit diagonal too.


@rank_range.register(CongruenceLinearOperator)
def _(operator):
    lo, hi = rank_range(operator.operator)
    lo_P, hi_P = rank_range(operator.P)
    # Sylvester's rank inequality. In general this applies to both products, but if
    # `A = B.H @ B` then `rank(P.H @ A @ P) == rank(B @ P)`.
    null = operator.P.out_size() - lo_P
    semidefinite = is_semidefinite(operator.operator)
    loss = null if semidefinite else 2 * null
    lo, hi = max(0, lo - loss), min(hi, hi_P)
    if maps_real_to_complex(operator.P):
        # Each complex dimension in between can hold two real ones.
        hi = min(2 * hi, operator.in_size())
    if _mixes_real_complex(operator.P) and not semidefinite:
        # Taking the real part can lose rank, e.g. `P.H @ 1j @ P` is zero.
        lo = 0
    return lo, hi


@is_partial_isometry.register(CongruenceLinearOperator)
def _(operator):
    P = operator.P
    # This needs `P @ P.H == I`, so not if `P` is tall, or takes the real part.
    return (
        is_unitary(P)
        and not _mixes_real_complex(P)
        and P.out_size() <= P.in_size()
        and is_partial_isometry(operator.operator)
    )
