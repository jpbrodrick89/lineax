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

import jax.numpy as jnp
from jaxtyping import ArrayLike, Real

from .._operator import (
    AbstractLinearOperator,
    diagonal,
    has_unit_diagonal,
    is_diagonal,
    TaggedLinearOperator,
)
from .._tags import diagonal_tag
from .eigenbasis import AbstractEigenbasisLinearSolver, size_and_dtype
from .misc import flat_basis


class Diagonal(AbstractEigenbasisLinearSolver):
    """Diagonal solver for linear systems.

    Requires that the operator be diagonal. Then $Ax = b$, with $A = diag[a]$, is
    solved simply by doing an elementwise division $x = b / a$.

    This solver can handle singular operators (i.e. diagonal entries with value 0).
    """

    well_posed: bool = False
    rcond: Real[ArrayLike, ""] | None = None

    def _check_operator(self, operator: AbstractLinearOperator):
        if operator.in_size() != operator.out_size():
            raise ValueError(
                "`Diagonal` may only be used for linear solves with square matrices"
            )
        if not is_diagonal(operator):
            raise ValueError(
                "`Diagonal` may only be used for linear solves with diagonal matrices"
            )

    def _kept_rank(self, operator: AbstractLinearOperator) -> None:
        return None

    def _decompose(self, operator: AbstractLinearOperator):
        # The modes are the coordinate vectors.
        diag = diagonal(operator)
        return (jnp.ones_like(diag) if has_unit_diagonal(operator) else diag), None

    def _conj_modes(self, modes):
        return modes

    def _divide(self, modes, divisor, vector):
        return vector / divisor

    def _span(self, modes, magnitudes, nonzero, ranks, space, packed_structures):
        # A declared rank could be used to leave some of the modes out, but then the
        # basis would not be diagonal, and that structure is worth more.
        mask = nonzero if space == "row" else jnp.invert(nonzero)
        (size,) = mask.shape
        _, dtype = size_and_dtype(packed_structures)
        basis = flat_basis(lambda c: c, size, dtype, packed_structures, mask)
        return TaggedLinearOperator(basis, diagonal_tag)

    def slogdet_jvp(self, operator, t_operator, state, options):
        # The default rule is a single solve and an elementwise product: cheaper than
        # differentiating `slogdet`. It also gives zero for any entries that are masked
        # out, for which the derivative of `slogdet` would be `nan`.
        del operator, t_operator, state, options
        return None

    def assume_full_rank(self):
        return self.well_posed


Diagonal.__init__.__doc__ = """**Arguments**:

- `well_posed`: if `False`, then singular operators are accepted, and the pseudoinverse
    solution is returned. If `True` then passing a singular operator will cause an error
    to be raised instead.
- `rcond`: the relative cutoff for the pseudoinverse: diagonal entries whose magnitude
    is at most `rcond` times the largest are treated as zero. Defaults to a small
    multiple (currently 2) of `eps * N`, where `eps` is machine epsilon and `N` is the
    input (or output) size of the operator. This is not small for large operators in
    single precision (about 0.02 for `N = 100000`), so consider passing a smaller value
    for those. A negative value is replaced with machine epsilon. Only used if
    `well_posed=False`.
"""
