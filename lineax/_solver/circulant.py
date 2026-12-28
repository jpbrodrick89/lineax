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

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import ArrayLike, Real

from .._operator import AbstractLinearOperator, first_column, is_circulant
from .eigenbasis import AbstractEigenbasisLinearSolver, size_and_dtype
from .misc import flat_basis


class Circulant(AbstractEigenbasisLinearSolver):
    """Circulant solver for linear systems.

    Requires that the operator be circulant. Then $Ax = b$ is solved by dividing by the
    eigenvalues of $A$, which are the FFT of its first column.

    This solver can handle singular operators (i.e. zero eigenvalues).
    """

    well_posed: bool = False
    rcond: Real[ArrayLike, ""] | None = None

    def _decompose(self, operator: AbstractLinearOperator):
        if operator.in_size() != operator.out_size():
            raise ValueError(
                "`Circulant` may only be used for linear solves with square matrices"
            )
        if not is_circulant(operator):
            raise ValueError(
                "`Circulant` may only be used for linear solves with circulant matrices"
            )
        # The modes are the Fourier modes.
        column = first_column(operator)
        n = len(column)
        if n == 0:
            # `jnp.fft` rejects empty arrays.
            eigenvalues = column
        elif jnp.iscomplexobj(column):
            eigenvalues = jnp.fft.fft(column)
        else:
            # The other eigenvalues are the conjugates of these.
            half = jnp.fft.rfft(column)
            rest = jnp.flip(half[1 : (n + 1) // 2]).conj()
            eigenvalues = jnp.concatenate([half, rest])
        return eigenvalues, None, n

    def _divide(self, modes, divisor, vector):
        n = len(vector)
        if n == 0:
            return vector
        if jnp.iscomplexobj(vector):
            return jnp.fft.ifft(jnp.fft.fft(vector) / divisor)
        # The operator is real too, so half of the eigenvalues are redundant.
        return jnp.fft.irfft(jnp.fft.rfft(vector) / divisor[: n // 2 + 1], n=n)

    def _span(self, modes, magnitudes, nonzero, ranks, space, packed_structures):
        n, dtype = size_and_dtype(packed_structures)

        def synthesis(c):
            if not jnp.issubdtype(dtype, jnp.complexfloating):
                # For a real basis, use the Hartley modes `cos(2πjk/n) + sin(2πjk/n)`.
                # Modes `k` and `n - k` span the same plane as the corresponding
                # conjugate pair of Fourier modes, whose eigenvalues have equal
                # magnitude, and so are masked together.
                c_hat = jnp.fft.fft(c, norm="ortho")
                return c_hat.real - c_hat.imag
            return jnp.fft.ifft(c, norm="ortho")

        if space == "row":
            return flat_basis(synthesis, n, dtype, packed_structures, nonzero)

        # At least `lo` modes are not in the null space, so leave out those with the
        # largest eigenvalues.
        lo, _ = ranks
        indices = jnp.argsort(magnitudes)[: n - lo]

        def null_synthesis(c):
            c = jnp.zeros(n, c.dtype).at[indices].set(c, unique_indices=True)
            return synthesis(c)

        mask = jnp.invert(nonzero[indices])
        return flat_basis(null_synthesis, n - lo, dtype, packed_structures, mask)

    def slogdet_jvp(self, operator, t_operator, state, options):
        # This takes an FFT of the first column and its tangent, and no solves.
        del state
        return eqx.filter_jvp(
            lambda op: self.slogdet(self.init(op, options), options),
            (operator,),
            (t_operator,),
        )

    def assume_full_rank(self):
        return self.well_posed


Circulant.__init__.__doc__ = """**Arguments**:

- `well_posed`: if `False`, then singular operators are accepted, and the pseudoinverse
    solution is returned. If `True` then passing a singular operator will cause an error
    to be raised instead.
- `rcond`: the relative cutoff for the pseudoinverse: eigenvalues whose magnitude is at
    most `rcond` times the largest are treated as zero. Defaults to a small multiple
    (currently 2) of `eps * N`, where `eps` is machine epsilon and `N` is the input (or
    output) size of the operator. This is not small for large operators in single
    precision (about 0.02 for `N = 100000`), so consider passing a smaller value for
    those. A negative value is replaced with machine epsilon. Only used if
    `well_posed=False`.
"""
