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

import jax.lax as lax
import jax.numpy as jnp


def givens_rotation(a, b, nonneg_r: bool = False):
    """Constructs a Givens rotation `(cs, sn)` such that applying `rotate_vector` at a
    pair of entries holding `(a, b)` zeroes out the second of the two, along with the
    resulting first entry `r`:

        cs.conj() * a - sn.conj() * b == r
        sn * a + cs * b == 0

    Safe against `a == 0`, `b == 0`, and overflow for large `|a|`/`|b|` (never squares
    either input, unlike the naive `r = sqrt(a**2 + b**2)`).

    The construction above leaves the sign of `r` unconstrained (whichever sign falls
    out of picking the numerically-stable branch); this is fine when, as in GMRES, the
    rotation is only ever used to eliminate an entry and the resulting value is
    otherwise just carried along self-consistently.

    Some algorithms instead rely on a different, but equally standard, convention: `r`
    always `>= 0`, and the *other* sign relationship between the rotated components,

        c * a + s * b == r
        c * b - s * a == 0

    (e.g. LSMR, after Choi's thesis). `nonneg_r=True` returns `(c, s, r)` satisfying
    this instead: negating `cs`/`sn`/`r` together whenever `r < 0` preserves the first
    pair of identities while flipping the sign of `r`, and then separately negating
    just `sn` converts from the first pair of identities to the second (substituting
    `s = -sn` into `c * a + s * b` recovers `cs * a - sn * b`, i.e. the same `r`, and
    into `c * b - s * a` recovers `cs * b + sn * a`, i.e. the first convention's `0`).
    These two negations are independent and both needed for this convention; neither
    alone reproduces it.
    """
    b_zero = jnp.abs(b) == 0
    a_lt_b = jnp.abs(a) < jnp.abs(b)
    t = -jnp.where(a_lt_b, a, b) / jnp.where(a_lt_b, b, a)
    inv_norm = lax.rsqrt(1 + jnp.abs(t) ** 2).astype(t.dtype)
    cs = jnp.where(b_zero, 1, jnp.where(a_lt_b, inv_norm * t, inv_norm))
    sn = jnp.where(b_zero, 0, jnp.where(a_lt_b, inv_norm, inv_norm * t))
    r = cs.conj() * a - sn.conj() * b
    if nonneg_r:
        neg = r < 0
        cs = jnp.where(neg, -cs, cs)
        sn = jnp.where(neg, -sn, sn)
        r = jnp.where(neg, -r, r)
        sn = -sn
    return cs, sn, r


def rotate_vector(vec, i, cs, sn):
    """Applies the Givens rotation `(cs, sn)` (as constructed by `givens_rotation`,
    with its default `nonneg_r=False`) to the pair of entries `(i, i + 1)` of `vec`.

    This only implements the first convention described in `givens_rotation`; passing
    the `(c, s)` returned by `nonneg_r=True` here would apply the wrong sign relation.
    """
    x1 = vec[i]
    y1 = vec[i + 1]
    x2 = cs.conj() * x1 - sn.conj() * y1
    y2 = sn * x1 + cs * y1
    return vec.at[i].set(x2).at[i + 1].set(y2)
