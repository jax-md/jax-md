# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for jax_md.util."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as onp

from jax_md import util


class UtilTest(absltest.TestCase):

  def test_merge_dicts_default(self):
    a = {'x': 1, 'y': 2}
    b = {'y': 20, 'z': 30}
    merged = util.merge_dicts(a, b)
    self.assertEqual(merged, {'x': 1, 'y': 20, 'z': 30})
    # Ensure inputs are not mutated
    self.assertEqual(a, {'x': 1, 'y': 2})
    self.assertEqual(b, {'y': 20, 'z': 30})

  def test_merge_dicts_ignore_unused_parameters(self):
    a = {'x': 1, 'y': 2}
    b = {'y': 20, 'z': 30, 'x': None}
    merged = util.merge_dicts(a, b, ignore_unused_parameters=True)
    self.assertEqual(merged, {'x': 1, 'y': 20})
    self.assertEqual(a, {'x': 1, 'y': 2})

  def test_safe_mask_avoids_invalid_masked_values(self):
    mask = jnp.array([True, False, True])
    # The masked entry is negative, so sqrt is undefined there. Replacing it
    # before applying fn keeps both the output and the gradient finite.
    vals = jnp.array([4.0, -1.0, 9.0])
    out = util.safe_mask(mask, lambda x: jnp.sqrt(x), vals, placeholder=-1.0)
    onp.testing.assert_allclose(onp.asarray(out), [2.0, -1.0, 3.0])

    grad = jax.grad(
        lambda v: jnp.sum(
            util.safe_mask(mask, lambda x: jnp.sqrt(x), v, placeholder=-1.0)
        )
    )(vals)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad))))
    onp.testing.assert_allclose(
        onp.asarray(grad), [0.25, 0.0, 1.0 / 6.0], rtol=1e-6
    )

  def test_high_precision_sum_preserves_dtype(self):
    arr = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    result = util.high_precision_sum(arr)
    self.assertEqual(result.dtype, jnp.float32)
    self.assertAlmostEqual(float(result), 6.0)


if __name__ == '__main__':
  absltest.main()
