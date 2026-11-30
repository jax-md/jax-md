# Copyright 2019 Google LLC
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

"""Tests for google3.third_party.py.jax_md.simulate."""

import functools
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized

from jax import jit
from jax import vmap
from jax import random
from jax import lax
from jax import grad

import jax
import jax.numpy as np

from jax_md import quantity
from jax_md import simulate
from jax_md import space
from jax_md import energy
from jax_md import util
from jax_md import test_util
from jax_md import partition
from jax_md import smap
from jax_md import dataclasses
from jax_md.util import *

from functools import partial

jax.config.parse_flags_with_absl()


PARTICLE_COUNT = 1000
DYNAMICS_STEPS = 800
SHORT_DYNAMICS_STEPS = 20
STOCHASTIC_SAMPLES = 5
SPATIAL_DIMENSION = [2, 3]
COORDS = ['fractional', 'real']

LANGEVIN_PARTICLE_COUNT = 8000
LANGEVIN_DYNAMICS_STEPS = 8000

BROWNIAN_PARTICLE_COUNT = 24000
BROWNIAN_DYNAMICS_STEPS = 8000

DTYPE: list[Any] = [f32]
if util.x64_enabled():
  DTYPE += [f64]


ke_fn = lambda p, m: quantity.kinetic_energy(momentum=p, mass=m)
kT_fn = lambda p, m: quantity.temperature(momentum=p, mass=m)


def _lennard_jones_crystal(dtype, fractional=True):
  """A 108-atom Lennard-Jones fcc crystal whose box is stretched 3% along z."""
  R, box = test_util.make_fcc_fractional(3, 1.56, dtype)
  box = box.at[2, 2].multiply(1.03)
  displacement, shift = space.periodic_general(
    box, fractional_coordinates=fractional
  )
  E = energy.lennard_jones_pair(displacement, r_onset=1.8, r_cutoff=2.0)
  return E, shift, R if fractional else space.transform(box, R), box


def _run(apply_fn, state, steps=200):
  return jit(lambda s: lax.fori_loop(0, steps, lambda i, s: apply_fn(s), s))(
    state
  )


def _assert_same_state(test, real, other, other_fractional, tol=1e-9):
  """Asserts that two NPT states agree; ``real`` has real coordinates."""
  test.assertAllClose(real.box, other.box, atol=tol, rtol=0)
  d = space.transform(space.inverse(real.box), real.position)
  if other_fractional:
    d = d - other.position
  else:
    d = d - space.transform(space.inverse(other.box), other.position)
  test.assertLess(np.max(np.abs(d - np.round(d))), tol)
  test.assertAllClose(real.momentum, other.momentum, atol=tol, rtol=0)


# pylint: disable=invalid-name
class SimulateTest(test_util.JAXMDTestCase):
  # pylint: disable=g-complex-comprehension
  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': '_dim={}_dtype={}'.format(dim, dtype.__name__),
        'spatial_dimension': dim,
        'dtype': dtype,
      }
      for dim in SPATIAL_DIMENSION
      for dtype in DTYPE
    )
  )
  def test_nve_ensemble(self, spatial_dimension, dtype):
    key = random.PRNGKey(0)
    pos_key, center_key, vel_key, mass_key = random.split(key, 4)
    R = random.normal(pos_key, (PARTICLE_COUNT, spatial_dimension), dtype=dtype)
    R0 = random.normal(
      center_key, (PARTICLE_COUNT, spatial_dimension), dtype=dtype
    )
    mass = random.uniform(
      mass_key, (PARTICLE_COUNT,), minval=0.1, maxval=5.0, dtype=dtype
    )
    _, shift = space.free()

    E = lambda R, **kwargs: np.sum((R - R0) ** 2)

    init_fn, apply_fn = simulate.nve(E, shift, 1e-3)
    apply_fn = jit(apply_fn)

    state = init_fn(vel_key, R, kT=0.5, mass=mass)

    E_T = lambda state: E(state.position) + ke_fn(state.momentum, state.mass)
    E_initial = E_T(state)

    for _ in range(DYNAMICS_STEPS):
      state = apply_fn(state)
      E_total = E_T(state)
      assert np.abs(E_total - E_initial) < E_initial * 0.01
      assert state.position.dtype == dtype

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': '_dim={}_dtype={}'.format(dim, dtype.__name__),
        'spatial_dimension': dim,
        'dtype': dtype,
      }
      for dim in SPATIAL_DIMENSION
      for dtype in DTYPE
    )
  )
  def test_nve_jammed(self, spatial_dimension, dtype):
    key = random.PRNGKey(0)

    state = test_util.load_jammed_state('simulation_test_state.npy', dtype)
    displacement_fn, shift_fn = space.periodic(state.box[0, 0])

    E = energy.soft_sphere_pair(displacement_fn, state.species, state.sigma)

    init_fn, apply_fn = simulate.nve(E, shift_fn, 1e-3)
    apply_fn = jit(apply_fn)

    state = init_fn(key, state.real_position, kT=1e-3)

    E_T = lambda state: E(state.position) + ke_fn(state.momentum, state.mass)
    E_initial = E_T(state) * np.ones((DYNAMICS_STEPS,))

    def step_fn(i, state_and_energy):
      state, energy = state_and_energy
      state = apply_fn(state)
      energy = energy.at[i].set(E_T(state))
      return state, energy

    Es = np.zeros((DYNAMICS_STEPS,))
    state, Es = lax.fori_loop(0, DYNAMICS_STEPS, step_fn, (state, Es))

    tol = 1e-3 if dtype is f32 else 1e-7
    self.assertEqual(state.position.dtype, dtype)
    self.assertAllClose(Es, E_initial, rtol=tol, atol=tol)

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}_coordinates={coords}',
        'dtype': dtype,
        'coords': coords,
      }
      for dtype in DTYPE
      for coords in COORDS
    )
  )
  def test_nve_jammed_periodic_general(self, dtype, coords):
    key = random.PRNGKey(0)

    state = test_util.load_jammed_state('simulation_test_state.npy', dtype)
    displacement_fn, shift_fn = space.periodic_general(
      state.box, coords == 'fractional'
    )

    E = energy.soft_sphere_pair(displacement_fn, state.species, state.sigma)

    init_fn, apply_fn = simulate.nve(E, shift_fn, 1e-3)
    apply_fn = jit(apply_fn)

    state = init_fn(key, getattr(state, coords + '_position'), kT=1e-3)

    E_T = lambda state: E(state.position) + ke_fn(state.momentum, state.mass)
    E_initial = E_T(state) * np.ones((DYNAMICS_STEPS,))

    def step_fn(i, state_and_energy):
      state, energy = state_and_energy
      state = apply_fn(state)
      energy = energy.at[i].set(E_T(state))
      return state, energy

    Es = np.zeros((DYNAMICS_STEPS,))
    state, Es = lax.fori_loop(0, DYNAMICS_STEPS, step_fn, (state, Es))

    tol = 1e-3 if dtype is f32 else 1e-7
    self.assertEqual(state.position.dtype, dtype)
    self.assertAllClose(Es, E_initial, rtol=tol, atol=tol)

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': '_dim={}_dtype={}'.format(dim, dtype.__name__),
        'spatial_dimension': dim,
        'dtype': dtype,
      }
      for dim in SPATIAL_DIMENSION
      for dtype in DTYPE
    )
  )
  def test_nve_neighbor_list(self, spatial_dimension, dtype):
    Nx = particles_per_side = 8
    spacing = f32(1.25)

    tol = 5e-12 if dtype == np.float64 else 5e-3

    L = Nx * spacing
    if spatial_dimension == 2:
      R = np.stack([np.array(r) for r in onp.ndindex(Nx, Nx)]) * spacing
    elif spatial_dimension == 3:
      R = np.stack([np.array(r) for r in onp.ndindex(Nx, Nx, Nx)]) * spacing

    R = np.array(R, dtype)

    displacement, shift = space.periodic(L)

    neighbor_fn, energy_fn = energy.lennard_jones_neighbor_list(displacement, L)
    exact_energy_fn = energy.lennard_jones_pair(displacement)

    init_fn, apply_fn = simulate.nve(energy_fn, shift, 1e-3)
    exact_init_fn, exact_apply_fn = simulate.nve(exact_energy_fn, shift, 1e-3)

    nbrs = neighbor_fn(R)
    state = init_fn(random.PRNGKey(0), R, kT=0.5, neighbor=nbrs)
    exact_state = exact_init_fn(random.PRNGKey(0), R, kT=0.5)

    def body_fn(i, state):
      state, nbrs, exact_state = state
      nbrs = neighbor_fn(state.position, nbrs)
      state = apply_fn(state, neighbor=nbrs)
      return state, nbrs, exact_apply_fn(exact_state)

    step = 0
    for i in range(20):
      new_state, nbrs, new_exact_state = lax.fori_loop(
        0, 100, body_fn, (state, nbrs, exact_state)
      )
      if nbrs.did_buffer_overflow:
        nbrs = neighbor_fn(state.position)
      else:
        state = new_state
        exact_state = new_exact_state
        step += 1
    assert state.position.dtype == dtype
    self.assertAllClose(
      state.position, exact_state.position, atol=tol, rtol=tol
    )

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dim={dim}_dtype={dtype.__name__}_sy_steps={sy_steps}',
        'spatial_dimension': dim,
        'dtype': dtype,
        'sy_steps': sy_steps,
      }
      for dim in SPATIAL_DIMENSION
      for dtype in DTYPE
      for sy_steps in [1, 3, 5, 7]
    )
  )
  def test_nvt_nose_hoover(self, spatial_dimension, dtype, sy_steps):
    key = random.PRNGKey(0)

    box_size = quantity.box_size_at_number_density(
      PARTICLE_COUNT, f32(1.2), spatial_dimension
    )
    displacement_fn, shift_fn = space.periodic(box_size)

    bonds_i = np.arange(PARTICLE_COUNT)
    bonds_j = np.roll(bonds_i, 1)
    bonds = np.stack([bonds_i, bonds_j])

    E = energy.simple_spring_bond(displacement_fn, bonds)

    invariant = partial(simulate.nvt_nose_hoover_invariant, E)

    for _ in range(STOCHASTIC_SAMPLES):
      key, pos_key, vel_key, T_key, masses_key = random.split(key, 5)

      R = box_size * random.uniform(
        pos_key, (PARTICLE_COUNT, spatial_dimension), dtype=dtype
      )
      T = random.uniform(T_key, (), minval=0.3, maxval=1.4, dtype=dtype)
      mass = 1 + random.uniform(masses_key, (PARTICLE_COUNT,), dtype=dtype)
      init_fn, apply_fn = simulate.nvt_nose_hoover(
        E, shift_fn, 1e-3, T, sy_steps=sy_steps
      )
      apply_fn = jit(apply_fn)

      state = init_fn(vel_key, R, mass=mass)

      initial = invariant(state, T)

      for _ in range(DYNAMICS_STEPS):
        state = apply_fn(state)

      T_final = kT_fn(state.momentum, state.mass)
      assert np.abs(T_final - T) / T < 0.1
      tol = 5e-4 if dtype is f32 else 1e-6
      self.assertAllClose(invariant(state, T), initial, rtol=tol)
      self.assertEqual(state.position.dtype, dtype)

  def test_nvt_nose_hoover_single_thermostat(self):
    """chain_length=1 must match a chain whose second thermostat is frozen."""
    N = 64
    box_size = quantity.box_size_at_number_density(N, 1.2, 2)
    displacement_fn, shift_fn = space.periodic(box_size)

    bonds_i = np.arange(N)
    bonds = np.stack([bonds_i, np.roll(bonds_i, 1)])
    E = energy.simple_spring_bond(displacement_fn, bonds)

    pos_key, vel_key = random.split(random.PRNGKey(0))
    R = box_size * random.uniform(pos_key, (N, 2), dtype=f32)

    def run_chain(tau):
      init_fn, apply_fn = simulate.nvt_nose_hoover(
        E, shift_fn, 1e-3, 0.8, chain_length=len(tau)
      )
      state = init_fn(vel_key, R)
      chain = state.chain.set(tau=np.array(tau, state.chain.mass.dtype))
      state = state.set(chain=chain)
      return lax.fori_loop(0, DYNAMICS_STEPS, lambda i, s: apply_fn(s), state)

    single = run_chain([0.1])
    frozen = run_chain([0.1, 1e15])
    self.assertAllClose(single.position, frozen.position)
    self.assertAllClose(single.momentum, frozen.momentum)
    self.assertAllClose(single.chain.momentum[0], frozen.chain.momentum[0])

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'dtype={dtype.__name__}_sy_steps={sy_steps}',
        'dtype': dtype,
        'sy_steps': sy_steps,
      }
      for dtype in DTYPE
      for sy_steps in [1, 3, 5, 7]
    )
  )
  def test_nvt_nose_hoover_jammed(self, dtype, sy_steps):
    key = random.PRNGKey(0)

    state = test_util.load_jammed_state('simulation_test_state.npy', dtype)
    displacement_fn, shift_fn = space.periodic(state.box[0, 0])

    E = energy.soft_sphere_pair(displacement_fn, state.species, state.sigma)
    invariant = partial(simulate.nvt_nose_hoover_invariant, E)

    kT = 1e-3
    init_fn, apply_fn = simulate.nvt_nose_hoover(
      E, shift_fn, 1e-3, kT=kT, sy_steps=sy_steps
    )
    apply_fn = jit(apply_fn)

    state = init_fn(key, state.real_position)

    E_initial = invariant(state, kT) * np.ones((DYNAMICS_STEPS,))

    def step_fn(i, state_and_energy):
      state, energy = state_and_energy
      state = apply_fn(state)
      energy = energy.at[i].set(invariant(state, kT))
      return state, energy

    Es = np.zeros((DYNAMICS_STEPS,))
    state, Es = lax.fori_loop(0, DYNAMICS_STEPS, step_fn, (state, Es))

    tol = 1e-3 if dtype is f32 else 1e-7
    self.assertEqual(state.position.dtype, dtype)
    self.assertAllClose(Es, E_initial, rtol=tol, atol=tol)

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'dtype={dtype.__name__}_sy_steps={sy_steps}',
        'dtype': dtype,
        'sy_steps': sy_steps,
      }
      for dtype in DTYPE
      for sy_steps in [1, 3, 5, 7]
    )
  )
  def test_npt_nose_hoover_jammed(self, dtype, sy_steps):
    key = random.PRNGKey(0)

    state = test_util.load_jammed_state('simulation_test_state.npy', dtype)
    displacement_fn, shift_fn = space.periodic_general(state.box)

    E = energy.soft_sphere_pair(displacement_fn, state.species, state.sigma)
    invariant = partial(simulate.npt_nose_hoover_invariant, E)
    pressure_fn = partial(quantity.pressure, E)

    nhc_kwargs = {sy_steps: sy_steps}
    kT = 1e-3
    P = state.pressure
    init_fn, apply_fn = simulate.npt_nose_hoover(
      E, shift_fn, 1e-3, P, kT, nhc_kwargs, nhc_kwargs
    )
    apply_fn = jit(apply_fn)

    state = init_fn(key, state.fractional_position, state.box)

    E_initial = invariant(state, P, kT) * np.ones((DYNAMICS_STEPS,))
    P_target = P * np.ones((DYNAMICS_STEPS,))

    def step_fn(i, state_energy_pressure):
      state, energy, pressure = state_energy_pressure
      state = apply_fn(state)
      energy = energy.at[i].set(invariant(state, P, kT))
      box = simulate.npt_box(state)
      KE = ke_fn(state.momentum, state.mass)
      p = pressure_fn(state.position, box, KE)
      pressure = pressure.at[i].set(p)
      return state, energy, pressure

    Es = np.zeros((DYNAMICS_STEPS,))
    Ps = np.zeros((DYNAMICS_STEPS,))
    state, Es, Ps = lax.fori_loop(0, DYNAMICS_STEPS, step_fn, (state, Es, Ps))

    tol = 1e-3 if dtype is f32 else 1.2e-4
    self.assertEqual(state.position.dtype, dtype)
    self.assertAllClose(Es, E_initial, rtol=tol, atol=tol)
    self.assertAllClose(Ps, P_target, rtol=0.05, atol=0.05)

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}_coupling={coupling}',
        'dtype': dtype,
        'coupling': coupling,
      }
      for dtype in DTYPE
      for coupling in ['anisotropic', 'semi-isotropic', 'isotropic']
    )
  )
  def test_npt_nose_hoover_flex_lennard_jones(self, dtype, coupling):
    """The invariant is conserved and the box deforms only as allowed."""
    E, shift, R, box = _lennard_jones_crystal(dtype)
    kT, P = 0.1, 0.1
    init_fn, apply_fn = simulate.npt_nose_hoover_flex(
      E, shift, 0.005, P, kT, coupling=coupling
    )
    state = init_fn(random.PRNGKey(0), R, box)
    invariant = partial(simulate.npt_nose_hoover_flex_invariant, E)
    H_initial = invariant(state, P, kT)

    def step(state, _):
      state = apply_fn(state)
      return state, (invariant(state, P, kT), state.box)

    state, (H, boxes) = jit(lambda s: lax.scan(step, s, None, length=4000))(
      state
    )
    # Average over the box oscillations.
    F = np.mean(boxes[2000:], 0) @ space.inverse(box)

    tol = 1e-3 if dtype is f32 else 1.2e-4
    self.assertEqual(state.position.dtype, dtype)
    self.assertAllClose(H, H_initial * np.ones_like(H), rtol=tol, atol=tol)
    self.assertTrue(partition.is_box_valid(state.box))
    if coupling == 'isotropic':
      self.assertAllClose(
        F, F[0, 0] * np.eye(3, dtype=dtype), atol=tol * 1e-2, rtol=0
      )
    elif coupling == 'semi-isotropic':
      self.assertAllClose(F, np.diag(np.diagonal(F)))
      self.assertAllClose(F[0, 0], F[1, 1])
    if coupling != 'isotropic':
      # The stretched z axis relaxes towards the others.
      self.assertLess(F[2, 2], F[0, 0] - 0.01)

  @parameterized.parameters('anisotropic', 'semi-isotropic', 'isotropic')
  def test_npt_nose_hoover_flex_pressure(self, coupling):
    """The pressure components the coupling controls average to the target."""
    E, shift, R, box = _lennard_jones_crystal(f32)
    kT, P, dt = 0.1, 0.1, 0.005
    init_fn, apply_fn = simulate.npt_nose_hoover_flex(
      E,
      shift,
      dt,
      P,
      kT,
      barostat_kwargs={'tau': 100 * dt},
      coupling=coupling,
    )
    state = init_fn(random.PRNGKey(0), R, box)

    def step(state, _):
      state = apply_fn(state)
      return state, simulate.pressure_tensor_flex(state)

    _, P_t = jit(lambda s: lax.scan(step, s, None, length=4000))(state)
    P_xx, P_yy, P_zz = np.mean(np.diagonal(P_t[2000:], axis1=1, axis2=2), 0)

    if coupling == 'anisotropic':
      controlled = [P_xx, P_yy, P_zz]
      # No shear stress is left either.
      shear = np.mean(P_t[2000:], 0)[np.triu_indices(3, 1)]
      self.assertLess(float(np.max(np.abs(shear))), 0.02)
    elif coupling == 'semi-isotropic':
      controlled = [(P_xx + P_yy) / 2, P_zz]
    else:
      controlled = [(P_xx + P_yy + P_zz) / 3]
    for P_controlled in controlled:
      self.assertLess(abs(float(P_controlled) - P), 0.02)

  def test_npt_nose_hoover_flex_isotropic_matches_npt_nose_hoover(self):
    if not util.x64_enabled():
      self.skipTest('Needs float64.')
    E, shift, R, box = _lennard_jones_crystal(f64, fractional=False)
    # dt is exact in float32, as npt_nose_hoover casts its half step.
    args = (E, shift, 2.0**-8, 0.1, 0.1)
    init_iso, apply_iso = simulate.npt_nose_hoover(*args)
    init_flex, apply_flex = simulate.npt_nose_hoover_flex(
      *args, coupling='isotropic'
    )
    key = random.PRNGKey(0)
    iso = _run(apply_iso, init_iso(key, R, box))
    flex = _run(apply_flex, init_flex(key, R, box))
    _assert_same_state(self, flex, iso, other_fractional=False)

  def test_npt_nose_hoover_flex_real_matches_fractional(self):
    if not util.x64_enabled():
      self.skipTest('Needs float64.')
    states = []
    for fractional in (False, True):
      E, shift, R, box = _lennard_jones_crystal(f64, fractional=fractional)
      init_fn, apply_fn = simulate.npt_nose_hoover_flex(
        E, shift, 0.005, 0.1, 0.1, barostat_kwargs={'tau': 0.5}
      )
      states.append(_run(apply_fn, init_fn(random.PRNGKey(0), R, box)))
    _assert_same_state(self, *states, other_fractional=True)

  def test_npt_nose_hoover_flex_rejects_bad_coupling(self):
    E = lambda R, **kw: np.sum(R * 0)
    _, shift = space.periodic_general(5.0)
    with self.assertRaisesRegex(ValueError, 'coupling must be'):
      simulate.npt_nose_hoover_flex(
        E, shift, 0.005, 0.1, 0.1, coupling='triclinic'
      )
    init_fn, _ = simulate.npt_nose_hoover_flex(
      E, shift, 0.005, 0.1, 0.1, coupling='semi-isotropic'
    )
    with self.assertRaisesRegex(ValueError, 'three dimensions'):
      init_fn(random.PRNGKey(0), np.zeros((4, 2)), 5.0)

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_npt_csvr(self, dtype):
    particle_count = 64
    box = dtype((particle_count / 0.7) ** (1 / 3))
    grid = np.stack(
      np.meshgrid(*[np.arange(4, dtype=dtype)] * 3, indexing='ij'), axis=-1
    )
    position = (grid.reshape(-1, 3) + dtype(0.5)) / dtype(4)
    displacement, shift = space.periodic_general(box)
    energy_fn = energy.lennard_jones_pair(
      displacement,
      sigma=dtype(1.0),
      epsilon=dtype(1.0),
      r_onset=dtype(1.8),
      r_cutoff=dtype(2.0),
    )
    init_fn, apply_fn = simulate.npt_csvr(
      energy_fn,
      shift,
      dt=dtype(2e-3),
      pressure=dtype(0.4),
      kT=dtype(1.0),
      tau_p=dtype(1.0),
      tau_t=dtype(0.1),
    )
    apply_fn = jit(apply_fn)
    state = init_fn(random.PRNGKey(0), position, box=box)
    self.assertFalse(np.allclose(np.sum(state.momentum, axis=0), 0))
    initial_box = state.box
    initial_conserved = state.conserved_quantity

    def step_fn(i, state_and_conserved):
      state, conserved = state_and_conserved
      state = apply_fn(state)
      return state, conserved.at[i].set(state.conserved_quantity)

    conserved = np.zeros((SHORT_DYNAMICS_STEPS,), dtype=dtype)
    state, conserved = lax.fori_loop(
      0, SHORT_DYNAMICS_STEPS, step_fn, (state, conserved)
    )

    kinetic = quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)
    volume = quantity.volume(3, state.box)
    pressure = (2 * kinetic - state.dUdV) / (3 * volume)
    expected_pressure = quantity.pressure(
      energy_fn, state.position, state.box, kinetic
    )
    expected_force = quantity.force(energy_fn)(state.position, box=state.box)
    expected_energy = energy.lennard_jones_pair(
      space.periodic_general(state.box)[0],
      sigma=dtype(1.0),
      epsilon=dtype(1.0),
      r_onset=dtype(1.8),
      r_cutoff=dtype(2.0),
    )(state.position)
    tol = 2e-4 if dtype is f32 else 1e-10

    self.assertEqual(state.position.dtype, dtype)
    self.assertEqual(state.box.dtype, dtype)
    self.assertFalse(np.allclose(state.box, initial_box))
    self.assertAllClose(
      state.potential_energy,
      expected_energy,
      rtol=tol,
      atol=tol,
    )
    self.assertAllClose(state.force, expected_force, rtol=tol, atol=tol)
    self.assertAllClose(pressure, expected_pressure, rtol=tol, atol=tol)
    self.assertAllClose(
      conserved,
      np.full_like(conserved, initial_conserved),
      rtol=2e-4,
      atol=2e-4,
    )
    for value in (
      state.position,
      state.momentum,
      state.force,
      state.potential_energy,
      state.dUdV,
      state.box,
      pressure,
    ):
      self.assertTrue(np.all(np.isfinite(value)))

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_npt_csvr_initialization(self, dtype):
    particle_count = 8
    position = (
      np.stack(
        np.meshgrid(*[np.arange(2, dtype=dtype)] * 3, indexing='ij'),
        axis=-1,
      ).reshape(-1, 3)
      + dtype(0.5)
    ) / dtype(2)
    mass = np.arange(1, particle_count + 1, dtype=dtype)
    momenta = np.arange(1, position.size + 1, dtype=dtype).reshape(
      position.shape
    ) / dtype(10)
    temperature = dtype(1.2)
    tau_p = dtype(0.7)
    box_velocity = dtype(0.2)

    for box in (dtype(5.0), np.eye(3, dtype=dtype) * dtype(5.0)):
      displacement, shift = space.periodic_general(box)
      energy_fn = energy.lennard_jones_pair(displacement)
      init_fn, _ = simulate.npt_csvr(
        energy_fn,
        shift,
        dt=dtype(1e-3),
        pressure=dtype(0.4),
        kT=temperature,
        tau_p=tau_p,
        tau_t=dtype(0.1),
      )
      state = init_fn(
        random.PRNGKey(0),
        position,
        box=box,
        mass=mass,
        momenta=momenta,
        box_velocity=box_velocity,
      )
      expected_box = np.eye(3, dtype=dtype) * box if np.ndim(box) == 0 else box
      expected_box_mass = dtype(3 * particle_count) * temperature * tau_p**2

      self.assertAllClose(state.momentum, momenta)
      self.assertAllClose(state.velocity, momenta / mass[:, None])
      self.assertAllClose(state.box, expected_box)
      self.assertAllClose(state.box_mass, expected_box_mass)
      self.assertAllClose(state.box_momentum, expected_box_mass * box_velocity)
      self.assertFalse(np.allclose(np.sum(state.momentum, axis=0), 0))

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_npt_csvr_requires_three_dimensions(self, dtype):
    box = np.eye(2, dtype=dtype) * dtype(5.0)
    _, shift = space.periodic_general(box)
    energy_fn = lambda position, **kwargs: np.sum(position**2)
    init_fn, _ = simulate.npt_csvr(
      energy_fn,
      shift,
      dt=dtype(1e-3),
      pressure=dtype(0.4),
      kT=dtype(1.0),
      tau_p=dtype(1.0),
      tau_t=dtype(0.1),
    )

    with self.assertRaisesRegex(ValueError, 'only three dimensions'):
      init_fn(random.PRNGKey(0), np.zeros((4, 2), dtype=dtype), box=box)

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_npt_langevin(self, dtype):
    particle_count = 64
    box = dtype((particle_count / 0.7) ** (1 / 3))
    grid = np.stack(
      np.meshgrid(*[np.arange(4, dtype=dtype)] * 3, indexing='ij'), axis=-1
    )
    position = (grid.reshape(-1, 3) + dtype(0.5)) / dtype(4)
    displacement, shift = space.periodic_general(box)
    energy_fn = energy.lennard_jones_pair(
      displacement,
      sigma=dtype(1.0),
      epsilon=dtype(1.0),
      r_onset=dtype(1.8),
      r_cutoff=dtype(2.0),
    )
    init_fn, apply_fn = simulate.npt_langevin(
      energy_fn,
      shift,
      dt=dtype(2e-3),
      pressure=dtype(0.4),
      kT=dtype(1.0),
      tau_p=dtype(1.0),
      gamma=dtype(5.0),
    )
    apply_fn = jit(apply_fn)
    state = init_fn(random.PRNGKey(0), position, box=box)
    self.assertFalse(np.allclose(np.sum(state.momentum, axis=0), 0))
    initial_box = state.box
    initial_conserved = state.conserved_quantity

    def step_fn(i, state_and_conserved):
      state, conserved = state_and_conserved
      state = apply_fn(state)
      return state, conserved.at[i].set(state.conserved_quantity)

    conserved = np.zeros((SHORT_DYNAMICS_STEPS,), dtype=dtype)
    state, conserved = lax.fori_loop(
      0, SHORT_DYNAMICS_STEPS, step_fn, (state, conserved)
    )

    kinetic = quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)
    volume = quantity.volume(3, state.box)
    pressure = (2 * kinetic - state.dUdV) / (3 * volume)
    expected_pressure = quantity.pressure(
      energy_fn, state.position, state.box, kinetic
    )
    expected_force = quantity.force(energy_fn)(state.position, box=state.box)
    expected_energy = energy.lennard_jones_pair(
      space.periodic_general(state.box)[0],
      sigma=dtype(1.0),
      epsilon=dtype(1.0),
      r_onset=dtype(1.8),
      r_cutoff=dtype(2.0),
    )(state.position)
    tol = 2e-4 if dtype is f32 else 1e-10

    self.assertEqual(state.position.dtype, dtype)
    self.assertEqual(state.box.dtype, dtype)
    self.assertFalse(np.allclose(state.box, initial_box))
    self.assertAllClose(
      state.potential_energy,
      expected_energy,
      rtol=tol,
      atol=tol,
    )
    self.assertAllClose(state.force, expected_force, rtol=tol, atol=tol)
    self.assertAllClose(pressure, expected_pressure, rtol=tol, atol=tol)
    self.assertAllClose(
      conserved,
      np.full_like(conserved, initial_conserved),
      rtol=2e-4,
      atol=2e-4,
    )
    for value in (
      state.position,
      state.momentum,
      state.force,
      state.potential_energy,
      state.dUdV,
      state.box,
      pressure,
    ):
      self.assertTrue(np.all(np.isfinite(value)))

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_npt_langevin_initialization(self, dtype):
    particle_count = 8
    position = (
      np.stack(
        np.meshgrid(*[np.arange(2, dtype=dtype)] * 3, indexing='ij'),
        axis=-1,
      ).reshape(-1, 3)
      + dtype(0.5)
    ) / dtype(2)
    mass = np.arange(1, particle_count + 1, dtype=dtype)
    momenta = np.arange(1, position.size + 1, dtype=dtype).reshape(
      position.shape
    ) / dtype(10)
    temperature = dtype(1.2)
    tau_p = dtype(0.7)
    box_velocity = dtype(0.2)

    for box in (dtype(5.0), np.eye(3, dtype=dtype) * dtype(5.0)):
      displacement, shift = space.periodic_general(box)
      energy_fn = energy.lennard_jones_pair(displacement)
      init_fn, _ = simulate.npt_langevin(
        energy_fn,
        shift,
        dt=dtype(1e-3),
        pressure=dtype(0.4),
        kT=temperature,
        tau_p=tau_p,
        gamma=dtype(5.0),
      )
      state = init_fn(
        random.PRNGKey(0),
        position,
        box=box,
        mass=mass,
        momenta=momenta,
        box_velocity=box_velocity,
      )
      expected_box = np.eye(3, dtype=dtype) * box if np.ndim(box) == 0 else box
      expected_box_mass = dtype(3 * particle_count) * temperature * tau_p**2

      self.assertAllClose(state.momentum, momenta)
      self.assertAllClose(state.velocity, momenta / mass[:, None])
      self.assertAllClose(state.box, expected_box)
      self.assertAllClose(state.box_mass, expected_box_mass)
      self.assertAllClose(state.box_momentum, expected_box_mass * box_velocity)
      self.assertFalse(np.allclose(np.sum(state.momentum, axis=0), 0))

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_npt_langevin_requires_three_dimensions(self, dtype):
    box = np.eye(2, dtype=dtype) * dtype(5.0)
    _, shift = space.periodic_general(box)
    energy_fn = lambda position, **kwargs: np.sum(position**2)
    init_fn, _ = simulate.npt_langevin(
      energy_fn,
      shift,
      dt=dtype(1e-3),
      pressure=dtype(0.4),
      kT=dtype(1.0),
      tau_p=dtype(1.0),
      gamma=dtype(5.0),
    )

    with self.assertRaisesRegex(ValueError, 'only three dimensions'):
      init_fn(random.PRNGKey(0), np.zeros((4, 2), dtype=dtype), box=box)

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_npt_nose_hoover_lammps(self, dtype):
    key = random.PRNGKey(0)

    box, pos, vel = test_util.load_lammps_npt_test_case(dtype)

    displacement, shift = space.periodic_general(box)
    dist_fun = space.metric(displacement)
    neighbor_fn, energy_fn = energy.stillinger_weber_neighbor_list(
      displacement, box
    )

    units = {
      'mass': 1,
      'distance': 1,
      'time': 98.22694788,
      'energy': 1,
      'velocity': 0.01018051,
      'force': 1.0,
      'torque ': 1,
      'temperature': 8.617330337217213e-05,
      'pressure': 6.241509125883258e-07,
    }

    fs = 1e-3 * units['time']
    ps = units['time']

    dt = fs
    write_every = 100
    T_init = 300 * units['temperature']
    P_init = 0.0 * units['pressure']
    Mass = 28.0855 * units['mass']
    key = random.PRNGKey(121)
    key, split = random.split(key)

    nbrs = neighbor_fn.allocate(pos, box=box, extra_capacity=8)
    init_fn, apply_fn = simulate.npt_nose_hoover(
      energy_fn, shift, dt=dt, pressure=P_init, kT=T_init
    )
    state = init_fn(key, pos, box=box, neighbor=nbrs)

    def step_fn(i, state_nbrs_buffers):
      state, nbrs, buffers = state_nbrs_buffers
      state = apply_fn(state, neighbor=nbrs)
      nbrs = nbrs.update(state.position)
      buffers['kT'] = (
        buffers['kT']
        .at[i]
        .set(quantity.temperature(momentum=state.momentum, mass=state.mass))
      )
      KE = quantity.kinetic_energy(momentum=state.momentum, mass=Mass)
      buffers['P'] = (
        buffers['P']
        .at[i]
        .set(
          quantity.pressure(
            energy_fn,
            state.position,
            box=box,
            kinetic_energy=KE,
            neighbor=nbrs,
          )
        )
      )
      buffers['H'] = (
        buffers['H']
        .at[i]
        .set(
          simulate.npt_nose_hoover_invariant(
            energy_fn, state, pressure=P_init, kT=T_init, neighbor=nbrs
          )
        )
      )
      return state, nbrs, buffers

    buffers = {
      'kT': np.zeros((DYNAMICS_STEPS,)),
      'P': np.zeros((DYNAMICS_STEPS,)),
      'H': np.zeros((DYNAMICS_STEPS,)),
    }

    state, nbrs, buffers = lax.fori_loop(
      0, DYNAMICS_STEPS, step_fn, (state, nbrs, buffers)
    )

    kT_tol = 1e-2
    P_tol = 2e-3 if dtype == np.float64 else 2e-3

    self.assertAllClose(
      np.mean(buffers['kT'][-DYNAMICS_STEPS // 2 :]),
      T_init,
      atol=kT_tol,
      rtol=kT_tol,
    )
    self.assertAllClose(
      np.mean(buffers['P'][-DYNAMICS_STEPS // 2 :]),
      P_init,
      atol=P_tol,
      rtol=P_tol,
    )
    H_tol = 2e-3
    self.assertAllClose(
      buffers['H'],
      np.ones((DYNAMICS_STEPS,), dtype=dtype) * buffers['H'][0],
      rtol=H_tol,
      atol=H_tol,
    )

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_init_functions_accept_explicit_momenta(self, dtype):
    key = random.PRNGKey(0)
    alt_key = random.PRNGKey(1)
    particle_count = 4
    spatial_dimension = 2

    R = np.arange(particle_count * spatial_dimension, dtype=dtype).reshape(
      (particle_count, spatial_dimension)
    )
    mass = np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype)
    momenta = np.arange(
      particle_count * spatial_dimension, dtype=dtype
    ).reshape((particle_count, spatial_dimension)) / dtype(10.0)

    _, free_shift = space.free()
    box = np.eye(spatial_dimension, dtype=dtype) * dtype(5.0)
    _, periodic_shift = space.periodic_general(box)

    free_energy = lambda positions, **kwargs: np.sum(positions**2)
    periodic_energy = lambda positions, box, **kwargs: np.sum(positions**2)

    thermostat_cases = [
      (
        'nve',
        simulate.nve(free_energy, free_shift, 1e-3)[0],
        {'kT': dtype(1.0)},
      ),
      (
        'nvt_nose_hoover',
        simulate.nvt_nose_hoover(free_energy, free_shift, 1e-3, dtype(1.0))[0],
        {},
      ),
      (
        'npt_nose_hoover',
        simulate.npt_nose_hoover(
          periodic_energy, periodic_shift, 1e-3, dtype(1.0), dtype(1.0)
        )[0],
        {'box': box},
      ),
      (
        'nvt_langevin',
        simulate.nvt_langevin(
          free_energy, free_shift, 1e-3, dtype(1.0), gamma=dtype(0.1)
        )[0],
        {},
      ),
      (
        'temp_rescale',
        simulate.temp_rescale(
          free_energy,
          free_shift,
          1e-3,
          dtype(1.0),
          window=dtype(0.2),
          fraction=dtype(0.5),
        )[0],
        {},
      ),
      (
        'temp_berendsen',
        simulate.temp_berendsen(
          free_energy, free_shift, 1e-3, dtype(1.0), tau=dtype(0.5)
        )[0],
        {},
      ),
      ('nvk', simulate.nvk(free_energy, free_shift, 1e-3, dtype(1.0))[0], {}),
      (
        'temp_csvr',
        simulate.temp_csvr(
          free_energy, free_shift, 1e-3, dtype(1.0), tau=dtype(0.5)
        )[0],
        {},
      ),
    ]

    for _, init_fn, extra_kwargs in thermostat_cases:
      state = init_fn(key, R, mass=mass, momenta=momenta, **extra_kwargs)
      alt_state = init_fn(
        alt_key, R, mass=mass, momenta=momenta, **extra_kwargs
      )
      self.assertAllClose(state.momentum, momenta)
      self.assertAllClose(state.velocity, momenta / mass[:, None])
      self.assertAllClose(alt_state.momentum, momenta)

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_init_functions_randomize_momenta_when_omitted(self, dtype):
    R = np.zeros((4, 2), dtype=dtype)
    mass = np.array([1.0, 2.0, 3.0, 4.0], dtype=dtype)
    _, shift = space.free()
    energy_fn = lambda positions, **kwargs: np.sum(positions**2)

    nve_init_fn, _ = simulate.nve(energy_fn, shift, 1e-3)
    nvt_langevin_init_fn, _ = simulate.nvt_langevin(
      energy_fn, shift, 1e-3, dtype(1.0), gamma=dtype(0.1)
    )

    nve_state = nve_init_fn(random.PRNGKey(0), R, kT=dtype(1.0), mass=mass)
    nve_alt_state = nve_init_fn(random.PRNGKey(1), R, kT=dtype(1.0), mass=mass)
    self.assertFalse(np.allclose(nve_state.momentum, nve_alt_state.momentum))

    langevin_state = nvt_langevin_init_fn(random.PRNGKey(0), R, mass=mass)
    langevin_alt_state = nvt_langevin_init_fn(random.PRNGKey(1), R, mass=mass)
    self.assertFalse(
      np.allclose(langevin_state.momentum, langevin_alt_state.momentum)
    )

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': '_dim={}_dtype={}'.format(dim, dtype.__name__),
        'spatial_dimension': dim,
        'dtype': dtype,
      }
      for dim in SPATIAL_DIMENSION
      for dtype in DTYPE
    )
  )
  def test_nvt_langevin(self, spatial_dimension, dtype):
    key = random.PRNGKey(0)

    for _ in range(STOCHASTIC_SAMPLES):
      key, R_key, R0_key, T_key, masses_key = random.split(key, 5)

      R = random.normal(
        R_key, (LANGEVIN_PARTICLE_COUNT, spatial_dimension), dtype=dtype
      )
      R0 = random.normal(
        R0_key, (LANGEVIN_PARTICLE_COUNT, spatial_dimension), dtype=dtype
      )
      _, shift = space.free()

      E = functools.partial(
        lambda R, R0, **kwargs: np.sum((R - R0) ** 2), R0=R0
      )

      T = random.uniform(T_key, (), minval=0.3, maxval=1.4, dtype=dtype)
      mass = random.uniform(
        masses_key,
        (LANGEVIN_PARTICLE_COUNT,),
        minval=0.1,
        maxval=10.0,
        dtype=dtype,
      )
      init_fn, apply_fn = simulate.nvt_langevin(
        E, shift, f32(1e-2), T, gamma=f32(0.3)
      )
      apply_fn = jit(apply_fn)

      state = init_fn(key, R, mass=mass, T_initial=dtype(1.0))

      T_list = []
      for step in range(LANGEVIN_DYNAMICS_STEPS):
        state = apply_fn(state)
        if step > 4000 and step % 100 == 0:
          T_list += [kT_fn(state.momentum, state.mass)]

      # TODO(schsam): It would be good to check Gaussinity of R and V in the
      # noninteracting case.
      T_emp = np.mean(np.array(T_list))
      assert np.abs(T_emp - T) < 0.1
      assert state.position.dtype == dtype

  def test_langevin_harmonic(self):
    alpha = 1.0
    E = lambda x: jnp.sum(0.5 * alpha * x**2)
    displacement, shift = space.free()

    N = 200000
    steps = 1000
    kT = 0.25
    dt = 1e-4
    gamma = 3
    mass = 3.0
    tol = 1e-3

    X = jnp.ones((N, 1, 1))
    key = random.split(random.PRNGKey(0), N)

    init_fn, step_fn = simulate.nvt_langevin(E, shift, dt, kT, gamma, False)
    step_fn = jit(vmap(step_fn))

    state = vmap(init_fn, (0, 0, None))(key, X, mass)
    p0 = state.momentum

    for i in range(steps):
      state = step_fn(state)

    # Compare mean position and momentum autocorrelation with theoretical
    # prediction.

    d = jnp.sqrt(gamma**2 / 4 - alpha / mass)

    beta_1 = gamma / 2 + d
    beta_2 = gamma / 2 - d
    A = -beta_2 / (beta_1 - beta_2)
    B = beta_1 / (beta_1 - beta_2)
    exp1 = lambda t: jnp.exp(-beta_1 * t)
    exp2 = lambda t: jnp.exp(-beta_2 * t)
    Z = kT / (2 * d * mass)

    pos_fn = lambda t: A * exp1(t) + B * exp2(t)
    mom_fn = lambda t: Z * (-beta_2 * exp2(t) + beta_1 * exp1(t)) * mass**2

    t = steps * dt
    self.assertAllClose(jnp.mean(state.position), pos_fn(t), rtol=tol, atol=tol)
    self.assertAllClose(
      jnp.mean(state.momentum * p0), mom_fn(t), rtol=tol, atol=tol
    )

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': '_dim={}_dtype={}'.format(dim, dtype.__name__),
        'spatial_dimension': dim,
        'dtype': dtype,
      }
      for dim in SPATIAL_DIMENSION
      for dtype in DTYPE
    )
  )
  def test_brownian(self, spatial_dimension, dtype):
    key = random.PRNGKey(0)
    key, T_split, mass_split = random.split(key, 3)

    _, shift = space.free()
    energy_fn = lambda R, **kwargs: f32(0)

    R = np.zeros((BROWNIAN_PARTICLE_COUNT, spatial_dimension), dtype=dtype)
    mass = random.uniform(mass_split, (), minval=0.1, maxval=10.0, dtype=dtype)
    T = random.uniform(T_split, (), minval=0.3, maxval=1.4, dtype=dtype)

    dt = f32(1e-2)
    gamma = f32(0.1)

    init_fn, apply_fn = simulate.brownian(energy_fn, shift, dt, T, gamma=gamma)
    apply_fn = jit(apply_fn)

    state = init_fn(key, R, mass, kT=T)

    sim_t = f32(BROWNIAN_DYNAMICS_STEPS * dt)
    for _ in range(BROWNIAN_DYNAMICS_STEPS):
      state = apply_fn(state)

    msd = np.var(state.position)
    th_msd = dtype(2 * T / (mass * gamma) * sim_t)
    assert np.abs(msd - th_msd) / msd < 1e-2
    assert state.position.dtype == dtype

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dtype={dtype.__name__}',
        'dtype': dtype,
      }
      for dtype in DTYPE
    )
  )
  def test_swap_mc_jammed(self, dtype):
    key = random.PRNGKey(0)

    state = test_util.load_jammed_state('simulation_test_state.npy', dtype)
    space_fn = space.periodic(state.box[0, 0])
    displacement_fn, shift_fn = space_fn

    sigma = np.diag(state.sigma)[state.species]

    energy_fn = lambda dr, sigma: energy.soft_sphere(dr, sigma=sigma)
    neighbor_fn = partition.neighbor_list(
      displacement_fn, state.box[0, 0], np.max(sigma) + 0.1, dr_threshold=0.5
    )

    kT = 1e-2
    t_md = 0.1
    N_swap = 10
    init_fn, apply_fn = simulate.hybrid_swap_mc(
      space_fn, energy_fn, neighbor_fn, 1e-3, kT, t_md, N_swap
    )
    state = init_fn(key, state.real_position, sigma)

    Ts = np.zeros((DYNAMICS_STEPS,))

    def step_fn(i, state_and_temp):
      state, temp = state_and_temp
      state = apply_fn(state)
      temp = temp.at[i].set(kT_fn(state.md.momentum, 1.0))
      return state, temp

    state, Ts = lax.fori_loop(0, DYNAMICS_STEPS, step_fn, (state, Ts))

    tol = 5e-4
    self.assertAllClose(
      Ts[10:], kT * np.ones((DYNAMICS_STEPS - 10)), rtol=5e-1, atol=5e-3
    )
    self.assertAllClose(np.mean(Ts[10:]), kT, rtol=tol, atol=tol)
    self.assertTrue(not np.all(state.sigma == sigma))

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': f'_dim={dim}_dtype={dtype.__name__}',
        'spatial_dimension': dim,
        'dtype': dtype,
      }
      for dim in SPATIAL_DIMENSION
      for dtype in DTYPE
    )
  )
  def test_nvk_ensemble(self, spatial_dimension, dtype):
    key = random.PRNGKey(0)

    box_size = quantity.box_size_at_number_density(
      PARTICLE_COUNT, f32(1.2), spatial_dimension
    )
    displacement_fn, shift_fn = space.periodic(box_size)

    bonds_i = np.arange(PARTICLE_COUNT)
    bonds_j = np.roll(bonds_i, 1)
    bonds = np.stack([bonds_i, bonds_j])

    E = energy.simple_spring_bond(displacement_fn, bonds)

    invariant = ke_fn

    for _ in range(STOCHASTIC_SAMPLES):
      key, pos_key, vel_key, T_key, masses_key = random.split(key, 5)

      R = box_size * random.uniform(
        pos_key, (PARTICLE_COUNT, spatial_dimension), dtype=dtype
      )
      T = random.uniform(T_key, (), minval=0.3, maxval=1.4, dtype=dtype)
      mass = 1 + random.uniform(masses_key, (PARTICLE_COUNT,), dtype=dtype)
      init_fn, apply_fn = simulate.nvk(E, shift_fn, 1e-3, T)
      apply_fn = jit(apply_fn)

      state = init_fn(vel_key, R, mass=mass)

      initial = invariant(state.momentum, state.mass)

      for _ in range(DYNAMICS_STEPS):
        state = apply_fn(state)

      tol = 5e-4 if dtype is f32 else 1e-6
      self.assertAllClose(
        invariant(state.momentum, state.mass), initial, rtol=tol
      )
      self.assertEqual(state.position.dtype, dtype)

  @parameterized.named_parameters(
    test_util.cases_from_list(
      {
        'testcase_name': '_dim={}_dtype={}'.format(dim, dtype.__name__),
        'spatial_dimension': dim,
        'dtype': dtype,
      }
      for dim in SPATIAL_DIMENSION
      for dtype in DTYPE
    )
  )
  def test_temp_csvr(self, spatial_dimension, dtype):
    key = random.PRNGKey(0)

    for _ in range(STOCHASTIC_SAMPLES):
      key, R_key, R0_key, T_key, masses_key = random.split(key, 5)

      R = random.normal(
        R_key, (LANGEVIN_PARTICLE_COUNT, spatial_dimension), dtype=dtype
      )
      R0 = random.normal(
        R0_key, (LANGEVIN_PARTICLE_COUNT, spatial_dimension), dtype=dtype
      )
      _, shift = space.free()

      E = functools.partial(
        lambda R, R0, **kwargs: np.sum((R - R0) ** 2), R0=R0
      )

      T = random.uniform(T_key, (), minval=0.3, maxval=1.4, dtype=dtype)
      mass = random.uniform(
        masses_key,
        (LANGEVIN_PARTICLE_COUNT,),
        minval=0.1,
        maxval=10.0,
        dtype=dtype,
      )
      init_fn, apply_fn = simulate.temp_csvr(
        E, shift, f32(1e-2), T, tau=100 * f32(1e-2)
      )
      apply_fn = jit(apply_fn)

      state = init_fn(key, R, mass=mass, T_initial=dtype(1.0))

      T_list = []
      for step in range(LANGEVIN_DYNAMICS_STEPS):
        state = apply_fn(state)
        if step > 4000 and step % 100 == 0:
          T_list += [kT_fn(state.momentum, state.mass)]

      T_emp = np.mean(np.array(T_list))
      assert np.abs(T_emp - T) < 0.1
      assert state.position.dtype == dtype

  @parameterized.product(
    thermostat=['temp_csvr', 'temp_berendsen', 'temp_rescale'],
    fixed=[False, True],
    forces=[False, True],
    dtype=DTYPE,
  )
  def test_temp_zero_kinetic_energy(self, thermostat, fixed, forces, dtype):
    """JIT skips zero-energy rescaling but still allows forces to create motion."""
    R = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=dtype)
    mass = np.array([1.0, 2.0], dtype=dtype)
    E = lambda R, **kwargs: forces * np.sum((R - np.mean(R, axis=0)) ** 2)
    kwargs = (
      {'window': 0.1, 'fraction': 0.5}
      if thermostat == 'temp_rescale'
      else {'tau': 0.1}
    )
    init, step = getattr(simulate, thermostat)(
      E, space.free()[1], 0.01, 1.0, fix_center_of_mass=fixed, **kwargs
    )
    momenta = mass[:, None] * np.ones_like(R) if fixed else np.zeros_like(R)
    state = init(random.PRNGKey(0), R, mass=mass, momenta=momenta)
    self.assertEqual(simulate.kinetic_energy(state), 0)
    after = jit(step)(state)
    self.assertTrue(np.all(np.isfinite(after.momentum)))
    if thermostat == 'temp_csvr':
      self.assertAllClose(after.rng, state.rng, atol=0, rtol=0)
    if forces:
      self.assertGreater(simulate.kinetic_energy(after), 0)
      resumed = jit(step)(after)
      self.assertTrue(np.all(np.isfinite(resumed.momentum)))
      if thermostat == 'temp_csvr':
        self.assertFalse(np.array_equal(resumed.rng, after.rng))
    else:
      self.assertAllClose(after.momentum, state.momentum, atol=0, rtol=0)
      self.assertAllClose(after.position, state.position, atol=0, rtol=0)

  @parameterized.product(shape=[(1, 1), (3, 2), (3, 3)], dtype=DTYPE)
  def test_temp_csvr_one_step_distribution(self, shape, dtype):
    """Independent CSVR noise must give the exact one-step kinetic moments."""
    R = np.zeros(shape, dtype=dtype)
    E = lambda R, **kwargs: np.sum(R * 0)
    init_fn, step_fn = simulate.temp_csvr(E, space.free()[1], 1.0, 1.0, 1.0)
    state = init_fn(random.PRNGKey(0), R, momenta=np.ones_like(R))

    def sample(key):
      result = step_fn(state.set(rng=key))
      return result.momentum, simulate.kinetic_energy(result)

    momentum, kinetic = jit(vmap(sample))(
      random.split(random.PRNGKey(1), 20000)
    )
    self.assertTrue(np.all(np.isfinite(momentum)))
    self.assertAllClose(
      np.mean(kinetic), R.size / 2, rtol=0.025, check_dtypes=False
    )
    self.assertAllClose(
      np.var(kinetic),
      R.size / 2 * (1 - np.exp(-2.0)),
      rtol=0.05,
      check_dtypes=False,
    )


class CenterOfMassTest(test_util.JAXMDTestCase):
  def test_constraint_only_changes_momentum(self):
    """The COM constraint leaves positions and even nonzero net forces alone."""
    state = simulate.NVEState(
      position=np.arange(6.0).reshape(3, 2),
      momentum=np.arange(6.0).reshape(3, 2) + 1,
      force=np.ones((3, 2)),
      mass=np.arange(1.0, 4.0)[:, None],
      fix_center_of_mass=True,
    )
    constrained = simulate.constrain_center_of_mass(state)
    self.assertAllClose(constrained.position, state.position, atol=0, rtol=0)
    self.assertAllClose(constrained.force, state.force, atol=0, rtol=0)
    self.assertAllClose(np.sum(constrained.momentum, axis=0), np.zeros(2))
    self.assertAllClose(
      constrained.velocity[1:] - constrained.velocity[:-1],
      state.velocity[1:] - state.velocity[:-1],
    )

  @parameterized.parameters(
    'nve',
    'nvt_langevin',
    'temp_csvr',
    'npt_csvr',
    'npt_nose_hoover',
    'npt_nose_hoover_flex',
  )
  def test_wrapped_neighbor_list(self, integrator):
    """A close pair across the periodic boundary must survive COM initialization."""
    npt = integrator.startswith('npt')
    fractional = integrator in ('npt_csvr', 'npt_nose_hoover_flex')
    R = np.array([[9.99, 1.0, 1.0], [0.98, 1.0, 1.0], [4.03, 4.0, 4.0]])
    if fractional:
      R /= 10
    displacement, shift = space.periodic_general(
      10.0, fractional_coordinates=fractional
    )
    pair = energy.soft_sphere_pair(displacement, sigma=1.0)
    neighbor_fn, E = energy.soft_sphere_neighbor_list(
      displacement,
      10.0,
      sigma=1.0,
      dr_threshold=0,
      fractional_coordinates=fractional,
      disable_cell_list=npt and not fractional,
    )
    neighbor = neighbor_fn.allocate(R)
    kwargs: dict[str, Any] = dict(dt=0.001, fix_center_of_mass=True)
    if integrator != 'nve':
      kwargs['kT'] = 1.0
    if integrator == 'temp_csvr':
      kwargs['tau'] = 0.1
    if npt:
      kwargs['pressure'] = 0.1
    if integrator == 'npt_csvr':
      kwargs.update(tau_p=1.0, tau_t=0.1)
    # Bind the initial list so force inference need not trace its metadata.
    energy_fn = lambda R, neighbor=neighbor, **kw: E(R, neighbor=neighbor, **kw)
    init, step = getattr(simulate, integrator)(energy_fn, shift, **kwargs)
    state = init(
      random.PRNGKey(9),
      R,
      mass=np.arange(1.0, 4.0),
      **({'box': 10.0} if npt else {'kT': 1.0}),
    )
    self.assertAllClose(state.position, R, atol=0, rtol=0)
    self.assertAllClose(state.force, -grad(E)(R, neighbor=neighbor), atol=1e-12)
    self.assertGreater(pair(R), 0)

    @jit
    def advance(state, neighbor):
      kwargs = {'box': state.box} if npt else {}
      neighbor = neighbor.update(state.position, **kwargs)
      state = step(state, neighbor=neighbor)
      kwargs = {'box': state.box} if npt else {}
      neighbor = neighbor.update(state.position, **kwargs)
      return state, neighbor

    for _ in range(10):
      state, neighbor = advance(state, neighbor)
      kwargs = {'box': state.box} if npt else {}
      self.assertFalse(neighbor.did_buffer_overflow)
      self.assertFalse(neighbor.malformed_box)
      self.assertAllClose(
        E(state.position, neighbor=neighbor, **kwargs),
        pair(state.position, **kwargs),
        atol=1e-12,
      )
      self.assertAllClose(
        -grad(E)(state.position, neighbor=neighbor, **kwargs),
        -grad(pair)(state.position, **kwargs),
        atol=1e-12,
      )

  @parameterized.product(
    integrator=[
      'nve',
      'nvt_nose_hoover',
      'nvt_langevin',
      'temp_csvr',
      'temp_berendsen',
      'temp_rescale',
      'nvk',
    ],
    dim=[2, 3],
    dtype=DTYPE,
    supplied=[False, True],
  )
  def test_constraint(self, integrator, dim, dtype, supplied):
    """Momentum-based integrators keep COM fixed for unequal masses."""
    R = np.arange(4 * dim, dtype=dtype).reshape(4, dim) / 10
    mass = np.arange(1, 5, dtype=dtype)
    E = lambda R, **kw: np.sum((R - np.mean(R, axis=0)) ** 2) / 10
    kwargs: dict[str, Any] = dict(dt=0.001, fix_center_of_mass=True)
    if integrator != 'nve':
      kwargs['kT'] = 1.0
    if integrator in ('temp_csvr', 'temp_berendsen'):
      kwargs['tau'] = 0.1
    if integrator == 'temp_rescale':
      kwargs.update(window=0.1, fraction=0.5)
    init, step = getattr(simulate, integrator)(E, space.free()[1], **kwargs)
    kwargs = {'kT': 1.0} if integrator == 'nve' else {}
    if supplied:
      kwargs['momenta'] = R + 1
    state = init(random.PRNGKey(1), R, mass=mass, **kwargs)
    self.assertAllClose(state.position, R, atol=0, rtol=0)
    initial_center = np.sum(mass[:, None] * R, axis=0) / np.sum(mass)

    def advance(state, _):
      state = step(state)
      center = np.sum(state.mass * state.position, axis=0) / np.sum(state.mass)
      total_p = np.sum(state.momentum, axis=0)
      return state, (center, total_p)

    state, (centers, momenta) = jit(
      lambda s: lax.scan(advance, s, None, length=100)
    )(state)
    tol = 2e-5 if dtype == f32 else 1e-12
    self.assertAllClose(
      centers, np.broadcast_to(initial_center, centers.shape), atol=tol
    )
    self.assertAllClose(momenta, np.zeros_like(momenta), atol=tol)
    self.assertEqual(state.position.dtype, dtype)
    self.assertAllClose(
      simulate.temperature(state),
      2 * simulate.kinetic_energy(state) / (3 * dim),
    )
    self.assertEqual(state.momentum.dtype, dtype)

  @parameterized.product(
    source=['initialization', 'langevin', 'csvr'], dim=[2, 3]
  )
  def test_maxwell_distribution(self, source, dim):
    """Check the constrained Maxwell covariance and chi-squared kinetic energy."""
    R = np.zeros((4, dim))
    mass = np.arange(1, 5, dtype=R.dtype)
    E = lambda R, **kw: np.sum(R * 0)
    if source == 'csvr':
      init, step = simulate.temp_csvr(
        E, space.free()[1], 10.0, 1.0, 0.1, fix_center_of_mass=True
      )
    else:
      init, step = simulate.nvt_langevin(
        E, space.free()[1], 10.0, 1.0, gamma=10.0, fix_center_of_mass=True
      )

    def sample(key):
      state = init(key, R, mass=mass)
      if source != 'initialization':
        state = step(state)
      return state.momentum, simulate.kinetic_energy(state)

    momentum, kinetic = jit(vmap(sample))(
      random.split(random.PRNGKey(2), 20000)
    )
    dof = 3 * dim
    self.assertAllClose(np.mean(kinetic), dof / 2, rtol=0.025)
    self.assertAllClose(np.var(kinetic), dof / 2, rtol=0.04)
    expected = np.diag(mass) - mass[:, None] * mass[None, :] / np.sum(mass)
    self.assertAllClose(
      np.cov(momentum[:, :, 0].T), expected, atol=0.07, rtol=0.04
    )

  @parameterized.product(integrator=['csvr', 'nhc', 'flex'], dtype=DTYPE)
  def test_npt_invariant(self, integrator, dtype):
    """NPT preserves COM momentum while allowing the usual affine box dilation."""
    R = np.array(
      [[0, 0, 0], [1.3, 0, 0], [0, 1.3, 0], [0, 0, 1.3]], dtype=dtype
    )
    box = dtype(5.0)
    fractional = integrator in ('csvr', 'flex')
    displacement, shift = space.periodic_general(
      box, fractional_coordinates=fractional, wrapped=False
    )
    E = energy.lennard_jones_pair(displacement, r_onset=1.8, r_cutoff=2.0)
    if fractional:
      R /= box
    if integrator == 'csvr':
      init, step = simulate.npt_csvr(
        E,
        shift,
        dtype(0.0002),
        0.4,
        1.0,
        1.0,
        float('inf'),
        fix_center_of_mass=True,
      )
      invariant = lambda s: s.conserved_quantity
    else:
      simulator, invariant_fn = {
        'nhc': (simulate.npt_nose_hoover, simulate.npt_nose_hoover_invariant),
        'flex': (
          simulate.npt_nose_hoover_flex,
          simulate.npt_nose_hoover_flex_invariant,
        ),
      }[integrator]
      init, step = simulator(
        E,
        shift,
        dtype(0.0002),
        0.4,
        1.0,
        thermostat_kwargs={'tau': 0.1},
        barostat_kwargs={'tau': 1.0},
        fix_center_of_mass=True,
      )
      invariant = lambda s: invariant_fn(E, s, 0.4, 1.0)
    state = init(
      random.PRNGKey(4),
      R,
      box=np.eye(3, dtype=dtype) * box,
      mass=np.arange(1, 5, dtype=dtype),
    )
    self.assertAllClose(state.position, R, atol=0, rtol=0)
    initial_center = np.sum(state.mass * R, axis=0) / np.sum(state.mass)
    initial = invariant(state)

    def advance(state, _):
      state = step(state)
      center = np.sum(state.mass * state.position, axis=0) / np.sum(state.mass)
      if not fractional:
        center /= (quantity.volume(3, state.box) / box**3) ** (1 / 3)
      return state, (invariant(state), center, np.sum(state.momentum, axis=0))

    state, (invariants, centers, momenta) = jit(
      lambda s: lax.scan(advance, s, None, length=1000)
    )(state)
    tol = 0.002 if dtype == f32 else 0.0001
    self.assertAllClose(
      invariants, np.full_like(invariants, initial), atol=tol, rtol=0
    )
    self.assertAllClose(
      centers, np.broadcast_to(initial_center, centers.shape), atol=tol, rtol=0
    )
    self.assertAllClose(momenta, np.zeros_like(momenta), atol=tol, rtol=0)
    self.assertTrue(np.all(np.isfinite(invariants)))

  @parameterized.parameters('csvr', 'nhc', 'flex')
  def test_npt_ideal_gas(self, integrator):
    """For N=4, standard NPT gives p(V) proportional to V**4 * exp(-V)."""
    R = np.zeros((4, 3))
    E = lambda R, **kw: np.sum(R * 0)
    _, shift = space.periodic_general(
      5 ** (1 / 3),
      fractional_coordinates=integrator in ('csvr', 'flex'),
      wrapped=False,
    )
    if integrator == 'csvr':
      init, step = simulate.npt_csvr(
        E, shift, 0.004, 1.0, 1.0, 0.5, 0.1, fix_center_of_mass=True
      )
    else:
      simulator = {
        'nhc': simulate.npt_nose_hoover,
        'flex': partial(simulate.npt_nose_hoover_flex, coupling='isotropic'),
      }[integrator]
      init, step = simulator(
        E,
        shift,
        0.004,
        1.0,
        1.0,
        barostat_kwargs={'tau': 0.5},
        thermostat_kwargs={'tau': 0.1},
        fix_center_of_mass=True,
      )
    states = jit(
      vmap(lambda k: init(k, R, box=5 ** (1 / 3), mass=np.arange(1.0, 5.0)))
    )(random.split(random.PRNGKey(5), 32))
    step = vmap(step)
    states = jit(lambda s: lax.fori_loop(0, 5000, lambda i, s: step(s), s))(
      states
    )

    def sample(states, _):
      states = lax.fori_loop(0, 20, lambda i, s: step(s), states)
      volume = vmap(lambda s: quantity.volume(3, s.box))(states)
      return states, (volume, vmap(simulate.kinetic_energy)(states))

    _, (volumes, kinetic) = jit(
      lambda s: lax.scan(sample, s, None, length=1500)
    )(states)
    # Independent trajectories, rather than correlated frames, set the errors.
    for samples, expected_mean, expected_var in (
      (volumes, 5.0, 5.0),
      (kinetic, 4.5, 4.5),
    ):
      means = onp.mean(samples, axis=0)
      variances = onp.var(samples, axis=0)
      for estimates, expected in (
        (means, expected_mean),
        (variances, expected_var),
      ):
        error = onp.std(estimates, ddof=1) / onp.sqrt(len(estimates))
        self.assertLess(abs(onp.mean(estimates) - expected), 6 * error + 0.02)
    # Restore the eliminated COM's mean kinetic pressure, kT / V.
    pressure_means = onp.mean((2 * kinetic / 3 + 1) / volumes, axis=0)
    error = onp.std(pressure_means, ddof=1) / onp.sqrt(len(pressure_means))
    self.assertLess(abs(onp.mean(pressure_means) - 1), 6 * error + 0.01)

  def test_nonuniform_langevin_friction_is_rejected(self):
    E = lambda R, **kw: np.sum(R * 0)
    init, step = simulate.nvt_langevin(
      E,
      space.free()[1],
      0.01,
      1.0,
      gamma=np.ones((4, 1)),
      fix_center_of_mass=True,
    )
    state = init(random.PRNGKey(0), np.zeros((4, 3)))
    with self.assertRaisesRegex(ValueError, 'scalar translational friction'):
      step(state)

  @parameterized.parameters('nve', 'nvt_nose_hoover', 'temp_csvr')
  def test_multiple_arrays_share_one_constraint(self, integrator):
    """Species represented by separate arrays must share one global COM."""
    R = {'a': np.array([[1.0, 2.0]]), 'b': np.array([[3.0, 4.0], [5.0, 6.0]])}
    mass = {'a': np.array([1.0]), 'b': np.array([2.0, 3.0])}
    E = lambda R, **kw: np.sum(R['a'] * 0) + np.sum(R['b'] * 0)
    kwargs = dict(dt=0.001, fix_center_of_mass=True)
    if integrator != 'nve':
      kwargs['kT'] = 1.0
    if integrator == 'temp_csvr':
      kwargs['tau'] = 0.1
    init, step = getattr(simulate, integrator)(E, space.free()[1], **kwargs)
    state = init(
      random.PRNGKey(8),
      R,
      mass=mass,
      **({'kT': 1.0} if integrator == 'nve' else {}),
    )
    state = jit(step)(state)
    total_p = np.sum(state.momentum['a'], axis=0) + np.sum(
      state.momentum['b'], axis=0
    )
    self.assertAllClose(total_p, np.zeros(2), atol=1e-6)
    self.assertFalse(np.allclose(state.momentum['a'], 0))
    self.assertEqual(quantity.count_dof(R, True), 4)
    self.assertAllClose(
      simulate.temperature(state), simulate.kinetic_energy(state) / 2
    )

  def test_single_particle_constraint_is_rejected(self):
    init, _ = simulate.nve(
      lambda R, **kw: np.sum(R * 0), space.free()[1], fix_center_of_mass=True
    )
    with self.assertRaisesRegex(ValueError, 'internal degree of freedom'):
      init(random.PRNGKey(0), np.zeros((1, 3)), kT=1.0)


if __name__ == '__main__':
  absltest.main()
