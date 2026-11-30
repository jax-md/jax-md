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

"""Code to simulate systems in various statistical ensembles.

This file contains a number of different methods that can be used to
simulate systems in a variety of ensembles.

In general, simulation code follows the same overall structure as optimizers
in JAX. Simulations are tuples of two functions:

  init_fn:
    Function that initializes the  state of a system. Should take
    positions as an ndarray of shape `[n, output_dimension]`. Returns a state
    which will be a namedtuple.
  apply_fn:
    Function that takes a state and produces a new state after one
    step of optimization.

One question that we need to think about is whether the simulations should
also return a function that computes the invariant for that ensemble. This
can be used for testing purposes, but is not often used otherwise.
"""

from collections import namedtuple

from dataclasses import replace
from typing import (
  Any,
  Callable,
  Dict,
  Generic,
  ParamSpec,
  Tuple,
  TypeVar,
  Union,
  cast,
)

import functools

from jax import grad, value_and_grad
from jax import jit
from jax import random
import jax.numpy as jnp
from jax import lax
from jax.tree_util import tree_map, tree_reduce, tree_flatten, tree_unflatten

from jax_md import quantity
from jax_md import util
from jax_md import space
from jax_md import dataclasses
from jax_md import partition
from jax_md import smap

static_cast = util.static_cast


# Types


Array = util.Array
ArrayLike = util.ArrayLike
f32 = util.f32
f64 = util.f64

Box = space.Box

ShiftFn = space.ShiftFn

T = TypeVar('T', bound=util.PyTree)
DispatchArgs = ParamSpec('DispatchArgs')
DispatchOut = TypeVar('DispatchOut')
InitFn = Callable[..., T]
ApplyFn = Callable[..., T]
Simulator = Tuple[InitFn[T], ApplyFn[T]]


"""Dispatch By State Code.

JAX MD allows for simulations to be extensible using a dispatch strategy where
functions are dispatched to specific cases based on the type of state provided.
In particular, we make decisions about which function to call based on the type
of the position argument. For those familiar with C / C++, our dispatch code is
essentially function overloading based on the type of the positions.

If you are interested in setting up a simulation using a different type of
system you can do so in a relatively light weight manner by introducing a new
type for storing the state that is compatible with the JAX PyTree system
(we usually choose a dataclass) and then overriding the functions below.

These extensions allow a range of simulations to be run by just changing the
type of the position argument. There are essentially two types of functions to
be overloaded. Functions that compute physical quantities, such as the kinetic
energy, and functions that evolve a state according to the Suzuki-Trotter
decomposition. Specifically, one might want to override the position step,
momentum step for deterministic and stochastic simulations or the
`stochastic_step` for stochastic simulations (e.g Langevin).
"""


class dispatch_by_state(Generic[DispatchArgs, DispatchOut]):
  """Wrap a function and dispatch based on the type of positions."""

  def __init__(self, fn: Callable[DispatchArgs, DispatchOut]):
    self._fn = fn
    self._registry = {}
    functools.update_wrapper(self, fn)

  def __call__(
    self, *args: DispatchArgs.args, **kwargs: DispatchArgs.kwargs
  ) -> DispatchOut:
    state: Any = args[0] if args else kwargs['state']
    if type(state.position) in self._registry:
      return self._registry[type(state.position)](*args, **kwargs)
    return self._fn(*args, **kwargs)

  def register(self, oftype: type) -> Callable[[Callable], None]:
    def register_fn(fn: Callable) -> None:
      self._registry[oftype] = fn

    return register_fn


@dispatch_by_state
def canonicalize_mass(state: T) -> T:
  """Reshape mass vector for broadcasting with positions."""

  def canonicalize_fn(mass: Array | float) -> Array | float:
    if isinstance(mass, (int, float)):
      return mass
    if mass.ndim == 2 and mass.shape[1] == 1:
      return mass
    elif mass.ndim == 1:
      return jnp.reshape(mass, (mass.shape[0], 1))
    elif mass.ndim == 0:
      return mass
    msg = (
      'Expected mass to be either a floating point number or a one-dimensional'
      'ndarray. Found {}.'.format(mass)
    )
    raise ValueError(msg)

  return state.set(mass=tree_map(canonicalize_fn, state.mass))


def project_momentum(momentum: Array, mass: Array | float) -> Array:
  """Subtract the mass-weighted share of total momentum from each particle."""
  total_momentum = tree_reduce(
    lambda a, b: a + b, tree_map(lambda p: jnp.sum(p, axis=0), momentum)
  )
  masses = tree_map(
    lambda p, m: jnp.sum(jnp.broadcast_to(m, p.shape[:-1] + (1,))),
    momentum,
    mass,
  )
  v_cm = total_momentum / tree_reduce(lambda a, b: a + b, masses)
  return tree_map(lambda p, m: p - m * v_cm, momentum, mass)


@dispatch_by_state
def constrain_center_of_mass(state: T) -> T:
  """Remove COM momentum without changing positions or cached forces."""
  if not getattr(state, 'fix_center_of_mass', False):
    return state
  if quantity.count_dof(state.position, True) <= 0:
    raise ValueError(
      'Fixed COM requires at least one internal degree of freedom.'
    )
  return state.set(momentum=project_momentum(state.momentum, state.mass))


@dispatch_by_state
def initialize_momenta(state: T, key: Array, kT: ArrayLike) -> T:
  """Initialize momenta with the Maxwell-Boltzmann distribution."""
  R, mass = state.position, state.mass

  R, treedef = tree_flatten(R)
  mass, _ = tree_flatten(mass)
  keys = random.split(key, len(R))

  def initialize_fn(k: Array, r: Array, m: Array | float) -> Array:
    p = jnp.sqrt(m * kT) * random.normal(k, r.shape, dtype=r.dtype)
    # If simulating more than one particle, center the momentum.
    if r.shape[0] > 1 and not getattr(state, 'fix_center_of_mass', False):
      p = p - jnp.mean(p, axis=0, keepdims=True)
    return p

  P = [initialize_fn(k, r, m) for k, r, m in zip(keys, R, mass)]

  return state.set(momentum=tree_unflatten(treedef, P))


def canonicalize_momenta(state: T, momenta: Array | None) -> T:
  if momenta is None:
    return state
  return state.set(momentum=momenta)


@dispatch_by_state
def momentum_step(state: T, dt: float | Array) -> T:
  """Apply a single step of the time evolution operator for momenta."""
  assert hasattr(state, 'momentum')
  new_momentum = tree_map(lambda p, f: p + dt * f, state.momentum, state.force)
  return constrain_center_of_mass(state.set(momentum=new_momentum))


@dispatch_by_state
def position_step(
  state: T, shift_fn: Callable, dt: float | Array, **kwargs
) -> T:
  """Apply a single step of the time evolution operator for positions."""
  if isinstance(shift_fn, Callable):
    shift_fn = tree_map(lambda r: shift_fn, state.position)
  new_position = tree_map(
    lambda s_fn, r, p, m: s_fn(r, dt * p / m, **kwargs),
    shift_fn,
    state.position,
    state.momentum,
    state.mass,
  )
  return state.set(position=new_position)


@dispatch_by_state
def kinetic_energy(state: T) -> Array | float:
  """Compute the kinetic energy of a state."""
  return quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)


@dispatch_by_state
def temperature(state: T) -> Array | float:
  """Compute the temperature of a state."""
  return quantity.temperature(
    momentum=state.momentum,
    mass=state.mass,
    fix_center_of_mass=getattr(state, 'fix_center_of_mass', False),
  )


"""Deterministic Simulations

JAX MD includes integrators for deterministic simulations of the NVE, NVT, and
NPT ensembles. For a qualitative description of statistical physics ensembles
see the wikipedia article here:
en.wikipedia.org/wiki/Statistical_ensemble_(mathematical_physics)

Integrators are based direct translation method outlined in the paper,

"A Liouville-operator derived measure-preserving integrator for molecular
dynamics simulations in the isothermal–isobaric ensemble"

M. E. Tuckerman, J. Alejandre, R. López-Rendón, A. L Jochim, and G. J. Martyna
J. Phys. A: Math. Gen. 39 5629 (2006)

As such, we define several primitives that are generically useful in describing
simulations of this type. Namely, the velocity-Verlet integration step that is
used in the NVE and NVT simulations. We also define a general Nose-Hoover chain
primitive that is used to couple components of the system to a chain that
regulates the temperature. These primitives can be combined to construct more
interesting simulations that involve e.g. temperature gradients.
"""


def velocity_verlet(
  force_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  state: T,
  **kwargs,
) -> T:
  """Apply a single step of velocity Verlet integration to a state."""
  dt = f32(dt)
  dt_2 = f32(dt / 2)

  state = momentum_step(state, dt_2)
  state = position_step(state, shift_fn, dt, **kwargs)
  state = state.set(force=force_fn(state.position, **kwargs))
  state = momentum_step(state, dt_2)

  return state


# Constant Energy Simulations


@dataclasses.dataclass
class NVEState:
  """A struct containing the state of an NVE simulation.

  This tuple stores the state of a simulation that samples from the
  microcanonical ensemble in which the (N)umber of particles, the (V)olume, and
  the (E)nergy of the system are held fixed.

  Attributes:
    position: An ndarray of shape `[n, spatial_dimension]` storing the position
      of particles.
    momentum: An ndarray of shape `[n, spatial_dimension]` storing the momentum
      of particles.
    force: An ndarray of shape `[n, spatial_dimension]` storing the force
      acting on particles from the previous step.
    mass: A float or an ndarray of shape `[n]` containing the masses of the
      particles.
  """

  position: util.PyTree
  momentum: util.PyTree
  force: util.PyTree
  mass: util.PyTree
  fix_center_of_mass: bool = dataclasses.static_field(
    default=False, kw_only=True
  )

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass

  def set(self, **kwargs) -> 'NVEState':
    return replace(self, **kwargs)


# pylint: disable=invalid-name
def nve(
  energy_or_force_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array = 1e-3,
  fix_center_of_mass: bool = False,
  **sim_kwargs,
) -> Simulator[NVEState]:
  """Simulates a system in the NVE ensemble.

  Samples from the microcanonical ensemble in which the number of particles
  (N), the system volume (V), and the energy (E) are held constant. We use a
  standard velocity Verlet integration scheme.

  Args:
    energy_or_force_fn: A function that produces either an energy or a force
      from a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    fix_center_of_mass: Remove COM momentum without changing initial positions.
      See the fixed-COM conventions in the simulation docs.
  Returns:
    See above.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)

  @jit
  def init_fn(
    key: Array,
    R: Array,
    kT: ArrayLike,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    **kwargs,
  ) -> NVEState:
    force = force_fn(R, **kwargs)
    # Momentum placeholder; overwritten below once mass is canonical.
    P = tree_map(jnp.zeros_like, R)
    state = NVEState(R, P, force, mass, fix_center_of_mass=fix_center_of_mass)
    state = canonicalize_mass(state)
    if momenta is None:
      state = initialize_momenta(state, key, kT)
    else:
      state = canonicalize_momenta(state, momenta)
    return constrain_center_of_mass(state)

  @jit
  def step_fn(state: T, **kwargs) -> T:
    _dt = kwargs.pop('dt', dt)
    return velocity_verlet(force_fn, shift_fn, _dt, state, **kwargs)

  return init_fn, step_fn


# Constant Temperature Simulations


# Suzuki-Yoshida weights for integrators of different order.
# These are copied from OpenMM at
# https://github.com/openmm/openmm/blob/master/openmmapi/src/NoseHooverChain.cpp


SUZUKI_YOSHIDA_WEIGHTS = {
  1: [1],
  3: [0.828981543588751, -0.657963087177502, 0.828981543588751],
  5: [
    0.2967324292201065,
    0.2967324292201065,
    -0.186929716880426,
    0.2967324292201065,
    0.2967324292201065,
  ],
  7: [
    0.784513610477560,
    0.235573213359357,
    -1.17767998417887,
    1.31518632068391,
    -1.17767998417887,
    0.235573213359357,
    0.784513610477560,
  ],
}


@dataclasses.dataclass
class NoseHooverChain:
  """State information for a Nose-Hoover chain.

  Attributes:
    position: An ndarray of shape `[chain_length]` that stores the position of
      the chain.
    momentum: An ndarray of shape `[chain_length]` that stores the momentum of
      the chain.
    mass: An ndarray of shape `[chain_length]` that stores the mass of the
      chain.
    tau: The desired period of oscillation for the chain. Longer periods result
      is better stability but worse temperature control.
    kinetic_energy: A float that stores the current kinetic energy of the
      system that the chain is coupled to.
    degrees_of_freedom: An integer specifying the number of degrees of freedom
      that the chain is coupled to.
  """

  position: Array
  momentum: Array
  mass: Array
  tau: Array | float
  kinetic_energy: Array
  degrees_of_freedom: int = dataclasses.static_field()

  def set(self, **kwargs) -> 'NoseHooverChain':
    return replace(self, **kwargs)


@dataclasses.dataclass
class NoseHooverChainFns:
  initialize: Callable[..., NoseHooverChain]
  half_step: Callable[..., Tuple[Array, NoseHooverChain]]
  update_mass: Callable[..., NoseHooverChain]

  def set(self, **kwargs) -> 'NoseHooverChainFns':
    return replace(self, **kwargs)


def nose_hoover_chain(
  dt: float | Array,
  chain_length: int,
  chain_steps: int,
  sy_steps: int,
  tau: float | Array,
) -> NoseHooverChainFns:
  r"""Helper function to simulate a Nose-Hoover Chain coupled to a system.

  This function is used in simulations that sample from thermal ensembles by
  coupling the system to one, or more, Nose-Hoover chains. We use the direct
  translation method outlined in Martyna et al. [#martyna92]_ and the
  Nose-Hoover chains are updated using two half steps: one at the beginning of
  a simulation step and one at the end. The masses of the Nose-Hoover chains
  are updated automatically to enforce a specific period of oscillation, `tau`.
  Larger values of `tau` will yield systems that reach the target temperature
  more slowly but are also more stable.

  As described in Martyna et al. [#martyna92]_, the Nose-Hoover chain often
  evolves on a faster timescale than the rest of the simulation. Therefore, it
  sometimes necessary
  to integrate the chain over several substeps for each step of MD. To do this
  we follow the Suzuki-Yoshida scheme. Specifically, we subdivide our chain
  simulation into :math:`n_c` substeps. These substeps are further subdivided
  into :math:`n_sy` steps. Each :math:`n_sy` step has length
  :math:`\delta_i = \Delta t w_i / n_c` where :math:`w_i` are constants such
  that :math:`\sum_i w_i = 1`. See the table of Suzuki-Yoshida weights above
  for specific values. The number of substeps and the number of Suzuki-Yoshida
  steps are set using the `chain_steps` and `sy_steps` arguments.

  Consequently, the Nose-Hoover chains are described by three functions: an
  `init_fn` that initializes the state of the chain, a `half_step_fn` that
  updates the chain for one half-step, and an `update_chain_mass_fn` that
  updates the masses of the chain to enforce the correct period of oscillation.

  Note that a system can have many Nose-Hoover chains coupled to it to produce,
  for example, a temperature gradient. We also note that the NPT ensemble
  naturally features two chains: one that couples to the thermal degrees of
  freedom and one that couples to the barostat.

  Attributes:
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    chain_length: An integer specifying the number of particles in
      the Nose-Hoover chain.
    chain_steps: An integer specifying the number :math:`n_c` of outer substeps.
    sy_steps: An integer specifying the number of Suzuki-Yoshida steps. This
      must be either `1`, `3`, `5`, or `7`.
    tau: A floating point timescale over which temperature equilibration occurs.
      Measured in units of `dt`. The performance of the Nose-Hoover chain
      thermostat can be quite sensitive to this choice.
  Returns:
    A triple of functions that initialize the chain, do a half step of
    simulation, and update the chain masses respectively.
  """

  def init_fn(
    degrees_of_freedom: int, KE: Array, kT: ArrayLike
  ) -> NoseHooverChain:
    xi = jnp.zeros(chain_length, KE.dtype)
    p_xi = jnp.zeros(chain_length, KE.dtype)

    Q = cast(Array, kT * tau ** f32(2) * jnp.ones(chain_length, dtype=f32))
    Q = Q.at[0].multiply(degrees_of_freedom)
    return NoseHooverChain(xi, p_xi, Q, tau, KE, degrees_of_freedom)

  def substep_fn(
    delta: float | Array, P: Array, state: NoseHooverChain, kT: ArrayLike
  ) -> Tuple[Array, NoseHooverChain, ArrayLike]:
    """Apply a single update to the chain parameters and rescales velocity."""
    xi, p_xi, Q, _tau, KE, DOF = dataclasses.astuple(state)

    delta_2 = delta / f32(2.0)
    delta_4 = delta_2 / f32(2.0)
    delta_8 = delta_4 / f32(2.0)

    M = chain_length - 1

    # A single thermostat (M == 0) has no chain above p_xi[0]
    if M > 0:
      G = p_xi[M - 1] ** f32(2) / Q[M - 1] - kT
      p_xi = p_xi.at[M].add(delta_4 * G)

    def backward_loop_fn(p_xi_new: Array, m: Array) -> Tuple[Array, Array]:
      G = p_xi[m - 1] ** 2 / Q[m - 1] - kT
      scale = jnp.exp(-delta_8 * p_xi_new / Q[m + 1])
      p_xi_new = scale * (scale * p_xi[m] + delta_4 * G)
      return p_xi_new, p_xi_new

    idx = jnp.arange(M - 1, 0, -1)
    _, p_xi_update = lax.scan(backward_loop_fn, p_xi[M], idx, unroll=2)
    p_xi = p_xi.at[idx].set(p_xi_update)

    G = f32(2.0) * KE - DOF * kT
    scale = jnp.exp(-delta_8 * p_xi[1] / Q[1]) if M > 0 else f32(1)
    p_xi = p_xi.at[0].set(scale * (scale * p_xi[0] + delta_4 * G))

    scale_m1 = jnp.expm1(-delta_2 * p_xi[0] / Q[0])
    KE = KE + KE * scale_m1 * (f32(2) + scale_m1)
    P = tree_map(lambda p: p + p * scale_m1, P)

    xi = xi + delta_2 * p_xi / Q

    G = f32(2) * KE - DOF * kT

    def forward_loop_fn(G: Array, m: Array) -> Tuple[Array, Array]:
      scale = jnp.exp(-delta_8 * p_xi[m + 1] / Q[m + 1])
      p_xi_update = scale * (scale * p_xi[m] + delta_4 * G)
      G = p_xi_update**2 / Q[m] - kT
      return G, p_xi_update

    idx = jnp.arange(M)
    G, p_xi_update = lax.scan(forward_loop_fn, G, idx, unroll=2)
    p_xi = p_xi.at[idx].set(p_xi_update)
    p_xi = p_xi.at[M].add(delta_4 * G)

    return P, NoseHooverChain(xi, p_xi, Q, _tau, KE, DOF), kT

  def half_step_chain_fn(
    P: Array, state: NoseHooverChain, kT: ArrayLike
  ) -> Tuple[Array, NoseHooverChain]:
    if chain_steps == 1 and sy_steps == 1:
      P, state, _ = substep_fn(dt, P, state, kT)
      return P, state

    delta = dt / chain_steps
    ws = jnp.array(SUZUKI_YOSHIDA_WEIGHTS[sy_steps])

    def body_fn(cs, i):
      d = f32(delta * ws[i % sy_steps])
      return substep_fn(d, *cs), 0

    P, state, _ = lax.scan(
      body_fn, (P, state, kT), jnp.arange(chain_steps * sy_steps)
    )[0]
    return P, state

  def update_chain_mass_fn(
    state: NoseHooverChain, kT: ArrayLike
  ) -> NoseHooverChain:
    xi, p_xi, Q, _tau, KE, DOF = dataclasses.astuple(state)

    Q = kT * _tau ** f32(2) * jnp.ones(chain_length, dtype=f32)
    Q = Q.at[0].multiply(DOF)

    return NoseHooverChain(xi, p_xi, Q, _tau, KE, DOF)

  return NoseHooverChainFns(init_fn, half_step_chain_fn, update_chain_mass_fn)


def default_nhc_kwargs(
  tau: float | Array, overrides: Dict[str, Any] | None
) -> Dict[str, Any]:
  default_kwargs = {
    'chain_length': 3,
    'chain_steps': 2,
    'sy_steps': 3,
    'tau': tau,
  }

  if overrides is None:
    return default_kwargs

  return {
    key: overrides.get(key, default_kwargs[key]) for key in default_kwargs
  }


@dataclasses.dataclass
class NVTNoseHooverState:
  """State information for an NVT system with a Nose-Hoover chain thermostat.

  Attributes:
    position: The current position of particles. An ndarray of floats
      with shape `[n, spatial_dimension]`.
    momentum: The momentum of particles. An ndarray of floats
      with shape `[n, spatial_dimension]`.
    force: The current force on the particles. An ndarray of floats with shape
      `[n, spatial_dimension]`.
    mass: The mass of the particles. Can either be a float or an ndarray
      of floats with shape `[n]`.
    chain: The variables describing the Nose-Hoover chain.
  """

  position: util.PyTree
  momentum: util.PyTree
  force: util.PyTree
  mass: util.PyTree
  chain: NoseHooverChain
  fix_center_of_mass: bool = dataclasses.static_field(
    default=False, kw_only=True
  )

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass

  def set(self, **kwargs) -> 'NVTNoseHooverState':
    return replace(self, **kwargs)


def nvt_nose_hoover(
  energy_or_force_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  kT: ArrayLike,
  chain_length: int = 5,
  chain_steps: int = 2,
  sy_steps: int = 3,
  tau: float | Array | None = None,
  fix_center_of_mass: bool = False,
  **sim_kwargs,
) -> Simulator[NVTNoseHooverState]:
  """Simulation in the NVT ensemble using a Nose Hoover Chain thermostat.

  Samples from the canonical ensemble in which the number of particles (N),
  the system volume (V), and the temperature (T) are held constant. We use a
  Nose Hoover Chain (NHC) thermostat described in [#martyna92]_ [#martyna98]_
  [#tuckerman]_. We follow the direct translation method outlined in
  Tuckerman et al. [#tuckerman]_ and the interested reader might want to look
  at that paper as a reference.

  Args:
    energy_or_force_fn: A function that produces either an energy or a force
      from a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    chain_length: An integer specifying the number of particles in
      the Nose-Hoover chain.
    chain_steps: An integer specifying the number, :math:`n_c`, of outer
      substeps.
    sy_steps: An integer specifying the number of Suzuki-Yoshida steps. This
      must be either `1`, `3`, `5`, or `7`.
    tau: A floating point timescale over which temperature equilibration
      occurs. Measured in units of `dt`. The performance of the Nose-Hoover
      chain thermostat can be quite sensitive to this choice.
    fix_center_of_mass: Remove COM momentum and exclude translation from
      the thermostat's kinetic degrees of freedom.
  Returns:
    See above.

  .. rubric:: References
  .. [#martyna92] Martyna, Glenn J., Michael L. Klein, and Mark Tuckerman.
    "Nose-Hoover chains: The canonical ensemble via continuous dynamics."
    The Journal of chemical physics 97, no. 4 (1992): 2635-2643.
  .. [#martyna98] Martyna, Glenn, Mark Tuckerman, Douglas J. Tobias, and Michael L. Klein.
    "Explicit reversible integrators for extended systems dynamics."
    Molecular Physics 87. (1998) 1117-1157.
  .. [#tuckerman] Tuckerman, Mark E., Jose Alejandre, Roberto Lopez-Rendon,
    Andrea L. Jochim, and Glenn J. Martyna.
    "A Liouville-operator derived measure-preserving integrator for molecular
    dynamics simulations in the isothermal-isobaric ensemble."
    Journal of Physics A: Mathematical and General 39, no. 19 (2006): 5629.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)
  dt_2 = f32(dt / 2)
  if tau is None:
    tau = dt * 100
  tau = f32(tau)

  thermostat = nose_hoover_chain(dt, chain_length, chain_steps, sy_steps, tau)

  @jit
  def init_fn(
    key: Array,
    R: Array,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    **kwargs,
  ) -> NVTNoseHooverState:
    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    dof = (
      quantity.count_dof(R, True)
      if fix_center_of_mass
      else quantity.count_dof(R)
    )

    # Momentum and chain placeholders; both are overwritten below once the
    # mass is canonical and the kinetic energy is known.
    P = tree_map(jnp.zeros_like, R)
    chain = thermostat.initialize(dof, f32(0.0), _kT)
    state = NVTNoseHooverState(
      R,
      P,
      force_fn(R, **kwargs),
      mass,
      chain,
      fix_center_of_mass=fix_center_of_mass,
    )
    state = canonicalize_mass(state)
    if momenta is None:
      state = initialize_momenta(state, key, _kT)
    else:
      state = canonicalize_momenta(state, momenta)
    state = constrain_center_of_mass(state)
    KE = kinetic_energy(state)
    return state.set(chain=thermostat.initialize(dof, KE, _kT))

  @jit
  def apply_fn(state: NVTNoseHooverState, **kwargs) -> NVTNoseHooverState:
    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    chain = state.chain

    chain = thermostat.update_mass(chain, _kT)

    p, chain = thermostat.half_step(state.momentum, chain, _kT)
    state = state.set(momentum=p)

    state = velocity_verlet(force_fn, shift_fn, dt, state, **kwargs)

    chain = chain.set(kinetic_energy=kinetic_energy(state))

    p, chain = thermostat.half_step(state.momentum, chain, _kT)
    state = state.set(momentum=p, chain=chain)

    return state

  return init_fn, apply_fn


def nvt_nose_hoover_invariant(
  energy_fn: Callable[..., Array],
  state: NVTNoseHooverState,
  kT: ArrayLike,
  **kwargs,
) -> Array:
  """The conserved quantity for the NVT ensemble with a Nose-Hoover thermostat.

  This function is normally used for debugging the Nose-Hoover thermostat.

  Arguments:
    energy_fn: The energy function of the Nose-Hoover system.
    state: The current state of the system.
    kT: The current goal temperature of the system.

  Returns:
    The Hamiltonian of the extended NVT dynamics.
  """
  PE = energy_fn(state.position, **kwargs)
  KE = kinetic_energy(state)

  DOF = state.chain.degrees_of_freedom
  E = PE + KE

  c = state.chain

  E += c.momentum[0] ** 2 / (2 * c.mass[0]) + DOF * kT * c.position[0]
  for r, p, m in zip(c.position[1:], c.momentum[1:], c.mass[1:]):
    E += p**2 / (2 * m) + kT * r
  return E


@dataclasses.dataclass
class NPTNoseHooverState:
  """State information for an NPT system with Nose-Hoover chain thermostats.

  Attributes:
    position: The current position of particles. An ndarray of floats
      with shape `[n, spatial_dimension]`.
    momentum: The velocity of particles. An ndarray of floats
      with shape `[n, spatial_dimension]`.
    force: The current force on the particles. An ndarray of floats with shape
      `[n, spatial_dimension]`.
    mass: The mass of the particles. Can either be a float or an ndarray
      of floats with shape `[n]`.
    reference_box: A box used to measure relative changes to the simulation
      environment.
    box_position: A positional degree of freedom used to describe the current
      box. box_position is parameterized as `box_position = (1/d)log(V/V_0)`
      where `V` is the current volume, `V_0` is the reference volume, and `d`
      is the spatial dimension.
    box_velocity: A velocity degree of freedom for the box.
    box_mass: The mass assigned to the box.
    dUdV: The derivative of the potential energy with respect to an affine
      perturbation of the box. Like `force`, it is carried over from the
      previous step's energy evaluation and the kwargs passed to it.
    barostat: The variables describing the Nose-Hoover chain coupled to the
      barostat.
    thermostat: The variables describing the Nose-Hoover chain coupled to the
      thermostat.
  """

  position: Array
  momentum: Array
  force: Array
  mass: Array | float

  reference_box: Box

  box_position: Array
  box_momentum: Array
  box_mass: Array
  dUdV: Array

  barostat: NoseHooverChain
  thermostat: NoseHooverChain
  fix_center_of_mass: bool = dataclasses.static_field(
    default=False, kw_only=True
  )

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass

  @property
  def box(self) -> Array:
    """Get the current box from an NPT simulation."""
    dim = self.position.shape[1]
    ref = self.reference_box
    V_0 = quantity.volume(dim, ref)
    V = V_0 * jnp.exp(dim * self.box_position)
    return (V / V_0) ** (1 / dim) * ref

  def set(self, **kwargs) -> 'NPTNoseHooverState':
    return replace(self, **kwargs)


def sinhx_x(x: Array) -> Array:
  """Taylor series for sinh(x) / x as x -> 0."""
  return (
    1
    + x**2 / 6
    + x**4 / 120
    + x**6 / 5040
    + x**8 / 362_880
    + x**10 / 39_916_800
  )


def _npt_box_info(
  state: NPTNoseHooverState,
) -> Tuple[Array, Callable[[Array | float], Array]]:
  """Gets the current volume and a function to compute the box from volume."""
  dim = state.position.shape[1]
  ref = state.reference_box
  V_0 = quantity.volume(dim, ref)
  V = V_0 * jnp.exp(dim * state.box_position)
  return V, lambda V: (V / V_0) ** (1 / dim) * ref


def npt_box(state: NPTNoseHooverState) -> Array:
  """Get the current box from an NPT simulation."""
  dim = state.position.shape[1]
  ref = state.reference_box
  V_0 = quantity.volume(dim, ref)
  V = V_0 * jnp.exp(dim * state.box_position)
  return (V / V_0) ** (1 / dim) * ref


def npt_nose_hoover(
  energy_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  pressure: float | Array,
  kT: ArrayLike,
  barostat_kwargs: Dict[str, Any] | None = None,
  thermostat_kwargs: Dict[str, Any] | None = None,
  fix_center_of_mass: bool = False,
) -> Simulator[NPTNoseHooverState]:
  """Simulation in the NPT ensemble using a pair of Nose Hoover Chains.

  Samples from the canonical ensemble in which the number of particles (N),
  the system pressure (P), and the temperature (T) are held constant.
  We use a pair of Nose Hoover Chains (NHC) described in
  [#martyna92]_ [#martyna98]_ [#tuckerman]_ coupled to the
  barostat and the thermostat respectively. We follow the direct translation
  method outlined in Tuckerman et al. [#tuckerman]_ and the interested reader
  might want to look at that paper as a reference.

  Args:
    energy_fn: A function that produces either an energy from a set of particle
      positions specified as an ndarray of shape `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`. Both
      `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    pressure: Floating point number specifying the target pressure. To update
      the pressure dynamically during a simulation one should pass `pressure`
      as a keyword argument to the step function.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    barostat_kwargs: A dictionary of keyword arguments passed to the barostat
      NHC. Any parameters not set are drawn from a relatively robust default
      set.
    thermostat_kwargs: A dictionary of keyword arguments passed to the
      thermostat NHC. Any parameters not set are drawn from a relatively robust
      default set.
    fix_center_of_mass: Remove COM momentum without recentering positions.
      The thermostat excludes translation; the barostat includes the volume
      weight obtained by integrating out COM, preserving standard NPT averages.

  Returns:
    See above.

  """

  t = f32(dt)
  dt_2 = f32(dt / 2)

  barostat_kwargs = default_nhc_kwargs(1000 * dt, barostat_kwargs)
  barostat = nose_hoover_chain(dt, **barostat_kwargs)

  thermostat_kwargs = default_nhc_kwargs(100 * dt, thermostat_kwargs)
  thermostat = nose_hoover_chain(dt, **thermostat_kwargs)

  def force_stress_fn(
    position: Array, box: Box, **kwargs
  ) -> Tuple[Array, Array, Array]:
    def U(position: Array, eps: Array | float) -> Array:
      return energy_fn(position, box=box, perturbation=(1 + eps), **kwargs)

    E, grads = value_and_grad(U, argnums=(0, 1))(position, 0.0)
    F = -grads[0]
    dUdV = grads[1]
    return E, F, dUdV

  def init_fn(
    key: Array,
    R: Array,
    box: Box,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    **kwargs,
  ) -> NPTNoseHooverState:
    N, dim = R.shape

    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    # The box position is defined via pos = (1 / d) log V / V_0.
    zero = jnp.zeros((), dtype=R.dtype)
    one = jnp.ones((), dtype=R.dtype)
    box_position = zero
    box_momentum = zero
    box_mass = dim * (N + 1) * kT * barostat_kwargs['tau'] ** 2 * one
    KE_box = quantity.kinetic_energy(momentum=box_momentum, mass=box_mass)

    if jnp.isscalar(box) or jnp.ndim(box) == 0:
      # TODO(schsam): This is necessary because of JAX issue #5849.
      box = jnp.eye(R.shape[-1]) * box

    _, force, dUdV = force_stress_fn(R, box, **kwargs)
    # Momentum and thermostat placeholders; both are overwritten below once
    # the mass is canonical and the kinetic energy is known.
    state = NPTNoseHooverState(
      R,
      tree_map(jnp.zeros_like, R),
      force,
      mass,
      box,
      box_position,
      box_momentum,
      box_mass,
      dUdV,
      barostat.initialize(1, KE_box, _kT),
      thermostat.initialize(
        quantity.count_dof(R, fix_center_of_mass), f32(0.0), _kT
      ),
      fix_center_of_mass=fix_center_of_mass,
    )  # pytype: disable=wrong-arg-count
    state = canonicalize_mass(state)
    if momenta is None:
      state = initialize_momenta(state, key, _kT)
    else:
      state = canonicalize_momenta(state, momenta)
    state = constrain_center_of_mass(state)
    KE = kinetic_energy(state)
    return state.set(
      thermostat=thermostat.initialize(
        quantity.count_dof(R, fix_center_of_mass), KE, _kT
      )
    )

  def update_box_mass(
    state: NPTNoseHooverState, kT: ArrayLike
  ) -> NPTNoseHooverState:
    N, dim = state.position.shape
    dtype = state.position.dtype
    box_mass = jnp.array(dim * (N + 1) * kT * state.barostat.tau**2, dtype)
    return state.set(box_mass=box_mass)

  def box_force(
    alpha: float,
    vol: Array,
    dUdV: Array,
    position: Array,
    momentum: Array,
    mass: Array | float,
    pressure: float | Array,
    kT: ArrayLike,
  ) -> Array:
    N, dim = position.shape

    KE2 = util.high_precision_sum(momentum**2 / mass)

    # Integrating out the COM contributes an extra V to the NPT density.
    correction = dim * kT if fix_center_of_mass else 0
    return alpha * KE2 - dUdV - pressure * vol * dim + correction

  def exp_iL1(box: Array, R: Array, V: Array, V_b: Array, **kwargs) -> Array:
    x = V_b * dt
    x_2 = x / 2
    sinhV = sinhx_x(x_2)  # jnp.sinh(x_2) / x_2
    return shift_fn(
      R, R * jnp.expm1(x) + dt * V * jnp.exp(x_2) * sinhV, box=box, **kwargs
    )  # pytype: disable=wrong-keyword-args

  def exp_iL2(alpha: float, P: Array, F: Array, V_b: Array) -> Array:
    x = alpha * V_b * dt_2
    x_2 = x / 2
    sinhP = sinhx_x(x_2)  # jnp.sinh(x_2) / x_2
    return P + P * jnp.expm1(-x) + dt_2 * F * sinhP * jnp.exp(-x_2)

  def inner_step(state: NPTNoseHooverState, **kwargs) -> NPTNoseHooverState:
    _pressure = kwargs.pop('pressure', pressure)
    _kT = kwargs.get('kT', kT)

    R, P, M, F = state.position, state.momentum, state.mass, state.force
    R_b, P_b, M_b = state.box_position, state.box_momentum, state.box_mass
    # Since the positions and box are unchanged since the last force/stress
    # evaluation (the thermostat and barostat only update momenta), the cached
    # `force` and `dUdV` are reused for the first half step.
    dUdV = state.dUdV

    N, dim = R.shape

    vol, box_fn = _npt_box_info(state)

    dof = quantity.count_dof(R, fix_center_of_mass)
    alpha = 1 + dim / dof
    G_e = box_force(alpha, vol, dUdV, R, P, M, _pressure, _kT)
    P_b = P_b + dt_2 * G_e
    P = exp_iL2(alpha, P, F, P_b / M_b)
    if fix_center_of_mass:
      P = project_momentum(P, M)

    R_b = R_b + P_b / M_b * dt
    state = state.set(box_position=R_b)

    vol, box_fn = _npt_box_info(state)

    box = box_fn(vol)
    R = exp_iL1(box, R, P / M, P_b / M_b)
    _, F, dUdV = force_stress_fn(R, box, **kwargs)
    P = exp_iL2(alpha, P, F, P_b / M_b)
    if fix_center_of_mass:
      P = project_momentum(P, M)
    G_e = box_force(alpha, vol, dUdV, R, P, M, _pressure, _kT)
    P_b = P_b + dt_2 * G_e

    return state.set(
      position=R,
      momentum=P,
      mass=M,
      force=F,
      dUdV=dUdV,
      box_position=R_b,
      box_momentum=P_b,
      box_mass=M_b,
    )

  def apply_fn(state: NPTNoseHooverState, **kwargs) -> NPTNoseHooverState:
    S = state
    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    bc = barostat.update_mass(S.barostat, _kT)
    tc = thermostat.update_mass(S.thermostat, _kT)
    S = update_box_mass(S, _kT)

    P_b, bc = barostat.half_step(S.box_momentum, bc, _kT)
    P, tc = thermostat.half_step(S.momentum, tc, _kT)

    S = S.set(momentum=P, box_momentum=P_b)
    S = inner_step(S, **kwargs)

    KE = quantity.kinetic_energy(momentum=S.momentum, mass=S.mass)
    tc = tc.set(kinetic_energy=KE)

    KE_box = quantity.kinetic_energy(momentum=S.box_momentum, mass=S.box_mass)
    bc = bc.set(kinetic_energy=KE_box)

    P, tc = thermostat.half_step(S.momentum, tc, _kT)
    P_b, bc = barostat.half_step(S.box_momentum, bc, _kT)

    S = S.set(thermostat=tc, barostat=bc, momentum=P, box_momentum=P_b)

    return S

  return init_fn, apply_fn


def npt_nose_hoover_invariant(
  energy_fn: Callable[..., Array],
  state: NPTNoseHooverState,
  pressure: float | Array,
  kT: ArrayLike,
  **kwargs,
) -> Array:
  """The conserved quantity for the NPT ensemble with a Nose-Hoover thermostat.

  This function is normally used for debugging the NPT simulation.

  Arguments:
    energy_fn: The energy function of the system.
    state: The current state of the system.
    pressure: The current goal pressure of the system.
    kT: The current goal temperature of the system.

  Returns:
    The Hamiltonian of the extended NPT dynamics.
  """
  volume, box_fn = _npt_box_info(state)
  PE = energy_fn(state.position, box=box_fn(volume), **kwargs)
  KE = kinetic_energy(state)

  DOF = state.thermostat.degrees_of_freedom
  E = PE + KE

  c = state.thermostat
  E += c.momentum[0] ** 2 / (2 * c.mass[0]) + DOF * kT * c.position[0]
  for r, p, m in zip(c.position[1:], c.momentum[1:], c.mass[1:]):
    E += p**2 / (2 * m) + kT * r

  c = state.barostat
  for r, p, m in zip(c.position, c.momentum, c.mass):
    E += p**2 / (2 * m) + kT * r

  E += pressure * volume
  E += state.box_momentum**2 / (2 * state.box_mass)
  if state.fix_center_of_mass:
    E -= kT * jnp.log(volume)

  return E


@dataclasses.dataclass
class NPTNoseHooverFlexState:
  """State information for flexible-cell NPT with Nose-Hoover chains.

  Attributes:
    position: The current position of particles. An ndarray of floats
      with shape ``[n, spatial_dimension]``.
    momentum: The momentum of particles. An ndarray of floats
      with shape ``[n, spatial_dimension]``.
    force: The current force on the particles. An ndarray of floats with shape
      ``[n, spatial_dimension]``.
    mass: The mass of the particles. Can either be a float or an ndarray
      of floats with shape ``[n]``.
    box_position: The current box, a ``[spatial_dimension, spatial_dimension]``
      matrix whose columns are the lattice vectors.
    box_momentum: The momentum of the box, a symmetric
      ``[spatial_dimension, spatial_dimension]`` matrix. The box evolves as
      ``d box / dt = (box_momentum / box_mass) @ box``.
    box_mass: The mass assigned to the box.
    dUdeps: The derivative of the potential energy with respect to a symmetric
      affine strain ``eps`` of the box, applied as ``perturbation = I + eps``.
      A ``[spatial_dimension, spatial_dimension]`` ndarray. With isotropic
      coupling only its trace is computed, and it is stored as
      ``trace / d * I``. Like ``force``, it is carried over from the previous
      step's energy evaluation.
    barostat: The variables describing the Nose-Hoover chain coupled to the
      barostat.
    thermostat: The variables describing the Nose-Hoover chain coupled to the
      thermostat.
  """

  position: Array
  momentum: Array
  force: Array
  mass: Array | float

  box_position: Array
  box_momentum: Array
  box_mass: Array
  dUdeps: Array

  barostat: NoseHooverChain
  thermostat: NoseHooverChain
  fix_center_of_mass: bool = dataclasses.static_field(
    default=False, kw_only=True
  )

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass

  @property
  def box(self) -> Array:
    """Get the current box from a flexible-cell NPT simulation."""
    return self.box_position

  def set(self, **kwargs) -> 'NPTNoseHooverFlexState':
    return replace(self, **kwargs)


# Matrix products in the flexible-cell integrator apply small corrections, so
# they must not drop to reduced precision (e.g. TF32 on GPUs).
_matmul = functools.partial(jnp.matmul, precision=lax.Precision.HIGHEST)


def _phi1_minus_eye(A: Array) -> Array:
  """``phi1(A) - I`` for a small ``A``, where ``phi1(A) = (expm(A) - I) A^-1``.

  Evaluated as the Taylor series ``A / 2! + A^2 / 3! + ...``, which is exact to
  machine precision for the box velocity times the timestep, as for
  ``sinhx_x``. The identity is left out so that the small corrections keep their
  precision.
  """
  eye = jnp.eye(A.shape[-1], dtype=A.dtype)
  out = eye
  for k in range(8, 1, -1):
    out = eye + _matmul(A, out) / (k + 1)
  return _matmul(A, out) / 2


def _upper_triangular(box: Array) -> Tuple[Array, Array]:
  """A rotation ``Q`` and the upper triangular box ``Q.T @ box``."""
  Q, R = jnp.linalg.qr(box)
  sign = jnp.sign(jnp.diag(R))
  return Q * sign, R * sign[:, None]


def _kinetic_tensor(momentum: Array, mass: Array | float) -> Array:
  """``sum_i p_i p_i^T / m_i``, twice the kinetic energy tensor."""
  return util.high_precision_sum(
    momentum[:, :, None] * (momentum / mass)[:, None, :], axis=0
  )


def npt_nose_hoover_flex(
  energy_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  pressure: float | Array,
  kT: ArrayLike,
  barostat_kwargs: Dict[str, Any] | None = None,
  thermostat_kwargs: Dict[str, Any] | None = None,
  fix_center_of_mass: bool = False,
  coupling: str = 'anisotropic',
) -> Simulator[NPTNoseHooverFlexState]:
  """Simulation in the NPT ensemble with a box that can change shape.

  Like ``npt_nose_hoover``, but the box can change shape as well as volume. We
  use the flexible-cell equations of motion of Martyna, Tobias and Klein
  [#mtk94]_, integrated as in Tuckerman et al. [#tuckerman]_ and Yu et al.
  [#yu2010]_, with a Nose-Hoover chain on the particles and one on the box,
  as in ``npt_nose_hoover``. The implementation is adapted, with changes, from
  the flexible-cell integrator of Bichelmaier et al. [#bichelmaier2024]_ and
  was developed for the SO3LR Tauri force fields [#kabylda2026]_.
  The box evolves as ``d box / dt = V_g @ box`` with a symmetric box velocity
  ``V_g``, so the box has no rotational degrees of freedom. With anisotropic
  coupling the system is rotated rigidly after each step to keep the box upper
  triangular, as neighbor lists require: the box should start upper
  triangular, ``energy_fn`` must be invariant under rotations, and real
  coordinates are in a frame that rotates slightly from step to step.
  ``coupling`` sets which deformations are allowed:

  - ``'anisotropic'``: every symmetric deformation, so the pressure tensor is
    driven to ``pressure`` times the identity (no shear stress). Meant for
    solids: a liquid has no shear stiffness, so its box can drift into
    strongly tilted shapes.
  - ``'semi-isotropic'``: x and y scale together and z on its own, as for
    membranes normal to z. Three dimensions only.
  - ``'isotropic'``: uniform scaling, as in ``npt_nose_hoover``.

  Args:
    energy_fn: A function that produces an energy from a set of particle
      positions specified as an ndarray of shape ``[n, spatial_dimension]``. It
      must accept ``box`` and ``perturbation`` keyword arguments, where
      ``perturbation`` is a ``[spatial_dimension, spatial_dimension]`` matrix
      that deforms the displacements, as for energy functions built on
      ``space.periodic_general``.
    shift_fn: A function from ``space.periodic_general``, with fractional
      coordinates (the default) or with wrapped real coordinates. Unwrapped
      real coordinates are not supported.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    pressure: Floating point number specifying the target (hydrostatic)
      pressure. To update the pressure dynamically during a simulation one
      should pass ``pressure`` as a keyword argument to the step function.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass ``kT`` as a keyword argument to the step function.
    barostat_kwargs: A dictionary of keyword arguments passed to the barostat
      NHC. Any parameters not set are drawn from a relatively robust default
      set.
    thermostat_kwargs: A dictionary of keyword arguments passed to the
      thermostat NHC. Any parameters not set are drawn from a relatively robust
      default set.
    fix_center_of_mass: Remove COM momentum without recentering positions, as
      in ``npt_nose_hoover``.
    coupling: One of ``'anisotropic'``, ``'semi-isotropic'`` or ``'isotropic'``.

  Returns:
    See above.

  .. rubric:: References
  .. [#mtk94] Martyna, Glenn J., Douglas J. Tobias, and Michael L. Klein.
    "Constant pressure molecular dynamics algorithms."
    The Journal of Chemical Physics 101, no. 5 (1994): 4177-4189.
  .. [#yu2010] Yu, Tang-Qing, Jerry Alejandre, Ricardo Lopez-Rendon,
    Glenn J. Martyna, and Mark E. Tuckerman.
    "Measure-preserving integrators for molecular dynamics in the
    isothermal-isobaric ensemble derived from the Liouville operator."
    Chemical Physics 370, no. 1-3 (2010): 294-305.
  .. [#bichelmaier2024] Bichelmaier, Sebastian, Jesus Carrete, and
    Georg K. H. Madsen.
    "Neural network enabled molecular dynamics study of HfO2 phase
    transitions."
    Physical Review B 110, no. 17 (2024): 174105.
  .. [#kabylda2026] Kabylda, Adil, Florian N. Brunig, Miguel Gallegos,
    J. Thorben Frank, Evgeny Moerman, Oliver T. Unke, Stefan Chmiela,
    Klaus-Robert Muller, and Alexandre Tkatchenko.
    "SO3LR Tauri: Generally Applicable Force Fields for Reactive
    (Bio)Molecular Simulations Covering the Periodic Table."
    arXiv preprint arXiv:2611.06237 (2026).
  """
  if coupling not in ('anisotropic', 'semi-isotropic', 'isotropic'):
    raise ValueError(
      "coupling must be 'anisotropic', 'semi-isotropic' or 'isotropic', "
      f'got {coupling!r}.'
    )

  dt_2 = dt / 2

  barostat_kwargs = default_nhc_kwargs(1000 * dt, barostat_kwargs)
  barostat = nose_hoover_chain(dt, **barostat_kwargs)

  thermostat_kwargs = default_nhc_kwargs(100 * dt, thermostat_kwargs)
  thermostat = nose_hoover_chain(dt, **thermostat_kwargs)

  def box_mass(N: int, kT: ArrayLike, tau: float | Array, dtype: Any) -> Array:
    return jnp.array((N + 1) * kT * tau**2, dtype)

  def project(G: Array) -> Array:
    """Projects a matrix onto the box deformations that ``coupling`` allows."""
    dim = G.shape[0]
    if coupling == 'isotropic':
      return jnp.trace(G) / dim * jnp.eye(dim, dtype=G.dtype)
    if coupling == 'semi-isotropic':
      xy = (G[0, 0] + G[1, 1]) / 2
      return jnp.diag(jnp.stack([xy, xy, G[2, 2]]))
    return (G + G.T) / 2

  def force_stress_fn(
    position: Array, box: Array, **kwargs
  ) -> Tuple[Array, Array]:
    eye = jnp.eye(position.shape[1], dtype=position.dtype)
    # Isotropic coupling uses the scalar strain of `npt_nose_hoover`, which
    # every energy function supports; only the trace of dU/deps is then known.
    isotropic = coupling == 'isotropic'
    eps = jnp.zeros((), position.dtype) if isotropic else jnp.zeros_like(eye)

    def U(position: Array, eps: Array) -> Array:
      strain = 1 + eps if isotropic else eye + eps
      return energy_fn(position, box=box, perturbation=strain, **kwargs)

    dUdR, dUdeps = grad(U, argnums=(0, 1))(position, eps)
    if isotropic:
      return -dUdR, dUdeps / position.shape[1] * eye
    return -dUdR, (dUdeps + dUdeps.T) / 2

  def box_force(
    box: Array,
    dUdeps: Array,
    momentum: Array,
    mass: Array | float,
    dof: int,
    pressure: float | Array,
    kT: ArrayLike,
  ) -> Array:
    dim = box.shape[0]
    eye = jnp.eye(dim, dtype=box.dtype)
    volume = quantity.volume(dim, box)
    kinetic = _kinetic_tensor(momentum, mass)
    G = kinetic - dUdeps + (jnp.trace(kinetic) / dof - pressure * volume) * eye
    if fix_center_of_mass:
      # Integrating out the COM contributes an extra V to the NPT density.
      G = G + kT * eye
    return project(G)

  def exp_iL1(
    R: Array, velocity: Array, box: Array, V_b: Array, **kwargs
  ) -> Tuple[Array, Array, Array | None]:
    # Exact for a fixed box velocity: in physical units the box goes to
    # expm(A) @ box and r to expm(A) r + dt phi1(A) v with A = V_b dt. Given
    # both boxes, shift_fn maps positions affinely from the old box to the
    # new one, so it gets the remaining displacement pulled back by expm(-A),
    # dt phi1(-A) v.
    A = V_b * dt
    new_box = box + _matmul(A + _matmul(A, _phi1_minus_eye(A)), box)
    rotation = None
    if coupling == 'anisotropic':
      # Shear tilts the box away from the upper triangular form that neighbor
      # lists need. Rotate the system rigidly back: the new box is
      # rotation.T @ new_box, which also rotates real positions via shift_fn.
      rotation, new_box = _upper_triangular(new_box)
    dR = dt * (velocity + _matmul(velocity, _phi1_minus_eye(-A)))
    R = shift_fn(R, dR, box=box, new_box=new_box, **kwargs)
    return R, new_box, rotation

  def exp_iL2(P: Array, F: Array, V_b: Array, dof: int) -> Array:
    # Exact for a fixed box velocity and force: P -> expm(-A) P +
    # dt_2 phi1(-A) F with A = (V_b + tr(V_b) / dof) dt_2, using
    # expm(-A) - I = -A phi1(-A).
    eye = jnp.eye(V_b.shape[0], dtype=V_b.dtype)
    A = (V_b + jnp.trace(V_b) / dof * eye) * dt_2
    dP = dt_2 * F - _matmul(P, A)
    return P + dP + _matmul(dP, _phi1_minus_eye(-A))

  def init_fn(
    key: Array,
    R: Array,
    box: Box,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    **kwargs,
  ) -> NPTNoseHooverFlexState:
    N, dim = R.shape
    if coupling == 'semi-isotropic' and dim != 3:
      raise ValueError('Semi-isotropic coupling requires three dimensions.')

    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    box = jnp.asarray(box, dtype=R.dtype)
    if box.ndim < 2:
      box = jnp.eye(dim, dtype=R.dtype) * box

    zero = jnp.zeros((), dtype=R.dtype)
    box_momentum = jnp.zeros((dim, dim), dtype=R.dtype)
    box_dof = {'isotropic': 1, 'semi-isotropic': 2}.get(
      coupling, dim * (dim + 1) // 2
    )
    dof = quantity.count_dof(R, fix_center_of_mass)

    force, dUdeps = force_stress_fn(R, box, **kwargs)
    # Momentum and thermostat placeholders; both are overwritten below once
    # the mass is canonical and the kinetic energy is known.
    state = NPTNoseHooverFlexState(
      R,
      tree_map(jnp.zeros_like, R),
      force,
      mass,
      box,
      box_momentum,
      box_mass(N, _kT, barostat_kwargs['tau'], R.dtype),
      dUdeps,
      barostat.initialize(box_dof, zero, _kT),
      thermostat.initialize(dof, zero, _kT),
      fix_center_of_mass=fix_center_of_mass,
    )  # pytype: disable=wrong-arg-count
    state = canonicalize_mass(state)
    if momenta is None:
      state = initialize_momenta(state, key, _kT)
    else:
      state = canonicalize_momenta(state, momenta)
    state = constrain_center_of_mass(state)
    KE = kinetic_energy(state)
    return state.set(thermostat=thermostat.initialize(dof, KE, _kT))

  def update_box_mass(
    state: NPTNoseHooverFlexState, kT: ArrayLike
  ) -> NPTNoseHooverFlexState:
    N = state.position.shape[0]
    return state.set(
      box_mass=box_mass(N, kT, state.barostat.tau, state.position.dtype)
    )

  def inner_step(
    state: NPTNoseHooverFlexState, **kwargs
  ) -> NPTNoseHooverFlexState:
    _pressure = kwargs.pop('pressure', pressure)
    _kT = kwargs.get('kT', kT)

    R, P, M, F = state.position, state.momentum, state.mass, state.force
    box, P_b, M_b = state.box_position, state.box_momentum, state.box_mass
    dof = quantity.count_dof(R, fix_center_of_mass)

    # The thermostat and barostat only rescale momenta, so the cached `force`
    # and `dUdeps` still belong to the current positions and box.
    P_b = P_b + dt_2 * box_force(box, state.dUdeps, P, M, dof, _pressure, _kT)
    V_b = P_b / M_b
    P = exp_iL2(P, F, V_b, dof)
    if fix_center_of_mass:
      P = project_momentum(P, M)

    R, box, rotation = exp_iL1(R, P / M, box, V_b, **kwargs)
    if rotation is not None:
      P = _matmul(P, rotation)
      P_b = _matmul(rotation.T, _matmul(P_b, rotation))
      P_b = (P_b + P_b.T) / 2
      V_b = P_b / M_b
    F, dUdeps = force_stress_fn(R, box, **kwargs)

    P = exp_iL2(P, F, V_b, dof)
    if fix_center_of_mass:
      P = project_momentum(P, M)
    P_b = P_b + dt_2 * box_force(box, dUdeps, P, M, dof, _pressure, _kT)

    return state.set(
      position=R,
      momentum=P,
      force=F,
      box_position=box,
      box_momentum=P_b,
      dUdeps=dUdeps,
    )

  def apply_fn(
    state: NPTNoseHooverFlexState, **kwargs
  ) -> NPTNoseHooverFlexState:
    S = state
    _kT = kT if 'kT' not in kwargs else kwargs['kT']

    bc = barostat.update_mass(S.barostat, _kT)
    tc = thermostat.update_mass(S.thermostat, _kT)
    S = update_box_mass(S, _kT)

    P_b, bc = barostat.half_step(S.box_momentum, bc, _kT)
    P, tc = thermostat.half_step(S.momentum, tc, _kT)

    S = S.set(momentum=P, box_momentum=P_b)
    S = inner_step(S, **kwargs)

    KE = quantity.kinetic_energy(momentum=S.momentum, mass=S.mass)
    tc = tc.set(kinetic_energy=KE)

    KE_box = quantity.kinetic_energy(momentum=S.box_momentum, mass=S.box_mass)
    bc = bc.set(kinetic_energy=KE_box)

    P, tc = thermostat.half_step(S.momentum, tc, _kT)
    P_b, bc = barostat.half_step(S.box_momentum, bc, _kT)

    return S.set(thermostat=tc, barostat=bc, momentum=P, box_momentum=P_b)

  return init_fn, apply_fn


def npt_nose_hoover_flex_invariant(
  energy_fn: Callable[..., Array],
  state: NPTNoseHooverFlexState,
  pressure: float | Array,
  kT: ArrayLike,
  **kwargs,
) -> Array:
  """The conserved quantity of ``npt_nose_hoover_flex``.

  This function is normally used for debugging the NPT simulation.

  Args:
    energy_fn: The energy function of the system.
    state: The current state of the system.
    pressure: The current goal pressure of the system.
    kT: The current goal temperature of the system.

  Returns:
    The Hamiltonian of the extended NPT dynamics.
  """
  volume = quantity.volume(state.box.shape[0], state.box)
  PE = energy_fn(state.position, box=state.box, **kwargs)
  E = PE + kinetic_energy(state)

  for c in (state.thermostat, state.barostat):
    E += (
      c.momentum[0] ** 2 / (2 * c.mass[0])
      + c.degrees_of_freedom * kT * c.position[0]
    )
    for r, p, m in zip(c.position[1:], c.momentum[1:], c.mass[1:]):
      E += p**2 / (2 * m) + kT * r

  E += pressure * volume
  E += quantity.kinetic_energy(momentum=state.box_momentum, mass=state.box_mass)
  if state.fix_center_of_mass:
    E -= kT * jnp.log(volume)

  return E


def pressure_tensor_flex(state: NPTNoseHooverFlexState) -> Array:
  """The instantaneous pressure tensor of a flexible-cell NPT state.

  Computed from the momenta and the cached strain derivative, without another
  energy evaluation, as ``(sum_i p_i p_i^T / m_i - dUdeps) / volume``. With
  isotropic coupling only the trace of ``dUdeps`` is computed, so the potential
  part is isotropic.
  """
  kinetic = _kinetic_tensor(state.momentum, state.mass)
  volume = quantity.volume(state.box.shape[0], state.box)
  return (kinetic - state.dUdeps) / volume


"""Stochastic Simulations

JAX MD includes integrators for stochastic simulations of Langevin dynamics and
Brownian motion for systems in the NVT ensemble with a solvent.
"""


@dataclasses.dataclass
class Normal:
  """A simple normal distribution."""

  mean: jnp.ndarray
  var: jnp.ndarray | float

  def sample(self, key: Array) -> Array:
    mu, sigma = self.mean, jnp.sqrt(self.var)
    return mu + sigma * random.normal(key, mu.shape, dtype=mu.dtype)

  def log_prob(self, x: Array) -> Array:
    return (
      -0.5 * jnp.log(2 * jnp.pi * self.var)
      - 1 / (2 * self.var) * (x - self.mean) ** 2
    )

  def set(self, **kwargs) -> 'Normal':
    return replace(self, **kwargs)


@dataclasses.dataclass
class NVTLangevinState:
  """A struct containing state information for the Langevin thermostat.

  Attributes:
    position: The current position of the particles. An ndarray of floats with
      shape `[n, spatial_dimension]`.
    momentum: The momentum of particles. An ndarray of floats with shape
      `[n, spatial_dimension]`.
    force: The (non-stochastic) force on particles. An ndarray of floats with
      shape `[n, spatial_dimension]`.
    mass: The mass of particles. Will either be a float or an ndarray of floats
      with shape `[n]`.
    rng: The current state of the random number generator.
  """

  position: util.PyTree
  momentum: util.PyTree
  force: util.PyTree
  mass: util.PyTree
  rng: Array
  fix_center_of_mass: bool = dataclasses.static_field(
    default=False, kw_only=True
  )

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass

  def set(self, **kwargs) -> 'NVTLangevinState':
    return replace(self, **kwargs)


@dispatch_by_state
def stochastic_step(
  state: T,
  dt: float | Array,
  kT: ArrayLike,
  gamma: float | util.PyTree,
) -> T:
  """A single stochastic step (the `O` step)."""
  if getattr(state, 'fix_center_of_mass', False) and jnp.ndim(gamma) != 0:
    raise ValueError(
      'Fixed-COM Langevin requires scalar translational friction.'
    )
  c1 = jnp.exp(-gamma * dt)
  c2 = jnp.sqrt(kT * (1 - c1**2))
  momentum_dist = Normal(c1 * state.momentum, c2**2 * state.mass)
  key, split = random.split(state.rng)
  return constrain_center_of_mass(
    state.set(momentum=momentum_dist.sample(split), rng=key)
  )


def nvt_langevin(
  energy_or_force_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  kT: ArrayLike | util.PyTree,
  gamma: float | util.PyTree = 0.1,
  center_velocity: bool = True,
  fix_center_of_mass: bool = False,
  **sim_kwargs,
) -> Simulator[NVTLangevinState]:
  """Simulation in the NVT ensemble using the BAOAB Langevin thermostat.

  Samples from the canonical ensemble in which the number of particles (N),
  the system volume (V), and the temperature (T) are held constant. Langevin
  dynamics are stochastic and it is supposed that the system is interacting
  with fictitious microscopic degrees of freedom. An example of this would be
  large particles in a solvent such as water. Thus, Langevin dynamics are a
  stochastic ODE described by a friction coefficient and noise of a given
  covariance.

  Our implementation follows the paper [#davidchack2015]_ by Davidchack,
  Ouldridge, and Tretyakov.

  Args:
    energy_or_force_fn: A function that produces either an energy or a force
      from a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`. Both
      `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    gamma: A float specifying the friction coefficient between the particles
      and the solvent.
    center_velocity: Deprecated unused argument; use ``fix_center_of_mass``.
    fix_center_of_mass: Remove COM momentum without recentering positions.
      Requires uniform scalar translational friction.
  Returns:
    See above.

  .. rubric:: References
  .. [#davidchack2015] R. L. Davidchack, T. E. Ouldridge, and M. V. Tretyakov.
    "New Langevin and gradient thermostats for rigid body dynamics."
    The Journal of Chemical Physics 142, 144114 (2015)
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)

  @jit
  def init_fn(
    key: Array,
    R: Array,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    **kwargs,
  ) -> NVTLangevinState:
    _kT = kwargs.pop('kT', kT)
    key, split = random.split(key)
    force = force_fn(R, **kwargs)
    state = NVTLangevinState(
      R,
      tree_map(jnp.zeros_like, R),
      force,
      mass,
      key,
      fix_center_of_mass=fix_center_of_mass,
    )
    state = canonicalize_mass(state)
    if momenta is None:
      state = initialize_momenta(state, split, _kT)
    else:
      state = canonicalize_momenta(state, momenta)
    return constrain_center_of_mass(state)

  @jit
  def step_fn(state: NVTLangevinState, **kwargs) -> NVTLangevinState:
    _dt = kwargs.pop('dt', dt)
    _kT = kwargs.pop('kT', kT)
    dt_2 = _dt / 2

    state = momentum_step(state, dt_2)
    state = position_step(state, shift_fn, dt_2, **kwargs)
    state = stochastic_step(state, _dt, _kT, gamma)
    state = position_step(state, shift_fn, dt_2, **kwargs)
    state = state.set(force=force_fn(state.position, **kwargs))
    state = momentum_step(state, dt_2)

    return state

  return init_fn, step_fn


@dataclasses.dataclass
class BrownianState:
  """A tuple containing state information for Brownian dynamics.

  Attributes:
    position: The current position of the particles. An ndarray of floats with
      shape `[n, spatial_dimension]`.
    mass: The mass of particles. Will either be a float or an ndarray of floats
      with shape `[n]`.
    rng: The current state of the random number generator.
  """

  position: Array
  mass: Array | float
  rng: Array

  def set(self, **kwargs) -> 'BrownianState':
    return replace(self, **kwargs)


def brownian(
  energy_or_force: Callable[..., Array],
  shift: ShiftFn,
  dt: float | Array,
  kT: ArrayLike,
  gamma: float | Array = 0.1,
) -> Simulator[BrownianState]:
  """Simulation of Brownian dynamics.

  Simulates Brownian dynamics which are synonymous with the overdamped
  regime of Langevin dynamics. However, in this case we don't need to take into
  account velocity information and the dynamics simplify. Consequently, when
  Brownian dynamics can be used they will be faster than Langevin. Our
  implementation follows Carlon et al. [#carlon]_.

  Args:
    energy_or_force: A function that produces either an energy or a force from
      a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    gamma: A float specifying the friction coefficient between the particles
      and the solvent. The gamma here is the friction coefficient divided by
      the mass. For example, when the particles are 3 dimensional spheres
      gamma = 6 pi eta R/mass. See quantity.gamma_from_stokes_law_3d for detail.

  Returns:
    See above.

  .. rubric:: References
  .. [#carlon] E. Carlon, M. Laleman, S. Nomidis.
    "Molecular Dynamics Simulation." Lecture notes, KU Leuven, 2015.
  """

  force_fn = quantity.canonicalize_force(energy_or_force)

  def init_fn(
    key: Array, R: Array, mass: Array | float = f32(1), **unused_kwargs
  ) -> BrownianState:
    state = BrownianState(R, mass, key)
    return canonicalize_mass(state)

  def apply_fn(state: BrownianState, **kwargs) -> BrownianState:
    _dt = kwargs.pop('dt', dt)
    _kT = kwargs.pop('kT', kT)
    _gamma = kwargs.pop('gamma', gamma)

    R, mass, key = dataclasses.astuple(state)

    key, split = random.split(key)

    F = force_fn(R, **kwargs)
    xi = random.normal(split, R.shape, R.dtype)

    nu = f32(1) / (mass * _gamma)

    dR = F * _dt * nu + jnp.sqrt(f32(2) * _kT * _dt * nu) * xi
    R = shift(R, dR, **kwargs)

    return BrownianState(R, mass, key)  # pytype: disable=wrong-arg-count

  return init_fn, apply_fn


@dataclasses.dataclass
class NPTCSVRState:
  """State information for the isotropic NPT CSVR integrator.

  The isotropic box is parameterized by ``box_position`` such that
  ``box_position = log((V / V_0) ** (1 / 3))``. ``box_momentum`` is the
  momentum conjugate to this coordinate and ``box_mass`` is the piston mass.
  ``dUdV`` is the derivative of the potential with respect to an isotropic
  affine perturbation, evaluated at the current state. The state uses the
  complete particle momentum distribution unless ``fix_center_of_mass=True``.
  """

  position: Array
  momentum: Array
  force: Array
  mass: Array | float

  reference_box: Box
  box_position: Array
  box_momentum: Array
  box_mass: Array
  dUdV: Array
  potential_energy: Array
  rng: Array
  conserved_quantity: Array
  fix_center_of_mass: bool = dataclasses.static_field(
    default=False, kw_only=True
  )

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass

  @property
  def box(self) -> Array:
    """Get the current box from an NPT CSVR simulation."""
    dim = self.position.shape[1]
    ref = self.reference_box
    V_0 = quantity.volume(dim, ref)
    V = V_0 * jnp.exp(dim * self.box_position)
    return (V / V_0) ** (1 / dim) * ref

  def set(self, **kwargs) -> 'NPTCSVRState':
    return replace(self, **kwargs)


def npt_csvr(
  energy_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  pressure: float | Array,
  kT: ArrayLike,
  tau_p: float,
  tau_t: float,
  fix_center_of_mass: bool = False,
) -> Simulator[NPTCSVRState]:
  """Simulation in the isotropic NPT ensemble using CSVR.

  This is the isotropic Bussi-Zykova-Timan-Parrinello integrator [#bzp2009]_.
  By default the particle COM and total momentum are unconstrained. The
  particle momenta and the piston velocity are coupled to the same canonical
  velocity-rescaling thermostat, with ``3 * N + 1`` kinetic degrees of
  freedom.

  ``energy_fn`` must return a scalar potential energy and accept ``box`` and
  ``perturbation`` keyword arguments. ``perturbation=1 + eps`` is used to
  compute the derivative needed for the instantaneous pressure. The pressure
  is

  ``(2 * kinetic_energy - dUdV) / (3 * volume)``.

  Args:
    energy_fn: A function returning the scalar potential energy for particle
      positions of shape ``[n, 3]``.
    shift_fn: A function from ``space.periodic_general`` that displaces
      fractional positions by a physical displacement.
    dt: The integration timestep.
    pressure: The target external pressure. It can be overridden on a step by
      passing ``pressure=...`` to ``apply_fn``.
    kT: The target temperature in energy units. It can be overridden on a step
      by passing ``kT=...`` to ``apply_fn``.
    tau_p: The piston relaxation timescale. The piston mass is initialized as
      ``3 * N * kT * tau_p**2``.
    tau_t: The CSVR thermostat relaxation timescale.
    fix_center_of_mass: Remove COM momentum with ``3 * N - 2`` particle-plus-
      piston kinetic degrees of freedom, without recentering positions.
      The piston thermal correction and log-volume term then use ``2 * kT``.

  Returns:
    An ``(init_fn, apply_fn)`` pair.

  .. warning::
    This integrator couples a single global stochastic velocity rescaling to
    the system plus piston. Hence, there can be scenarios with slow
    equilibration.

  .. rubric:: References
  .. [#bzp2009] G. Bussi, T. Zykova-Timan, and M. Parrinello,
    "Isothermal-isobaric molecular dynamics using stochastic velocity
    rescaling," *J. Chem. Phys.* 130, 074101 (2009).
  """
  dt_2 = dt / 2

  def force_stress_fn(
    position: Array, box: Box, **kwargs
  ) -> Tuple[Array, Array, Array]:
    def U(position: Array, eps: Array) -> Array:
      return energy_fn(
        position,
        box=box,
        perturbation=jnp.asarray(1, dtype=position.dtype) + eps,
        **kwargs,
      )

    eps = jnp.zeros((), dtype=position.dtype)
    E, grads = value_and_grad(U, argnums=(0, 1))(position, eps)
    return E, -grads[0], grads[1]

  def modified_hamiltonian(
    potential_energy: Array,
    momentum: Array,
    mass: Array | float,
    box: Array,
    box_momentum: Array,
    box_mass: Array,
    _pressure: float | Array,
    _kT: ArrayLike,
  ) -> Array:
    volume = quantity.volume(3, box)
    kinetic = quantity.kinetic_energy(momentum=momentum, mass=mass)
    piston_kinetic = box_momentum**2 / (2 * box_mass)
    return (
      potential_energy
      + kinetic
      + piston_kinetic
      + _pressure * volume
      - (2 if fix_center_of_mass else 1) * _kT * jnp.log(volume)
    )

  def init_fn(
    key: Array,
    R: Array,
    box: Box,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    box_velocity: Array | float | None = None,
    **kwargs,
  ) -> NPTCSVRState:
    N, dim = R.shape
    if dim != 3:
      raise ValueError('npt_csvr currently supports only three dimensions.')

    _kT = kwargs.pop('kT', kT)
    _pressure = kwargs.pop('pressure', pressure)

    if jnp.isscalar(box) or jnp.ndim(box) == 0:
      # TODO(schsam): This is necessary because of JAX issue #5849.
      box = jnp.eye(dim, dtype=R.dtype) * box

    zero = jnp.zeros((), dtype=R.dtype)
    box_position = zero
    box_mass = jnp.asarray(3 * N, dtype=R.dtype) * _kT * tau_p**2
    box_momentum = zero
    potential_energy, force, dUdV = force_stress_fn(R, box, **kwargs)
    momentum_key, piston_key, state_key = random.split(key, 3)

    state = NPTCSVRState(
      R,
      tree_map(jnp.zeros_like, R),
      force,
      mass,
      box,
      box_position,
      box_momentum,
      box_mass,
      dUdV,
      potential_energy,
      state_key,
      zero,
      fix_center_of_mass=fix_center_of_mass,
    )
    state = canonicalize_mass(state)

    if momenta is None:
      momentum = jnp.sqrt(state.mass * _kT) * random.normal(
        momentum_key, R.shape, dtype=R.dtype
      )
      state = state.set(momentum=momentum)
    else:
      state = canonicalize_momenta(state, momenta)

    state = constrain_center_of_mass(state)

    if box_velocity is None:
      box_velocity = jnp.sqrt(_kT / box_mass) * random.normal(
        piston_key, dtype=R.dtype
      )
    else:
      box_velocity = jnp.asarray(box_velocity, dtype=R.dtype)

    state = state.set(
      box_momentum=box_mass * box_velocity,
    )
    H = modified_hamiltonian(
      state.potential_energy,
      state.momentum,
      state.mass,
      state.box,
      state.box_momentum,
      state.box_mass,
      _pressure,
      _kT,
    )
    return state.set(conserved_quantity=H)

  def csvr_update(state: NPTCSVRState, _kT: ArrayLike) -> NPTCSVRState:
    """Apply one exact CSVR half-step to particles and the piston."""
    next_key, normal_key, chi_square_key = random.split(state.rng, 3)
    dof = quantity.count_dof(state.position, fix_center_of_mass) + 1
    kinetic = quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)
    kinetic += state.box_momentum**2 / (2 * state.box_mass)
    kinetic = jnp.maximum(kinetic, jnp.finfo(state.position.dtype).tiny)
    mean_kinetic = 0.5 * dof * _kT
    c = jnp.exp(-dt / (2 * tau_t))
    r = random.normal(normal_key, dtype=state.position.dtype)
    S = 2 * random.gamma(
      chi_square_key, 0.5 * (dof - 1), dtype=state.position.dtype
    )
    ratio = (1 - c) * mean_kinetic / (dof * kinetic)
    alpha_squared = c + ratio * (S + r**2) + 2 * r * jnp.sqrt(c * ratio)
    sign_argument = r + jnp.sqrt(c / ratio)
    sign = jnp.where(sign_argument >= 0, 1.0, -1.0)
    alpha = sign * jnp.sqrt(jnp.maximum(alpha_squared, 0.0))
    return state.set(
      momentum=alpha * state.momentum,
      box_momentum=alpha * state.box_momentum,
      rng=next_key,
    )

  def piston_half_step(
    eta: Array,
    momentum: Array,
    force: Array,
    mass: Array | float,
    dUdV: Array,
    volume: Array,
    box_mass: Array,
    pressure: float | Array,
    kT: ArrayLike,
  ) -> Array:
    kinetic = quantity.kinetic_energy(momentum=momentum, mass=mass)
    internal_pressure = (2 * kinetic - dUdV) / (3 * volume)
    correction = (2 if fix_center_of_mass else 1) * kT
    eta_dot = 3 * (volume * (internal_pressure - pressure) + correction)
    eta = eta + eta_dot * dt_2 / box_mass
    eta += util.high_precision_sum(force * momentum / mass) * dt_2**2 / box_mass
    eta += util.high_precision_sum(force**2 / mass) * dt_2**3 / (3 * box_mass)
    return eta

  def nph_step(
    state: NPTCSVRState, _pressure: float | Array, _kT: ArrayLike, **kwargs
  ) -> NPTCSVRState:
    """Apply the finite-step NPH part and update its conserved quantity."""
    R, P, M, F = state.position, state.momentum, state.mass, state.force
    P_b, M_b = state.box_momentum, state.box_mass
    volume = quantity.volume(3, state.box)
    eta = P_b / M_b
    eta = piston_half_step(
      eta, P, F, M, state.dUdV, volume, M_b, _pressure, _kT
    )
    P = P + dt_2 * F
    if fix_center_of_mass:
      P = project_momentum(P, M)

    old_H = modified_hamiltonian(
      state.potential_energy,
      state.momentum,
      M,
      state.box,
      state.box_momentum,
      M_b,
      _pressure,
      _kT,
    )

    x = eta * dt
    R_b = state.box_position + x
    V_0 = quantity.volume(3, state.reference_box)
    volume = V_0 * jnp.exp(3 * R_b)
    box = (volume / V_0) ** (1 / 3) * state.reference_box
    R = shift_fn(R, dt * sinhx_x(x) * P / M, box=box, **kwargs)
    P = jnp.exp(-x) * P

    potential_energy, F, dUdV = force_stress_fn(R, box, **kwargs)
    volume = quantity.volume(3, box)
    eta = piston_half_step(eta, P, F, M, dUdV, volume, M_b, _pressure, _kT)
    P = P + dt_2 * F
    if fix_center_of_mass:
      P = project_momentum(P, M)
    P_b = M_b * eta

    new_H = modified_hamiltonian(
      potential_energy,
      P,
      M,
      box,
      P_b,
      M_b,
      _pressure,
      _kT,
    )
    return state.set(
      position=R,
      momentum=P,
      force=F,
      box_position=R_b,
      box_momentum=P_b,
      dUdV=dUdV,
      potential_energy=potential_energy,
      conserved_quantity=state.conserved_quantity + new_H - old_H,
    )

  def apply_fn(state: NPTCSVRState, **kwargs) -> NPTCSVRState:
    _kT = kwargs.pop('kT', kT)
    _pressure = kwargs.pop('pressure', pressure)
    state = csvr_update(state, _kT)
    state = nph_step(state, _pressure, _kT, **kwargs)
    return csvr_update(state, _kT)

  return init_fn, apply_fn


@dataclasses.dataclass
class NPTLangevinState:
  """State information for the unconstrained-COM NPT Langevin integrator.

  The isotropic box is parameterized by ``box_position`` such that
  ``box_position = log((V / V_0) ** (1 / 3))``. ``box_momentum`` is the
  momentum conjugate to this coordinate and ``box_mass`` is the piston mass.
  ``dUdV`` is the derivative of the potential with respect to an isotropic
  affine perturbation, evaluated at the current state. The state uses the
  complete particle momentum distribution; no center-of-mass projection is
  applied.
  """

  position: Array
  momentum: Array
  force: Array
  mass: Array | float

  reference_box: Box
  box_position: Array
  box_momentum: Array
  box_mass: Array
  dUdV: Array
  potential_energy: Array
  rng: Array
  conserved_quantity: Array

  @property
  def velocity(self) -> Array:
    return self.momentum / self.mass

  @property
  def box(self) -> Array:
    """Get the current box from an NPT Langevin simulation."""
    dim = self.position.shape[1]
    ref = self.reference_box
    V_0 = quantity.volume(dim, ref)
    V = V_0 * jnp.exp(dim * self.box_position)
    return (V / V_0) ** (1 / dim) * ref

  def set(self, **kwargs) -> 'NPTLangevinState':
    return replace(self, **kwargs)


def npt_langevin(
  energy_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  pressure: float | Array,
  kT: ArrayLike,
  tau_p: float,
  gamma: float = 0.1,
) -> Simulator[NPTLangevinState]:
  """Simulation in the unconstrained-COM NPT ensemble using Langevin.

  This combines the isotropic Bussi-Zykova-Timan-Parrinello NPH propagator
  [#bussi2009]_ with independent Langevin updates of the particle and piston
  momenta. The particle center of mass and total momentum are unconstrained.

  ``energy_fn`` must return a scalar potential energy and accept ``box`` and
  ``perturbation`` keyword arguments. ``perturbation=1 + eps`` is used to
  compute the derivative needed for the instantaneous pressure. The pressure
  is

  ``(2 * kinetic_energy - dUdV) / (3 * volume)``.

  Args:
    energy_fn: A function returning the scalar potential energy for particle
      positions of shape ``[n, 3]``.
    shift_fn: A function from ``space.periodic_general`` that displaces
      fractional positions by a physical displacement.
    dt: The integration timestep.
    pressure: The target external pressure. It can be overridden on a step by
      passing ``pressure=...`` to ``apply_fn``.
    kT: The target temperature in energy units. It can be overridden on a step
      by passing ``kT=...`` to ``apply_fn``.
    tau_p: The piston relaxation timescale. The piston mass is initialized as
      ``3 * N * kT * tau_p**2``.
    gamma: The Langevin friction coefficient for particles and piston.

  Returns:
    An ``(init_fn, apply_fn)`` pair.

  .. rubric:: References
  .. [#bussi2009] G. Bussi, T. Zykova-Timan, and M. Parrinello,
    "Isothermal-isobaric molecular dynamics using stochastic velocity
    rescaling," *J. Chem. Phys.* 130, 074101 (2009).
  """
  dt_2 = dt / 2

  def force_stress_fn(
    position: Array, box: Box, **kwargs
  ) -> Tuple[Array, Array, Array]:
    def U(position: Array, eps: Array) -> Array:
      return energy_fn(
        position,
        box=box,
        perturbation=jnp.asarray(1, dtype=position.dtype) + eps,
        **kwargs,
      )

    eps = jnp.zeros((), dtype=position.dtype)
    E, grads = value_and_grad(U, argnums=(0, 1))(position, eps)
    return E, -grads[0], grads[1]

  def modified_hamiltonian(
    potential_energy: Array,
    momentum: Array,
    mass: Array | float,
    box: Array,
    box_momentum: Array,
    box_mass: Array,
    _pressure: float | Array,
    _kT: ArrayLike,
  ) -> Array:
    volume = quantity.volume(3, box)
    kinetic = quantity.kinetic_energy(momentum=momentum, mass=mass)
    piston_kinetic = box_momentum**2 / (2 * box_mass)
    return (
      potential_energy
      + kinetic
      + piston_kinetic
      + _pressure * volume
      - _kT * jnp.log(volume)
    )

  def init_fn(
    key: Array,
    R: Array,
    box: Box,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    box_velocity: Array | float | None = None,
    **kwargs,
  ) -> NPTLangevinState:
    N, dim = R.shape
    if dim != 3:
      raise ValueError('npt_langevin currently supports only three dimensions.')

    _kT = kwargs.pop('kT', kT)
    _pressure = kwargs.pop('pressure', pressure)

    if jnp.isscalar(box) or jnp.ndim(box) == 0:
      # TODO(schsam): This is necessary because of JAX issue #5849.
      box = jnp.eye(dim, dtype=R.dtype) * box

    zero = jnp.zeros((), dtype=R.dtype)
    box_position = zero
    box_mass = jnp.asarray(3 * N, dtype=R.dtype) * _kT * tau_p**2
    box_momentum = zero
    potential_energy, force, dUdV = force_stress_fn(R, box, **kwargs)
    momentum_key, piston_key, state_key = random.split(key, 3)

    state = NPTLangevinState(
      R,
      tree_map(jnp.zeros_like, R),
      force,
      mass,
      box,
      box_position,
      box_momentum,
      box_mass,
      dUdV,
      potential_energy,
      state_key,
      zero,
    )
    state = canonicalize_mass(state)

    if momenta is None:
      momentum = jnp.sqrt(state.mass * _kT) * random.normal(
        momentum_key, R.shape, dtype=R.dtype
      )
      state = state.set(momentum=momentum)
    else:
      state = canonicalize_momenta(state, momenta)

    if box_velocity is None:
      box_velocity = jnp.sqrt(_kT / box_mass) * random.normal(
        piston_key, dtype=R.dtype
      )
    else:
      box_velocity = jnp.asarray(box_velocity, dtype=R.dtype)

    state = state.set(
      box_momentum=box_mass * box_velocity,
    )
    H = modified_hamiltonian(
      state.potential_energy,
      state.momentum,
      state.mass,
      state.box,
      state.box_momentum,
      state.box_mass,
      _pressure,
      _kT,
    )
    return state.set(conserved_quantity=H)

  def langevin_update(
    state: NPTLangevinState, _kT: ArrayLike
  ) -> NPTLangevinState:
    """Apply one exact Langevin half-step to particles and the piston."""
    next_key, momentum_key, piston_key = random.split(state.rng, 3)
    c = jnp.exp(-gamma * dt_2)
    variance = _kT * (1 - c**2)
    return state.set(
      momentum=c * state.momentum
      + jnp.sqrt(variance * state.mass)
      * random.normal(momentum_key, state.momentum.shape, state.momentum.dtype),
      box_momentum=c * state.box_momentum
      + jnp.sqrt(variance * state.box_mass)
      * random.normal(piston_key, dtype=state.position.dtype),
      rng=next_key,
    )

  def piston_half_step(
    eta: Array,
    momentum: Array,
    force: Array,
    mass: Array | float,
    dUdV: Array,
    volume: Array,
    box_mass: Array,
    pressure: float | Array,
    kT: ArrayLike,
  ) -> Array:
    kinetic = quantity.kinetic_energy(momentum=momentum, mass=mass)
    internal_pressure = (2 * kinetic - dUdV) / (3 * volume)
    eta_dot = 3 * (volume * (internal_pressure - pressure) + kT)
    eta = eta + eta_dot * dt_2 / box_mass
    eta += util.high_precision_sum(force * momentum / mass) * dt_2**2 / box_mass
    eta += util.high_precision_sum(force**2 / mass) * dt_2**3 / (3 * box_mass)
    return eta

  def nph_step(
    state: NPTLangevinState, _pressure: float | Array, _kT: ArrayLike, **kwargs
  ) -> NPTLangevinState:
    """Apply the finite-step NPH part and update its conserved quantity."""
    R, P, M, F = state.position, state.momentum, state.mass, state.force
    P_b, M_b = state.box_momentum, state.box_mass
    volume = quantity.volume(3, state.box)
    eta = P_b / M_b
    eta = piston_half_step(
      eta, P, F, M, state.dUdV, volume, M_b, _pressure, _kT
    )
    P = P + dt_2 * F

    old_H = modified_hamiltonian(
      state.potential_energy,
      state.momentum,
      M,
      state.box,
      state.box_momentum,
      M_b,
      _pressure,
      _kT,
    )

    x = eta * dt
    R_b = state.box_position + x
    V_0 = quantity.volume(3, state.reference_box)
    volume = V_0 * jnp.exp(3 * R_b)
    box = (volume / V_0) ** (1 / 3) * state.reference_box
    R = shift_fn(R, dt * sinhx_x(x) * P / M, box=box, **kwargs)
    P = jnp.exp(-x) * P

    potential_energy, F, dUdV = force_stress_fn(R, box, **kwargs)
    volume = quantity.volume(3, box)
    eta = piston_half_step(eta, P, F, M, dUdV, volume, M_b, _pressure, _kT)
    P = P + dt_2 * F
    P_b = M_b * eta

    new_H = modified_hamiltonian(
      potential_energy,
      P,
      M,
      box,
      P_b,
      M_b,
      _pressure,
      _kT,
    )
    return state.set(
      position=R,
      momentum=P,
      force=F,
      box_position=R_b,
      box_momentum=P_b,
      dUdV=dUdV,
      potential_energy=potential_energy,
      conserved_quantity=state.conserved_quantity + new_H - old_H,
    )

  def apply_fn(state: NPTLangevinState, **kwargs) -> NPTLangevinState:
    _kT = kwargs.pop('kT', kT)
    _pressure = kwargs.pop('pressure', pressure)
    state = langevin_update(state, _kT)
    state = nph_step(state, _pressure, _kT, **kwargs)
    return langevin_update(state, _kT)

  return init_fn, apply_fn


"""Experimental Simulations.


Below are simulation environments whose implementation is somewhat
experimental / preliminary. These environments might not be as ergonomic
as the more polished environments above.
"""


@dataclasses.dataclass
class SwapMCState:
  """A struct containing state information about a Hybrid Swap MC simulation.

  Attributes:
    md: A NVTNoseHooverState containing continuous molecular dynamics data.
    sigma: An `[n,]` array of particle radii.
    key: A JAX PRGNKey used for random number generation.
    neighbor: A NeighborList for the system.
  """

  md: NVTNoseHooverState
  sigma: Array
  key: Array
  neighbor: partition.NeighborList

  def set(self, **kwargs) -> 'SwapMCState':
    return replace(self, **kwargs)


# pytype: disable=wrong-arg-count
# pytype: disable=wrong-keyword-args
def hybrid_swap_mc(
  space_fns: space.Space,
  energy_fn: Callable[[Array, Array], Array],
  neighbor_fn: partition.NeighborFn,
  dt: float | Array,
  kT: ArrayLike,
  t_md: float,
  N_swap: int,
  sigma_fn: Callable[[Array, Array], Array] | None = None,
) -> Simulator[SwapMCState]:
  """Simulation of Hybrid Swap Monte-Carlo.

  This code simulates the hybrid Swap Monte Carlo algorithm introduced in
  Berthier et al. [#berthier]_
  Here an NVT simulation is performed for `t_md` time and then `N_swap` MC
  moves are performed that swap the radii of randomly chosen particles. The
  random swaps are accepted with Metropolis-Hastings step. Each call to the
  step function runs molecular dynamics for `t_md` and then performs the swaps.

  Note that this code doesn't feature some of the convenience functions in the
  other simulations. In particular, there is no support for dynamics keyword
  arguments and the energy function must be a simple callable of two variables:
  the distance between adjacent particles and the diameter of the particles.
  If you want support for a better notion of potential or dynamic keyword
  arguments, please file an issue!

  Args:
    space_fns: A tuple of a displacement function and a shift function defined
      in `space.py`.
    energy_fn: A function that computes the energy between one pair of
      particles as a function of the distance between the particles and the
      diameter. This function should not have been passed to `smap.xxx`.
    neighbor_fn: A function to construct neighbor lists outlined in
      `partition.py`.
    dt: The timestep used for the continuous time MD portion of the simulation.
    kT: The temperature of heat bath that the system is coupled to during MD.
    t_md: The time of each MD block.
    N_swap: The number of swapping moves between MD blocks.
    sigma_fn: An optional function for combining radii if they are to be
      non-additive.

  Returns:
    See above.

  .. rubric:: References
  .. [#berthier] L. Berthier, E. Flenner, C. J. Fullerton, C. Scalliet, and M. Singh.
    "Efficient swap algorithms for molecular dynamics simulations of
    equilibrium supercooled liquids", J. Stat. Mech. (2019) 064004
  """
  displacement_fn, shift_fn = space_fns
  metric_fn = space.metric(displacement_fn)
  nbr_metric_fn = space.map_neighbor(metric_fn)

  md_steps = int(t_md // dt)

  # Canonicalize the argument names to be dr and sigma.
  wrapped_energy_fn = lambda dr, sigma: energy_fn(dr, sigma)
  # Bind to a new name so the non-None narrowing holds inside closures.
  combine_sigma = (
    sigma_fn if sigma_fn is not None else lambda si, sj: 0.5 * (si + sj)
  )
  nbr_energy_fn = smap.pair_neighbor_list(
    wrapped_energy_fn, metric_fn, sigma=combine_sigma
  )

  nvt_init_fn, nvt_step_fn = nvt_nose_hoover(
    nbr_energy_fn, shift_fn, dt, kT=kT, chain_length=3
  )

  def init_fn(
    key: Array,
    position: Array,
    sigma: Array,
    nbrs: partition.NeighborList | None = None,
  ) -> SwapMCState:
    key, sim_key = random.split(key)
    nbrs = neighbor_fn(position, nbrs)  # pytype: disable=wrong-arg-count
    md_state = nvt_init_fn(sim_key, position, neighbor=nbrs, sigma=sigma)
    return SwapMCState(
      md_state, sigma, key, nbrs
    )  # pytype: disable=wrong-arg-count

  def md_step_fn(i: Array, state: SwapMCState) -> SwapMCState:
    md, sigma, key, nbrs = dataclasses.unpack(state)
    md = nvt_step_fn(
      md, neighbor=nbrs, sigma=sigma
    )  # pytype: disable=wrong-keyword-args
    nbrs = neighbor_fn(md.position, nbrs)
    return SwapMCState(md, sigma, key, nbrs)  # pytype: disable=wrong-arg-count

  def swap_step_fn(i: Array, state: SwapMCState) -> SwapMCState:
    md, sigma, key, nbrs = dataclasses.unpack(state)

    N = md.position.shape[0]

    # Swap a random pair of particle radii.
    key, particle_key, accept_key = random.split(key, 3)
    ij = random.randint(particle_key, (2,), jnp.array(0), jnp.array(N))
    new_sigma = sigma.at[ij].set([sigma[ij[1]], sigma[ij[0]]])

    # Collect neighborhoods around the two swapped particles.
    nbrs_ij = nbrs.idx[ij]
    R_ij = md.position[ij]
    R_neigh = md.position[nbrs_ij]

    sigma_ij = sigma[ij][:, None]
    sigma_neigh = sigma[nbrs_ij]

    new_sigma_ij = new_sigma[ij][:, None]
    new_sigma_neigh = new_sigma[nbrs_ij]

    dR = nbr_metric_fn(R_ij, R_neigh)

    # Compute the energy before the swap.
    energy = energy_fn(dR, combine_sigma(sigma_ij, sigma_neigh))
    energy = jnp.sum(energy * (nbrs_ij < N))

    # Compute the energy after the swap.
    new_energy = energy_fn(dR, combine_sigma(new_sigma_ij, new_sigma_neigh))
    new_energy = jnp.sum(new_energy * (nbrs_ij < N))

    # Accept or reject with a metropolis probability.
    p = random.uniform(accept_key, ())
    accept_prob = jnp.minimum(1, jnp.exp(-(new_energy - energy) / kT))
    sigma = jnp.where(p < accept_prob, new_sigma, sigma)

    return SwapMCState(md, sigma, key, nbrs)  # pytype: disable=wrong-arg-count

  def block_fn(state: SwapMCState) -> SwapMCState:
    state = lax.fori_loop(0, md_steps, md_step_fn, state)
    state = lax.fori_loop(0, N_swap, swap_step_fn, state)
    return state

  return init_fn, block_fn


# pytype: enable=wrong-arg-count
# pytype: enable=wrong-keyword-args


def temp_rescale(
  energy_or_force_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  kT: ArrayLike,
  window: float,
  fraction: float,
  fix_center_of_mass: bool = False,
  **sim_kwargs,
) -> Simulator[NVEState]:
  """Simulation using explicit velocity rescaling.

  Rescale the velocities of atoms explicitly so that the desired temperature is
  reached [#woodcock71]_.

  Args:
    energy_or_force_fn: A function that produces either an energy or a force
      from a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    window: Floating point number specifying the temperature window outside which
      rescaling is performed. Measured in units of `kT`.
    fraction: Floating point number which determines the amount of rescaling
      applied to the velocities. Takes values from 0.0-1.0.
    fix_center_of_mass: Remove COM momentum and use the internal temperature.
  Returns:
    See above.

  .. rubric:: References
  .. [#woodcock71] Woodcock, L. V.
    "ISOTHERMAL MOLECULAR DYNAMICS CALCULATIONS FOR LIQUID SALTS."
    Chem. Phys. Lett. 1971, 10, 257–261.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)

  def velocity_rescale(
    state: NVEState, window: float, fraction: float, kT: ArrayLike
  ) -> NVEState:
    """Rescale the momentum if the the difference between current and target
    temperature is more than the window"""
    kT_current = temperature(state)
    cond = jnp.abs(kT_current - kT) > window
    kT_target = kT_current - fraction * (kT_current - kT)
    lam = jnp.where(cond, jnp.sqrt(kT_target / kT_current), 1)
    new_momentum = tree_map(lambda p: p * lam, state.momentum)
    return state.set(momentum=new_momentum)

  def init_fn(
    key: Array,
    R: Array,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    **kwargs,
  ) -> NVEState:
    # Reuse the NVEState dataclass
    state = NVEState(
      R,
      tree_map(jnp.zeros_like, R),
      force_fn(R, **kwargs),
      mass,
      fix_center_of_mass=fix_center_of_mass,
    )
    state = canonicalize_mass(state)
    if momenta is None:
      state = initialize_momenta(state, key, kT)
    else:
      state = canonicalize_momenta(state, momenta)
    return constrain_center_of_mass(state)

  def apply_fn(state: NVEState, **kwargs) -> NVEState:
    # Rescaling is undefined at zero kinetic energy; forces can restart motion.
    state = lax.cond(
      kinetic_energy(state) > 0,
      lambda s: velocity_rescale(s, window, fraction, kT),
      lambda s: s,
      state,
    )
    state = velocity_verlet(force_fn, shift_fn, dt, state, **kwargs)
    return state

  return init_fn, apply_fn


def temp_berendsen(
  energy_or_force_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  kT: ArrayLike,
  tau: float | Array,
  fix_center_of_mass: bool = False,
  **sim_kwargs,
) -> Simulator[NVEState]:
  """Simulation using the Berendsen thermostat.

  Berendsen (weak coupling) thermostat rescales the velocities of atoms such
  that the desired temperature is reached. This rescaling is performed at each
  timestep (dt) and the rescaling factor is calculated using
  Eq.10 Berendsen et al. [#berendsen84]_.

  Args:
    energy_or_force_fn: A function that produces either an energy or a force
      from a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    tau: A floating point number determining how fast the temperature
      is relaxed during the simulation. Measured in units of `dt`.
    fix_center_of_mass: Remove COM momentum and use the internal temperature.
  Returns:
    See above.

  .. rubric:: References
  .. [#berendsen84] H. J. C. Berendsen, J. P. M. Postma, W. F. van Gunsteren, A. DiNola, J. R. Haak.
    "Molecular dynamics with coupling to an external bath."
    J. Chem. Phys. 15 October 1984; 81 (8): 3684-3690.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)

  def berendsen_update(
    state: NVEState, tau: float | Array, kT: ArrayLike, dt: float | Array
  ) -> NVEState:
    """Rescaling the momentum of the particle by the factor lam."""
    _kT = temperature(state)
    lam = jnp.sqrt(1 + ((dt / tau) * ((kT / _kT) - 1)))
    new_momentum = tree_map(lambda p: p * lam, state.momentum)
    return state.set(momentum=new_momentum)

  def init_fn(
    key: Array,
    R: Array,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    **kwargs,
  ) -> NVEState:
    # Reuse the NVEState dataclass
    state = NVEState(
      R,
      tree_map(jnp.zeros_like, R),
      force_fn(R, **kwargs),
      mass,
      fix_center_of_mass=fix_center_of_mass,
    )
    state = canonicalize_mass(state)
    if momenta is None:
      state = initialize_momenta(state, key, kT)
    else:
      state = canonicalize_momenta(state, momenta)
    return constrain_center_of_mass(state)

  def apply_fn(state: NVEState, **kwargs) -> NVEState:
    # Rescaling is undefined at zero kinetic energy; forces can restart motion.
    state = lax.cond(
      kinetic_energy(state) > 0,
      lambda s: berendsen_update(s, tau, kT, dt),
      lambda s: s,
      state,
    )
    state = velocity_verlet(force_fn, shift_fn, dt, state, **kwargs)
    return state

  return init_fn, apply_fn


def nvk(
  energy_or_force_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  kT: ArrayLike,
  fix_center_of_mass: bool = False,
  **sim_kwargs,
) -> Simulator[NVEState]:
  """Simulation in the NVK (isokinetic) ensemble using the Gaussian thermostat.

  Samples from the isokinetic ensemble in which the number of particles (N),
  the system volume (V), and the kinetic energy (K) are held constant. A
  Gaussian thermostat is used for the integration and the kinetic energy is
  held constant during the simulation. The implementation follows the steps
  described in [#minary2003]_ and [#zhang97]_. See section 4(B) equation
  4.12-4.17 in [#minary2003]_ for detailed description.

  Args:
    energy_or_force_fn: A function that produces either an energy or a force
      from a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    fix_center_of_mass: Remove COM momentum without recentering positions.
  Returns:
    See above.

  .. rubric:: References
  .. [#minary2003] Minary, Peter and Martyna, Glenn J. and Tuckerman, Mark E.
    "Algorithms and novel applications based on the isokinetic ensemble. I.
    Biophysical and path integral molecular dynamics"
    J. Chem. Phys., Vol. 118, No. 6, 8 February 2003.
  .. [#zhang97] Zhang, Fei.
    "Operator-splitting integrators for constant-temperature molecular dynamics"
    J. Chem. Phys. 106, 6102–6106 (1997).
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)
  dt_2 = f32(dt / 2)

  def momentum_update(state: NVEState, KE: Array | float) -> NVEState:
    # eps to avoid edge cases when forces are zero
    eps = 1e-16

    # Equation 4.13 to compute a and b
    update_fn = lambda f, p, m: f * p / m
    a = (
      util.high_precision_sum(
        update_fn(state.force, state.momentum, state.mass)
      )
      + eps
    )
    b = (
      util.high_precision_sum(update_fn(state.force, state.force, state.mass))
      + eps
    )
    a /= 2.0 * KE
    b /= 2.0 * KE

    # Equation 4.12 to compute s(t) and s_dot(t)
    b_sqrt = jnp.sqrt(b)
    s_t = ((a / b) * (jnp.cosh(dt_2 * b_sqrt) - 1.0)) + jnp.sinh(
      dt_2 * b_sqrt
    ) / b_sqrt
    s_dot_t = (b_sqrt * (a / b) * jnp.sinh(dt_2 * b_sqrt)) + jnp.cosh(
      dt_2 * b_sqrt
    )

    # Get the new momentum using Equation 4.15
    new_momentum = tree_map(
      lambda p, f, s, sdot: (p + f * s) / sdot,
      state.momentum,
      state.force,
      s_t,
      s_dot_t,
    )
    return constrain_center_of_mass(state.set(momentum=new_momentum))

  def position_update(
    state: NVEState, shift_fn: Callable, **kwargs
  ) -> NVEState:
    if isinstance(shift_fn, Callable):
      shift_fn = tree_map(lambda r: shift_fn, state.position)
    # Get the new positions using Equation 4.16 (Should read r = r + dt * p / m)
    new_position = tree_map(
      lambda s_fn, r, v: s_fn(r, dt * v, **kwargs),
      shift_fn,
      state.position,
      state.velocity,
    )
    return state.set(position=new_position)

  def init_fn(
    key: Array,
    R: Array,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    **kwargs,
  ) -> NVEState:
    _kT = kwargs.pop('kT', kT)
    key, split = random.split(key)
    # Reuse the NVEState dataclass
    state = NVEState(
      R,
      tree_map(jnp.zeros_like, R),
      force_fn(R, **kwargs),
      mass,
      fix_center_of_mass=fix_center_of_mass,
    )
    state = canonicalize_mass(state)
    if momenta is None:
      state = initialize_momenta(state, split, _kT)
    else:
      state = canonicalize_momenta(state, momenta)
    return constrain_center_of_mass(state)

  def apply_fn(state: NVEState, **kwargs) -> NVEState:
    _KE = kinetic_energy(state)
    state = momentum_update(state, _KE)
    state = position_update(state, shift_fn)
    state = state.set(force=force_fn(state.position, **kwargs))
    state = momentum_update(state, _KE)
    return state

  return init_fn, apply_fn


def temp_csvr(
  energy_or_force_fn: Callable[..., Array],
  shift_fn: ShiftFn,
  dt: float | Array,
  kT: ArrayLike,
  tau: float | Array,
  fix_center_of_mass: bool = False,
  **sim_kwargs,
) -> Simulator[NVTLangevinState]:
  """Simulation using the canonical sampling through velocity rescaling (CSVR) thermostat.

  Samples from the canonical ensemble in which the number of particles (N),
  the system volume (V), and the temperature (T) are held constant. The CSVR
  algorithm samples the canonical distribution by rescaling the velocities
  by an appropriately chosen random factor. At each timestep (dt) the rescaling
  takes place and the rescaling factor is calculated using Eq. A7 of
  Bussi et al. [#bussi2007]_. CSVR updates to the velocity are stochastic in
  nature and unlike the Berendsen thermostat it samples the true canonical
  distribution [#Braun2018]_.

  Args:
    energy_or_force_fn: A function that produces either an energy or a force
      from a set of particle positions specified as an ndarray of shape
      `[n, spatial_dimension]`.
    shift_fn: A function that displaces positions, `R`, by an amount `dR`.
      Both `R` and `dR` should be ndarrays of shape `[n, spatial_dimension]`.
    dt: Floating point number specifying the timescale (step size) of the
      simulation.
    kT: Floating point number specifying the temperature in units of Boltzmann
      constant. To update the temperature dynamically during a simulation one
      should pass `kT` as a keyword argument to the step function.
    tau: A floating point number determining how fast the temperature
      is relaxed during the simulation. Measured in units of `dt`.
    fix_center_of_mass: Remove COM momentum and exclude translation from
      the kinetic-energy distribution sampled by the thermostat.
  Returns:
    See above.

  .. rubric:: References
  .. [#bussi2007] Bussi G, Donadio D, Parrinello M.
    "Canonical sampling through velocity rescaling."
    The Journal of chemical physics, 126(1), 014101.
  .. [#Braun2018] Efrem Braun, Seyed Mohamad Moosavi, and Berend Smit.
    "Anomalous Effects of Velocity Rescaling Algorithms: The Flying Ice Cube Effect Revisited."
    Journal of Chemical Theory and Computation 2018 14 (10), 5262-5272.
  """
  force_fn = quantity.canonicalize_force(energy_or_force_fn)
  dt = f32(dt)

  def csvr_update(
    state: NVTLangevinState,
    tau: float | Array,
    kT: ArrayLike,
    dt: float | Array,
  ) -> NVTLangevinState:
    """Update the momentum by an scaling factor as described by
    Eq.A7 Bussi et al. [#bussi2007]_"""
    next_key, normal_key, chi_square_key = random.split(state.rng, 3)
    dof = (
      quantity.count_dof(state.position, True)
      if fix_center_of_mass
      else quantity.count_dof(state.position)
    )

    _kT = temperature(state)

    KE_old = dof * _kT / 2
    KE_new = dof * kT / 2

    dtype = tree_flatten(state.position)[0][0].dtype
    r1 = random.normal(normal_key, dtype=dtype)
    r2 = (
      2 * random.gamma(chi_square_key, 0.5 * (dof - 1), dtype=dtype)
      if dof > 1
      else 0
    )

    c1 = jnp.exp(-dt / tau)
    c2 = (1 - c1) * KE_new / KE_old / dof

    scale = c1 + (c2 * ((r1 * r1) + r2)) + (2 * r1 * jnp.sqrt(c1 * c2))
    lam = jnp.sqrt(jnp.maximum(scale, 0))

    new_momentum = tree_map(lambda p: p * lam, state.momentum)
    return state.set(momentum=new_momentum, rng=next_key)

  def init_fn(
    key: Array,
    R: Array,
    mass: Array | float = f32(1.0),
    momenta: Array | None = None,
    **kwargs,
  ) -> NVTLangevinState:
    _kT = kwargs.pop('kT', kT)
    key, split = random.split(key)
    # Reuse the NVTLangevinState dataclass
    state = NVTLangevinState(
      R,
      tree_map(jnp.zeros_like, R),
      force_fn(R, **kwargs),
      mass,
      key,
      fix_center_of_mass=fix_center_of_mass,
    )
    state = canonicalize_mass(state)
    if momenta is None:
      state = initialize_momenta(state, split, _kT)
    else:
      state = canonicalize_momenta(state, momenta)
    return constrain_center_of_mass(state)

  def apply_fn(state: NVTLangevinState, **kwargs) -> NVTLangevinState:
    # Rescaling is undefined at zero kinetic energy; forces can restart motion.
    # Same guard as i-PI's ThermoSVR.step, lines 508-510:
    # https://github.com/i-pi/i-pi/blob/e1460fef7cb889472324c47b644a6f8340a474e2/ipi/engine/thermostats.py#L508-L510
    state = lax.cond(
      kinetic_energy(state) > 0,
      lambda s: csvr_update(s, tau, kT, dt),
      lambda s: s,
      state,
    )
    state = velocity_verlet(force_fn, shift_fn, dt, state, **kwargs)
    return state

  return init_fn, apply_fn
