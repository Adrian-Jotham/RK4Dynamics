# Lesson 1 — Quadrotor Dynamics & RK4

**Goal.** Implement a Crazyflie flight simulator: given the rotor commands, march
the drone's state forward in time. You will write three small pieces of code and a
test will tell you when the physics is right. Along the way you'll meet the four
template-metaprogramming idioms that the entire `learning_to_fly` codebase is
built on.

By the end, `./build.sh` prints **ALL CHECKS PASSED** and you can plot your drone
hovering and climbing.

---

## 0. The mental model

A simulator answers one question, over and over:

> Given the current **state** `x` and the **control input** `u`, what is the state
> a tiny moment `dt` later?

Physics gives us the *rate of change* `xdot = f(x, u)` (the **dynamics**). To get
`x` at the next step we **integrate** that rate (the **RK4** integrator). So the
whole simulator is just:

```
x_next = integrate(f, x, u, dt)
```

Two things to build: `f` (dynamics.h) and `integrate` (integrators.h). Plus a
little glue so the integrator can do arithmetic on a whole state (state_ops.h).

### The state of a quadrotor (17 numbers)

| component        | size | meaning                                   |
|------------------|------|-------------------------------------------|
| position         | 3    | where it is, world frame [m]              |
| orientation      | 4    | a **quaternion** `[w,x,y,z]`, world←body  |
| linear_velocity  | 3    | how fast it moves, world frame [m/s]      |
| angular_velocity | 3    | body-frame spin rate ω [rad/s]            |
| rpm              | 4    | the **actual** speed of each motor        |

The first 13 are the rigid body. The last 4 model the fact that a real motor
can't change speed instantly — it *lags* the command. That lag is why the state
carries `rpm` separately from the command `u`.

---

## 1. Idiom #1 — *T genericity* (open `quadsim/math.h`)

Look at any helper, e.g. `cross_product`. It is `template <typename T>`. Nothing
in the math layer says `float` or `double`. The real project **trains in `float`**
on a microcontroller and **validates in `double`** on a workstation, running the
*exact same code*. That is only possible because `T` is a parameter.

> **Takeaway:** the scalar type is a knob, not a hard-coded choice. You'll thread
> `T` through everything you write today. Our test instantiates everything with
> `double`.

`math.h` is given to you in full — skim `vec::` (vectors) and `quat::`
(quaternions). You'll call these from the dynamics.

---

## 2. Idiom #2 — *the component stack* (open `quadsim/state.h`)

Notice the state is **not** one big struct. There is a small `StateBase` (the 13
rigid-body numbers) and then:

```cpp
template <typename T_T, typename T_NEXT_COMPONENT>
struct StateRotors : T_NEXT_COMPONENT {       // inherits the layer below
    static constexpr int DIM = NEXT_COMPONENT::DIM + 4;
    T rpm[4];                                  // adds its own 4 numbers
};
```

`StateRotors` *inherits from* its `NEXT_COMPONENT` and adds four `rpm` fields. So
`StateRotorsFull<T> = StateRotors<T, StateBase<T>>` is a compile-time "stack":

```
StateRotors (rpm[4])
   └── StateBase (position, orientation, linear_velocity, angular_velocity)
```

Each layer publishes a `static constexpr int DIM` and a `REQUIRES_INTEGRATION`
flag. Later lessons will push more layers on top (action history, random
disturbances) **without changing the integrator** — that's the payoff.

> **Why this matters:** to add or scale a whole state, you handle *your* fields
> and delegate the rest to the base with a `static_cast<NEXT&>(...)`. That is
> exactly TODO #1.

---

## 3. TODO #1 — state arithmetic (`quadsim/state_ops.h`)

RK4 needs to compute things like `k1 * dt` and `x + k2` where `k1`, `x` are whole
*states*. Teach the compiler how, by writing **one overload per component**:

```
scalar_multiply(device, in, scalar, out)              out = in * scalar
scalar_multiply_accumulate(device, in, scalar, out)   out += in * scalar
add_accumulate(device, in, out)                        out += in
```

Each has **two overloads**:

- **Base case** — `StateBase<T>`: loop the three 3-vectors (`position`,
  `linear_velocity`, `angular_velocity`) and don't forget the **4**-entry
  `orientation`.
- **Recursive case** — `StateRotors<T, NEXT>`: *first* forward to the base, then
  do the 4 `rpm` entries:

  ```cpp
  scalar_multiply(device, static_cast<const NEXT&>(in), scalar,
                  static_cast<NEXT&>(out));   // handle everything below me
  for (int i = 0; i < 4; i++) out.rpm[i] = scalar * in.rpm[i];  // then my layer
  ```

This is **compile-time recursion through the type system** — no `if`, no virtual
calls. The cast picks the base-class overload; overload resolution does the rest.

Reference (look only if stuck): `operations_generic.h` lines 20–114.

> ✅ Checkpoint: this file has no observable behavior yet, but it must compile.
> `./build.sh` should still build. (The "hover" check may pass trivially because
> nothing moves yet — ignore it until RK4 is done.)

---

## 4. Idiom #3 — *the SPEC* (skim `quadsim/parameters.h` & `quadrotor.h`)

How does one `step()` function work for any vehicle, precision, and state layout?
Everything it needs is bundled into a single template parameter, `SPEC`:

```cpp
template <typename T_T, typename T_PARAMETERS, typename T_STATE>
struct Specification { using T = T_T; using PARAMETERS = ...; using STATE = ...; };
```

Functions take `Quadrotor<SPEC>` and pull pieces out with `typename SPEC::T`,
`typename SPEC::STATE`, etc. Swap the SPEC → swap the whole simulator, no code
edits. The Crazyflie constants in `parameters.h` are **identical** to the real
`crazy_flie.h` (mass 0.027 kg, thrust = `3.16e-10·rpm²`, etc.).

You don't edit these two files — just understand that `parameters.h` is the data
and `quadrotor.h` is the glue (`step()` + `post_integration()`).

---

## 5. TODO #2 — the equations of motion (`quadsim/dynamics.h`)

This is the physics. Implement `multirotor_dynamics`: read a state, write its
time-derivative `state_change`. There are two overloads (same component pattern as
TODO #1).

### 5a. Rigid body — `multirotor_dynamics(StateBase<T>& ...)`

Here `action` is the **4 actual rotor speeds** (rpm), not the normalized command.

**A. Sum forces & torques over the 4 rotors** (body frame). For each rotor `i`:

- thrust magnitude `m = c0 + c1·rpm + c2·rpm²`
  (`params.dynamics.thrust_constants[0..2]`).
- `thrust += thrust_direction[i] · m`            (push, all motors point body +z)
- `torque += torque_direction[i] · (m · torque_constant)`   (motor drag → yaw)
- `torque += rotor_position[i] × (thrust_direction[i] · m)` (moment arm, `r × F`)

Use `vec::scalar_multiply`, `vec::add_accumulate`,
`vec::scalar_multiply_accumulate`, `vec::cross_product_accumulate`.

**B. Position derivative** = velocity:
`state_change.position[i] = state.linear_velocity[i]`.

**C. Orientation derivative** = `quat::derivative(orientation, angular_velocity,
state_change.orientation)`. (This is `½·q⊗ω`; it's given.)

**D. Linear acceleration** (world frame): rotate the body-frame `thrust` into the
world with `quat::rotate_vector(orientation, thrust, state_change.linear_velocity)`,
then divide by `mass`, then add `gravity`:

```cpp
quat::rotate_vector<T>(state.orientation, thrust, state_change.linear_velocity);
vec::scalar_multiply<T,3>(state_change.linear_velocity, (T)1 / params.dynamics.mass);
vec::add_accumulate<T,3>(params.dynamics.gravity, state_change.linear_velocity);
```

**E. Angular acceleration** (body frame) — Euler's rigid-body equation
`ω̇ = J⁻¹ (τ − ω × Jω)`:

```cpp
T Jw[3], wxJw[3], rhs[3];
vec::matrix_vector_product<T,3,3>(params.dynamics.J, state.angular_velocity, Jw);
vec::cross_product<T>(state.angular_velocity, Jw, wxJw);
vec::sub<T,3>(torque, wxJw, rhs);
vec::matrix_vector_product<T,3,3>(params.dynamics.J_inv, rhs, state_change.angular_velocity);
```

Reference: `operations_generic.h` lines 121–176.

### 5b. Motor lag — `multirotor_dynamics(StateRotors<T, NEXT>& ...)`

The rigid body is driven by the **current** rotor speeds; the **command** only
pulls each rpm toward itself with a time constant:

1. Call the base overload, passing `state.rpm` as the action:
   ```cpp
   multirotor_dynamics(device, params, static_cast<const NEXT&>(state),
                       state.rpm, static_cast<NEXT&>(state_change));
   ```
2. `state_change.rpm[i] = (action[i] - state.rpm[i]) / rpm_time_constant;`

(`multirotor_dynamics_dispatch` at the bottom is already written — leave it. See
why in §6.)

Reference: `operations_generic.h` lines 190–204.

---

## 6. Idiom #4 — *dynamics as a template parameter* (`quadsim/integrators.h`)

Here is the cleverest trick. The RK4 signature ends with `auto DYNAMICS`:

```cpp
template <typename DEVICE, typename T, typename PARAMS, typename STATE,
          int ACTION_DIM, auto DYNAMICS>
void rk4(...);
```

`DYNAMICS` is a **compile-time function pointer**. Because the compiler knows
exactly which function it is, it **inlines** the entire dynamics into RK4 — no call
overhead — while the *same* `rk4` works for any state or vehicle. `step()` passes
it like this (already wired in `quadrotor.h`):

```cpp
integrators::rk4<DEVICE, T, PARAMS, STATE, 4,
                 multirotor_dynamics_dispatch<DEVICE, T, PARAMS, STATE>>( ... );
```

> Why the `_dispatch` wrapper? You can't pass an *overload set* as a template
> argument — the compiler can't tell which `multirotor_dynamics` you mean. The
> non-overloaded `_dispatch` resolves the overload inside its body, so *it* has a
> single, takeable address.

## 7. TODO #3 — RK4 (`quadsim/integrators.h`)

Classic 4th-order Runge–Kutta for `xdot = f(x, u)` with `u` held fixed over the
step:

```
k1 = f(x)
k2 = f(x + dt/2·k1)
k3 = f(x + dt/2·k2)
k4 = f(x + dt·k3)
x_next = x + dt/6·(k1 + 2·k2 + 2·k3 + k4)
```

You only have the three whole-state operations from TODO #1, so you must express
the formula with those. The file's top comment gives a register-frugal ordering
(the same one the real codebase uses) that accumulates the weighted sum straight
into `k1` — follow it line by line. One gotcha: `add_accumulate(device, state,
var)` means `var += state`, so build `var` as the *increment* first, then add the
base state.

`euler()` right above is a fully-worked 3-line example of the same pattern — read
it first.

Reference: `external/rl_tools/.../integrators.h`.

---

## 8. Run it

```bash
./build.sh            # your code
```

You should see:

```
  [PASS] hover equilibrium
  [PASS] free fall = 1/2 g t^2
  [PASS] symmetric thrust -> pure climb
  [PASS] differential thrust -> pure yaw
ALL CHECKS PASSED (0 failures)
```

What each check proves, and what a failure points at:

| check | physics | if it fails, look at |
|-------|---------|----------------------|
| hover equilibrium | thrust = mg balances exactly | thrust constants / mass / gravity sign in §5a‑A,D |
| free fall = ½gt² | RK4 integrates constant accel exactly | your RK4 weights/ordering (§7) |
| symmetric climb | equal rotors → straight up, no spin | `r × F` torque, quaternion rotate (§5a) |
| differential yaw | CW/CCW imbalance → pure +z torque | `torque_direction` term (§5a‑A) |

Then visualize:

```bash
./build.sh            # regenerates trajectory.csv
python3 plot_trajectory.py
```

Open `trajectory.png`: hover (0–1 s), climb (1–2 s), hover (2–3 s). Notice the
rotor speeds (bottom panel) **ramp** rather than jump — that's the first-order
motor lag you implemented in §5b.

Stuck? `./build.sh solution` runs the reference, then `diff quadsim/dynamics.h
solution/dynamics.h` etc.

---

## 9. Stretch goals

- **Euler vs RK4:** swap `rk4` for `euler` in `quadrotor.h`'s `step()`. Watch the
  free-fall check still pass (constant accel) but a spinning maneuver drift —
  RK4's extra stages matter when `f` is changing within the step.
- **Lower the motor time constant** toward 0 in `parameters.h` and watch the rpm
  ramp in the plot get sharper (motors react faster).
- **Add a 5th component** (e.g. a constant wind force layer on top of
  `StateRotors`) and convince yourself the integrator needs *zero* changes — only
  a new `multirotor_dynamics` overload and the three state-arithmetic overloads.
  That is the whole point of the component stack.

Next lesson will build on this state to add observations and the policy network —
the first step into the RL realm.
