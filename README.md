# simplified & Learning

A dependency-free re-build of the `learning_to_fly` simulator, taken one concept
at a time, so you can **learn the C++ template-metaprogramming paradigm** the real
codebase is written in — without fighting submodules, CUDA, or the RL stack.

> The full project pulls in `rl_tools`, `googletest`, HDF5, etc. Nothing here
> does. Everything in this folder compiles with just a C++17 compiler:
> ```
> ./build.sh
> ```

## How these lessons work

Each lesson is a **narrative file** that tells you *what* to build and *why*, with
clues and references back to the real source — but it leaves the key functions for
**you** to implement. You fill in the `TODO`s; a test then tells you whether your
physics is right.

```
simplified&Learning/
├── lesson_01_dynamics_and_rk4.md   ← START HERE (the narrative + clues)
├── metaprogramming_explained.md    ← HOW the templates actually work & become callable
├── quadsim/        ← the library. GIVEN files + the 3 files YOU implement
│   ├── math.h          GIVEN  vector/quaternion helpers
│   ├── state.h         GIVEN  the state as a compile-time component stack
│   ├── parameters.h    GIVEN  Crazyflie constants (identical to the real config)
│   ├── quadrotor.h     GIVEN  ties it together: step(), post_integration()
│   ├── state_ops.h     TODO#1 state arithmetic (recursive templates)
│   ├── dynamics.h      TODO#2 the equations of motion
│   └── integrators.h   TODO#3 RK4
├── solution/       ← reference answers. Try before you peek.
├── tests/test_quadrotor.cpp   physics sanity checks + CSV dump
├── build.sh        ./build.sh  (your code)   |   ./build.sh solution  (answers)
└── plot_trajectory.py
```

## The loop

1. Read `lesson_01_dynamics_and_rk4.md`.
2. Implement the three `TODO` files in `quadsim/`.
3. `./build.sh` — watch the four checks. Iterate until **ALL CHECKS PASSED**.
4. `python3 plot_trajectory.py` to see your drone hover and climb.
5. Stuck? `./build.sh solution` runs the reference; then diff against `solution/`.

## Fidelity

The constants and equations match the real codebase exactly (Crazyflie 2.x,
`dt = 0.01 s`, 17-state: 13-DOF rigid body + 4 first-order motors). Sources are
cited inline in every file, e.g. `operations_generic.h:122`. What is intentionally
left out for now: action/observation noise, RNG, rewards, termination, and the
whole RL training loop — those are later lessons.
