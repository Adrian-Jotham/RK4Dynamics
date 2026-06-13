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
Rk4dynamics/
├── lesson_01_dynamics_and_rk4.md   ← START HERE (the narrative + clues)
├── lesson_02_neural_network.md     ← the MLP: forward pass + backprop
├── lesson_03_td3.md                ← TD3: train a hover policy
├── lesson_04_controller.md         ← run the policy as a flight controller
├── metaprogramming_explained.md    ← HOW the templates actually work & become callable
├── quadsim/        ← the library. GIVEN files + the files YOU implement
│   ├── math.h · state.h · parameters.h · quadrotor.h   GIVEN  (Lesson 1)
│   ├── state_ops.h   TODO#1 state arithmetic (recursive templates)
│   ├── dynamics.h    TODO#2 the equations of motion
│   ├── integrators.h TODO#3 RK4
│   ├── nn.h + nn/    GIVEN activations/mlp/init/adam · TODO#4 dense.h (Lesson 2)
│   ├── rl.h + rl/    environment · replay_buffer · td3_agent · controller (GIVEN)
│   │                 TODO#5 td3_update.h  (Lesson 3)
│   └── server/http_server.h   GIVEN  tiny HTTP+SSE server (no deps)
├── solution/       ← reference answers (nn/, rl/). Try before you peek.
├── tests/          test_quadrotor.cpp · test_nn.cpp · test_td3.cpp
├── train_hover.cpp · train.sh      trains the policy (Lesson 3 capstone)
├── serve.cpp · serve.sh · ui/      live 3D viewer (vendored Three.js)
├── build.sh        ./build.sh [solution] [test-name-filter]
└── plot_trajectory.py
```

## The loop

1. Read the lesson in order (`lesson_01…` → `lesson_04…`).
2. Implement that lesson's `TODO` files in `quadsim/`.
3. `./build.sh` — watch the checks. Iterate until **ALL CHECKS PASSED**.
   (Run one suite: `./build.sh nn`, `./build.sh quadrotor`, `./build.sh td3`.)
4. Stuck? `./build.sh solution` runs the reference; then diff against `solution/`.

## Putting it together (after the lessons)

```bash
./build.sh                 # all unit checks (physics, NN gradient, TD3 update)
./train.sh solution 250000 actor.txt   # train a hover policy (minutes)
./serve.sh actor.txt 8000 9            # live 3D viewer → http://localhost:8000
python3 plot_trajectory.py             # plot the Lesson-1 trajectory
```

The arc: **Lesson 1** gives you a drone you can simulate, **Lesson 2** a network you
can train, **Lesson 3** the TD3 algorithm that makes the network fly the drone, and
**Lesson 4** + the UI let you watch it. See `ui/README.md` for how the live viewer
is wired (C++ SSE → browser).

## Fidelity

The dynamics constants and equations match the real codebase exactly (Crazyflie
2.x, `dt = 0.01 s`, 17-state: 13-DOF rigid body + 4 first-order motors). Sources
are cited inline in every file, e.g. `operations_generic.h:122`. The RL side
(TD3, the reward, the observation) is a faithful *simplification* of l2f — same
algorithm and network shapes, but with a single hover task and a hand-rolled
reward rather than the full curriculum, domain randomization, and observation
noise. Those production tricks (what makes l2f robust enough to fly a real drone)
are deliberately left as later material.
