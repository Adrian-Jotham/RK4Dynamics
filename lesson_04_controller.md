# Lesson 4 — The Controller (and Waypoint Following)

**Goal.** Take the actor you trained in Lesson 3 and run it as a closed-loop
flight **controller** — the exact thing the real l2f project flashes onto the
Crazyflie. The twist: with a one-line trick, the hover policy becomes a
**go-to-any-waypoint** controller, which is what the live UI uses to fly drones
along moving targets.

This lesson is short and mostly reading — the hard work was Lessons 1–3.

---

## 0. Policy vs controller

- A **policy** π(s) is the trained network: observation → action.
- A **controller** is the policy *plus the glue* that runs every control tick:
  read the drone's state → build the observation the network expects → run the
  network → send the action to the motors. On real hardware that glue is firmware;
  here it's `quadsim/rl/controller.h`.

The critical part of the glue is **building the observation correctly**. The
network is exquisitely sensitive to getting the same 18 numbers, in the same
order and frame, that it saw during training. Get the rotation-matrix layout or
the units wrong and the drone tumbles. (This is the #1 source of sim-to-real bugs
in practice.)

---

## 1. The waypoint trick

The actor was trained to drive its **observed position** to zero — hover at the
origin. So how do we make it fly somewhere else *without retraining*?

> Feed it `position − target` instead of `position`.

The policy can't tell the difference: it sees a non-zero "position," and does what
it always does — drives that to zero. But "zero" is now `position = target`, so it
flies to the target. One hover policy → an arbitrary set-point controller.

That's the whole content of `control()` in `quadsim/rl/controller.h`:

```cpp
obs[0] = state.position[0] - target[0];   // ← the trick: relative to the waypoint
obs[1] = state.position[1] - target[1];
obs[2] = state.position[2] - target[2];
// …orientation matrix, linear & angular velocity exactly as in training…
act(controller.agent, obs, action);
```

Everything else in the observation (orientation, velocities) is unchanged: those
are already relative quantities. This is precisely how `src/trajectory_test.cpp`
in the real repo follows a path — shift the observation by the active waypoint,
and advance the waypoint when the drone gets close.

> Caveat: the policy only behaves well for relative positions *within its training
> distribution* (we trained on offsets up to ~0.5 m). Ask it to jump 10 m and it
> will leave that distribution and may misbehave — which is why the UI moves each
> target on a small orbit around the drone, keeping the relative position small.

---

## 2. Closed loop

Running the controller is the standard sense→think→act cycle, one iteration per
`dt`:

```
loop every dt:
    state  = sensors (here: the simulator state)
    action = control(controller, state, target)     // observe-relative + network
    state  = step(sim, state, action)                // Lesson 1 dynamics
```

You've already seen this loop twice: `evaluate()` in `train_hover.cpp` is exactly
this (with `target = origin`), and `stream_flight()` in `serve.cpp` runs it for a
whole grid of drones with moving targets.

---

## 3. Run it

There's no new code to write — load your trained actor and fly:

```bash
# (after ./train.sh produced actor.txt)
./serve.sh actor.txt 8000 9
# open http://localhost:8000
```

Each drone in the browser is an independent closed-loop controller chasing its own
orbiting waypoint (the green ghost ring). The red line is the live position error
the controller is driving to zero — watch it stay short as the target moves. That
short red line *is* Lesson 4 working.

---

## 4. From sim to real (how l2f closes the gap)

What we have is the controller running against the *simulated* state. On real
hardware the only thing that changes is where `state` comes from:

- `position`, `linear_velocity` ← motion-capture or onboard state estimator
- `orientation`, `angular_velocity` ← the IMU
- `action` → the motor PWMs (after the same normalized→rpm scaling as `step()`)

The network and the observation construction are **byte-for-byte the same** in sim
and on the drone — that's the payoff of matching the observation exactly, and why
l2f can train in simulation and fly on a real Crazyflie. The remaining sim-to-real
gap (unmodeled aerodynamics, latency, sensor noise) is what the domain
randomization and observation noise in the *full* config exist to bridge — a topic
for a later lesson.

---

## 5. Stretch goals

- **Path following:** in `serve.cpp`, replace the orbiting target with a list of
  waypoints and advance to the next when the error drops below a threshold —
  you've rebuilt `trajectory_test.cpp` (line / square / figure-8).
- **Disturb it:** add a sudden velocity kick to a drone mid-flight (set
  `state.linear_velocity`) and watch the controller recover — the closed loop in
  action.
- **Latency:** delay the action by one or two steps before applying it and see how
  much the tracking degrades. That delay is one of the biggest real-world gaps.

Next: read `ui/README` for how the live viewer is wired (C++ SSE server → browser
Three.js), or jump back to any lesson's stretch goals.
