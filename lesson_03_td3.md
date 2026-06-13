# Lesson 3 — TD3: Teaching the Drone to Hover

**Goal.** Implement the two update rules at the heart of **TD3** (Twin Delayed
DDPG) and use them to train a neural-network policy that hovers the Lesson-1
quadrotor. This is where the simulator (Lesson 1) and the network (Lesson 2) come
together into actual reinforcement learning.

By the end:
- `./build.sh td3` passes (fast unit checks of your update).
- `./train.sh solution` (or your own, once done) trains a real hover policy — you
  watch the eval return climb and **survival** jump to ~100% as it learns to hover.

---

## 0. The RL setup in one picture

```
            ┌─────────── action a (4 rotor commands) ───────────┐
            │                                                    ▼
       ┌─────────┐   obs (18)    ┌───────────────┐  reward r  ┌──────┐
       │  ACTOR  │ ◀──────────── │  ENVIRONMENT  │ ─────────▶ │ store│
       │  π(s)   │               │ (Lesson 1 sim)│            │ in   │
       └─────────┘               └───────────────┘            │buffer│
            ▲                                                  └──────┘
            │ "pick actions the critic rates highly"              │ sample
            │                                                      ▼
       ┌─────────┐   "predict the return"                   ┌───────────┐
       │ CRITIC  │ ◀────────────────────────────────────── │ minibatch │
       │ Q(s,a)  │                                          └───────────┘
       └─────────┘
```

- The **actor** π(s) is the policy: observation → action. It *is* the controller
  we ship (Lesson 4).
- The **critic** Q(s,a) estimates the expected future reward of taking action `a`
  in state `s`. It's a *teacher* for the actor — used only during training.
- We learn **off-policy** from a **replay buffer** of past transitions, which lets
  us reuse experience and train on de-correlated minibatches.

The environment, observation, reward, init, termination, and replay buffer are all
GIVEN in `quadsim/rl/` — and they are **copied from the real l2f config**, not
invented. You implement the TD3 learning step. The pieces that make hover actually
train (I learned this the hard way — a hand-rolled reward never converged):

- **Observation (22)** = position + rotation-matrix + linear & angular velocity +
  the four **rotor speeds**. The rotor speeds matter: motors lag
  (`rpm_time_constant`), so thrust *now* depends on recent commands. Without them
  the MDP is only partially observed. (Real l2f feeds a 32-step action history for
  the same reason; current rpm is our simplification.)
- **Reward** (`reward_squared_position_only_torque` in the real repo):
  `reward = −0.5·(5·|pos|² + 5·(1−q_w²) + 0.01·|vel|² + 0.01·|action−0.334|²) + 2`,
  or `0` on termination. The **+2 survival constant** is the crux: every step alive
  pays +2, so the policy is rewarded for *staying in bounds*. There is **no
  angular-velocity penalty** — uprightness (`1−q_w²`) plus termination handle
  stability.
- **Termination** (`fast_learning`): the episode ends the instant any position
  component exceeds **±0.6 m**. This tight box, paired with the survival bonus, is
  what shapes a *stable* hover instead of a slow drift.
- **Init** (`orientation_biggest_angle`): start within ±0.2 m but tilted up to
  **90°** with velocity up to ±1 — a real recover-and-hold task; 10% of episodes
  start exactly at the goal to anchor the value function.

---

## 1. Why plain DDPG isn't enough — the three TD3 ideas

TD3 is DDPG plus three fixes, and you'll implement all three:

1. **Twin critics, take the minimum.** A single critic systematically
   *over-estimates* Q (it gets exploited by the actor). Train **two** critics and
   use `min(Q1, Q2)` for the learning target — a pessimistic estimate that doesn't
   blow up.

2. **Delayed policy updates.** Update the actor (and the slow target networks)
   only every *k* critic updates. The critics need to be reasonably accurate
   before the actor trusts them; updating the actor too fast chases a moving,
   noisy target.

3. **Target policy smoothing.** When computing the target, add a little clipped
   noise to the target action. This stops the critic from forming sharp, brittle
   peaks that the actor would exploit — it forces Q to be smooth in `a`.

---

## 2. Target networks (why there are six nets, not two)

Look at `TD3` in `quadsim/rl/td3_agent.h`: it holds `actor`, `critic1`, `critic2`
**and** `actor_target`, `critic1_target`, `critic2_target`. The targets are
slow-moving copies used *only* to compute the learning target `y`. If we
bootstrapped off the same network we're updating, the target would shift every
step and training would diverge. The targets are nudged toward the online nets
slowly via **Polyak averaging** (GIVEN `soft_update`):

```
target ← τ·online + (1-τ)·target      (τ = 0.005, so targets lag ~200 steps behind)
```

---

## 3. TODO #5a — the critic update (`update_critics`)

Open `quadsim/rl/td3_update.h`. For each transition `(s, a, r, s', done)` in the
batch, build the **bootstrapped target** and regress the critics onto it.

**Step 1 — the smoothed target action** (idea #3):
```
a' = actor_target(s')
a' = a' + clip(noise, -noise_clip, +noise_clip)      noise ~ N(0, policy_noise)
a' = clip(a', -1, +1)
```

**Step 2 — the clipped double-Q target** (idea #1):
```
y = r + γ · (1 - done) · min( Q1_target(s', a'),  Q2_target(s', a') )
```
The `(1 - done)` zeroes the future when the episode ended (nothing comes after a
crash). `γ = 0.99` discounts distant rewards.

**Step 3 — regress both critics onto y** (MSE loss, averaged over the batch):
```
for each critic c in {Q1, Q2}:
    q = c(s, a)
    dL/dq = (q - y) / N          # gradient of 1/2 (q-y)^2, averaged
    backward(c, &dL/dq, scratch) # accumulate
adam_update both critics
```

**Critic input.** The critic takes a single vector of size `O+A=26`: the
observation followed by the action. Build it by copying `s` then `a` into one
array (and the same with `s', a'` for the target side).

> CLUE: target networks are *only forwarded*, never `backward`-ed. And remember to
> `zero_gradients` both critics at the start (you accumulate across the batch).

> ✅ After this, "update_critics drives TD error down" passes.

---

## 4. TODO #5b — the actor update (`update_actor`)

The actor's job: choose actions the critic scores highly. Maximize
`Q1(s, π(s))`, i.e. minimize `−Q1(s, π(s))`.

The gradient has to travel **from the loss, back through the critic, into the
actor** — this is the one place two networks are chained in a backward pass:

```
for each s in batch:
    a = actor(s)                      # forward the actor
    q = critic1(s, a)                 # forward the critic on the actor's action
    backward(critic1, d_q=-1/N, d_cin)# d_cin holds dQ/d(inputs); take the action slice
    d_a = d_cin[O ..  O+A]            # gradient wrt the action
    backward(actor, d_a, scratch)     # push it into the actor's weights
adam_update(actor)
zero_gradients(critic1)               # we only borrowed the critic — discard its grads
```

Two subtleties, both handled by the recipe above:
- We backprop *through* critic1 only to read `dQ/da`. That pollutes critic1's
  gradient buffers, so we `zero_gradients(critic1)` afterward (the next critic
  update zeroes again anyway, but we keep it clean).
- The `-1/N`: minus because we minimize `−Q`; `1/N` to average over the batch.

> ✅ After this, "update_actor raises mean Q(s, π(s))" passes — the policy is
> measurably choosing actions the critic likes more.

---

## 5. How it all runs (GIVEN `train_step` + `train_hover.cpp`)

`train_step` (in `td3_agent.h`) wires idea #2 together:
```
update_critics(...)                       # every step
if update_count % policy_delay == 0:      # every 2nd step
    update_actor(...)
    soft_update_targets(...)
```

`train_hover.cpp` is the loop around it: act with exploration noise, store the
transition, `train_step`, and periodically evaluate. Read it — it's the standard
off-policy RL skeleton.

---

## 6. Run it

First the fast unit check (seconds):
```bash
./build.sh td3            # your update
./build.sh solution td3   # the reference, if stuck
```
Target:
```
  [PASS] replay buffer add + sample
  [PASS] Polyak soft-update (target = tau*online + (1-tau)*target)
  [PASS] update_critics drives TD error down
  [PASS] update_actor raises mean Q(s, pi(s))
```

Then train for real (several minutes):
```bash
./train.sh                 # your TD3
./train.sh solution        # the reference
./train.sh solution 1000000 actor.txt   # [env steps] [output]
```
You'll see (the three columns are eval return, mean distance to goal, and
**survival** = % of eval episodes that hold the drone in-bounds for the full 5 s):
```
    step |  eval return |  mean dist | survival
   50000 |        61.13 |      0.371 |       0%
  150000 |       128.39 |      0.359 |       0%
  290000 |       900.30 |      0.224 |     100%   <- saved (best)
```
Watch **survival** jump to ~100%: that is the moment the policy stops drifting out
of the ±0.6 m box and starts truly hovering (return leaps because episodes now run
the full length at +2/step). The best policy (by return) is saved to `actor.txt` —
Lesson 4 loads it as a flight controller, and the UI streams it.

> RL is stochastic and the curve is bumpy — the **survival → 100%** transition is
> the signal to watch, not any single row. If it never gets there, your `update_*`
> likely has a sign/indexing bug — re-check §3–§4 (most often the `min` of the twin
> critics, or the wrong slice of `d_cin` in the actor update).
>
> Hard-won lesson: getting RL to converge is mostly about the *environment* (reward,
> termination, init), not the algorithm. An earlier hand-rolled reward here never
> trained; copying the real l2f reward + the tight termination box did.

---

## 7. Stretch goals

- **Watch over-estimation:** temporarily use only `Q1` (no `min`) in the target
  and watch the eval return get *worse* / unstable as Q balloons. Then restore the
  `min`. That's idea #1 earned the hard way.
- **Kill target smoothing:** set `policy_noise = 0` and compare convergence
  stability. (idea #3.)
- **Harder start:** widen the reset distribution in `environment.h`
  (`Upos`, the orientation angle) and see how much longer it needs to learn to
  recover from large tilts — the road toward the full l2f "recover from anything"
  policy.

Next: **Lesson 4 — the controller** (run the saved actor in closed loop), then the
**live 3D UI** that streams training and flight from C++ into the browser.
