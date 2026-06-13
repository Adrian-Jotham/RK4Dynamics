# Lesson 2 — The Neural Network

**Goal.** Build the multilayer perceptron (MLP) that TD3 will use for both its
policy ("actor") and its value function ("critic"). You will implement the two
functions every deep-learning framework is built on — the **forward pass** and
**backpropagation** — and prove they're correct with a *gradient check*.

By the end, `./build.sh nn` prints **ALL CHECKS PASSED**, including a finite-
difference test confirming your backprop is mathematically exact.

> This lesson has no physics — it's pure learning machinery. Lesson 3 wires it to
> the quadrotor.

---

## 0. Why we need this

In Lesson 1 you wrote the *simulator*. Reinforcement learning needs two things the
simulator can't provide:

- a **policy** — a function `observation → action` that flies the drone, and
- a **value estimate** — a function `(observation, action) → expected return` that
  tells the policy how good its choices are.

Both are just **functions with millions of tunable numbers** (weights), shaped so
that we can *adjust the numbers to make the function better*. That adjustable
function is a neural network, and the adjusting is **gradient descent**: nudge
every weight a hair in the direction that lowers a loss. Backpropagation is how we
compute that direction.

---

## 1. The shape of an MLP

An MLP is a stack of **dense layers**. Each layer does two steps:

```
z = W·x + b          linear:    mix the inputs        (W is a matrix, b a vector)
a = activation(z)    nonlinear: bend the result       (ReLU, Tanh, …)
```

Stack three of them and you get the actor/critic rl_tools uses:

```
observation ─▶ Dense(→64, ReLU) ─▶ Dense(→64, ReLU) ─▶ Dense(→out, act) ─▶ output
```

The nonlinearity is essential: without it, three stacked linear layers would
collapse into one linear layer (matrix × matrix = matrix) and could only draw
straight lines. ReLU/Tanh let the network bend and curve — to approximate *any*
function, including "how should I spin the rotors to recover from this tumble."

Open these GIVEN files to see the structure:
- `quadsim/nn/activations.h` — the nonlinearities, each a type with
  `forward`/`derivative`.
- `quadsim/nn/mlp.h` — the three-layer container that chains the layers (same
  compile-time composition idiom as Lesson 1's state stack).

You implement only the **single layer** (`quadsim/nn/dense.h`). The MLP gets its
forward/backward *for free* by chaining yours.

---

## 2. Idiom recap — activation as a template parameter

```cpp
Dense<T, 18, 64, ReLU>     // hidden layer
Dense<T, 64,  4, Tanh>     // actor output, bounded to (-1,1) — perfect for normalized rotor commands
Dense<T, 64,  1, Identity> // critic output, an unbounded value
```

The activation is a **type parameter**, fixed at compile time (Lesson 1's
`auto DYNAMICS` trick, applied to nonlinearities). One `Dense` body, many
behaviors, all inlined.

---

## 3. TODO #4a — the forward pass (`evaluate`)

In `quadsim/nn/dense.h`, fill in `evaluate(layer, x, out)`:

```
for each output unit o:
    z = biases[o] + Σ_i weights[o][i] * x[i]      // linear: dot product of row o with x
    pre_activation[o] = z                          // CACHE z — backward needs it
    output[o] = ACTIVATION::forward(z)             // nonlinear
    out[o] = output[o]                             // hand result to the caller
also: copy x into input_cache[]                    // CACHE x — backward needs it too
```

**Why the caches?** Backpropagation reuses exactly what the forward pass saw — the
input `x` and the pre-activation `z`. Storing them now is what makes the backward
pass cheap. (This is the classic time-for-memory trade every autodiff engine
makes.)

> ✅ After this, "forward produces a finite, non-zero output" passes.

---

## 4. The chain rule, concretely

Backprop is just the chain rule applied layer by layer, from the loss backward to
every weight. You're handed `dL/da` (how the loss changes wrt this layer's
**output**) and must produce three things:

1. **`dL/dz`** — push the gradient back *through* the nonlinearity:
   ```
   dz = dL/da · activation'(z)
   ```
   (e.g. ReLU's slope is 1 where z>0, else 0 — gradient only flows through units
   that were "on.")

2. **parameter gradients** — how the loss changes wrt this layer's weights/bias.
   Since `z = Σ w·x + b`:
   ```
   ∂z/∂w[o][i] = x[i]      ⇒   dL/dw[o][i] = dz[o] · x[i]
   ∂z/∂b[o]    = 1         ⇒   dL/db[o]    = dz[o]
   ```

3. **`dL/dx`** — the gradient to hand to the *previous* layer, so the chain
   continues. Because input `i` fed every output `o` through `w[o][i]`:
   ```
   dL/dx[i] = Σ_o w[o][i] · dz[o]        ← note: transpose of W
   ```

That transpose is the whole trick: forward multiplies by `W`, backward multiplies
by `Wᵀ`.

---

## 5. TODO #4b — the backward pass (`backward`)

Fill in `backward(layer, d_out, d_in)`:

```
// 1. through the activation
for each o:   dz[o] = d_out[o] * ACTIVATION::derivative(pre_activation[o], output[o])

// 2. accumulate parameter gradients  (use += !  a batch sums many samples)
for each o:
    d_biases[o]     += dz[o]
    d_weights[o][i] += dz[o] * input_cache[i]    for each i

// 3. gradient to send upstream  (transpose)
for each i:   d_in[i] = Σ_o weights[o][i] * dz[o]
```

**Why `+=` and not `=`?** Training averages the gradient over a *batch* of samples.
We call `backward` once per sample, accumulating, then `zero_gradients` resets for
the next batch. (The GIVEN `zero_gradients` does the reset; you just accumulate.)

**Tip:** compute all `dz[o]` into a small local array first, then do steps 2 and 3
— you need `dz` in both.

> ✅ After this, both "backprop matches finite differences" checks pass, and "50
> Adam steps drive the loss down" confirms the whole loop (forward → loss →
> backward → Adam) actually learns.

---

## 6. The gradient check — your most important debugging tool

The test does something worth internalizing. Backprop gives an **analytic**
gradient `dL/dw`. We verify it **numerically**: nudge one weight by ±ε, measure how
the loss actually moves, and form

```
                L(w+ε) − L(w−ε)
numeric grad =  ───────────────     ≈   analytic grad
                      2ε
```

If forward or backward has *any* bug, the two disagree and the check fails. This
is how you debug a network when you have no idea what's wrong: if the gradient
check fails for a layer, the bug is in *that* layer's forward or backward — not
anywhere else. Memorize this technique; you'll use it for the rest of your ML life.

The test also guards against the trivial "all zeros" pass by requiring the gradient
magnitude to be non-zero — so an empty `backward` correctly fails.

---

## 7. Run it

```bash
./build.sh nn            # just the NN test, your code
./build.sh solution nn   # the reference, if you get stuck
./build.sh               # everything (Lesson 1 + Lesson 2)
```

Target:

```
  [PASS] forward produces a finite, non-zero output
  [PASS] backprop matches finite differences (hidden layer)
  [PASS] backprop matches finite differences (output layer)
  [PASS] 50 Adam steps drive the loss down
ALL CHECKS PASSED
```

If a gradient check fails: re-read §4. The two most common bugs are (a) forgetting
the activation derivative in step 1, and (b) getting the index order wrong on the
transpose in step 3 (you sum over **o** for each **i**).

---

## 8. What you just built (and what Adam/He-init do for free)

You wrote ~15 lines that are the computational core of every neural network. The
GIVEN files handle the surrounding machinery — worth a quick read so they're not
magic:

- `nn/init.h` — **He initialization**: random weights scaled by `√(2/fan_in)` so
  signals neither vanish nor explode through ReLUs. Zero-init would make every unit
  identical and untrainable.
- `nn/adam.h` — **Adam**: turns your gradients into actual weight updates, giving
  each parameter its own adaptive step size. This is why check 4 converges in 50
  steps instead of thousands.
- `nn/mlp.h` — chains your single layer into the actor/critic architecture, and
  provides `copy_parameters` (you'll need it for TD3's *target networks*).

---

## 9. Stretch goals

- **Swap the output activation** of `Net` in `tests/test_nn.cpp` from `Identity`
  to `Tanh` and confirm the gradient check *still* passes — your `derivative` for
  Tanh (`1 − a²`) is exercised. This is exactly the actor's output layer.
- **Overfit a tiny dataset:** feed 4 fixed `(x, target)` pairs and watch the loss
  reach ~0. A network that can't overfit a handful of points has a bug.
- **Add a fourth layer** to the MLP in `mlp.h` and confirm nothing else changes —
  the chain rule composition just extends. (Then remove it; TD3 wants 2 hidden.)

Next lesson: **TD3** — two of these networks (actor + critic), target copies, a
replay buffer, and the update rules that turn "drone flailing randomly" into
"drone hovering." Then we stream it to a 3D UI.
