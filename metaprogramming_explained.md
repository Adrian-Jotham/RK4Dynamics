# How the metaprogramming *actually* works

A companion to Lesson 1. The lesson tells you *what* to write; this file explains
*what the compiler does with it* — how a template becomes a real, callable
function, and why the four idioms resolve the way they do. Every example is code
that's already in your `quadsim/` folder.

The one sentence to keep in your head:

> **Templates are not code. They are *instructions for the compiler to write
> code*. "Metaprogramming" = your program steering that code-generation, entirely
> at compile time, before anything runs.**

---

## 1. A template is a stamp, not a function

This is in `quadsim/math.h`:

```cpp
template <typename T>
void scalar_multiply(const T v[N], const T s, T out[N]);   // (a "stamp")
```

By itself this compiles to **zero machine code**. There is no function here yet —
just a recipe. The compiler only produces an actual function when you *use* the
stamp with concrete types. That act is called **instantiation**.

When your test does arithmetic with `double`, the compiler stamps out a concrete
copy:

```cpp
// what the compiler generates — you never type this:
void scalar_multiply<double,3>(const double v[3], const double s, double out[3]) { ... }
```

If you also used `float` somewhere, you'd get a *second*, separate function
`scalar_multiply<float,3>`. This is called **monomorphization**: one template →
many concrete functions, one per type combination you actually call. That's why
the real project can train in `float` and validate in `double` with the same
source — each `T` gets its own machine code, chosen at compile time, with zero
runtime cost (no branching on type, no boxing).

> **"Callable" milestone #1:** a template becomes callable the moment the
> compiler can pick concrete values for every `typename`/`auto` parameter — either
> because you wrote them (`scalar_multiply<double,3>(...)`) or because it can
> *deduce* them from the arguments (next section).

---

## 2. How the compiler picks *which* function: deduction + overload resolution

You call:

```cpp
scalar_multiply(device, in, s, out);   // no <...> — how does it know?
```

Two compile-time steps happen, in order:

**Step A — Template argument deduction.** For each candidate stamp, the compiler
matches your argument *types* against the parameter *pattern* and solves for the
template parameters. Given `in` of type `StateBase<double>`, the candidate

```cpp
template <typename DEVICE, typename T, typename T2>
void scalar_multiply(DEVICE&, const StateBase<T>&, T2, StateBase<T>&);
```

deduces `DEVICE = Device`, `T = double`, `T2 = double`. Match succeeds.

**Step B — Overload resolution.** There may be several stamps named
`scalar_multiply` (you wrote one for `StateBase`, one for `StateRotors`). The
compiler deduces each, throws out the ones that don't match, and from the
survivors picks the **most specialized** one. A `StateRotors<T,NEXT>` argument
matches the `StateRotors` overload (more specific) rather than any generic
fallback.

All of this is **resolved before the program runs**. The emitted binary contains a
direct call to exactly one concrete function — there is no "lookup" at runtime.

> Contrast with OOP virtual functions: those decide *at runtime* via a vtable
> pointer. Templates decide *at compile time* via type. Same goal (pick the right
> behavior), opposite mechanism — and the template version inlines and optimizes
> because the target is known.

---

## 3. The component stack: recursion through *types* (your `state_ops.h`)

This is the idiom that `state.h` sets up and `state_ops.h` uses. Let's trace a
real call all the way down so you can *see* the recursion unroll.

Your state type is:

```
StateRotorsFull<double>  ==  StateRotors<double, StateBase<double>>
```

You call `scalar_multiply(device, k1, dt/2, var)` where `k1`/`var` are that type.
Here's the expansion, step by step:

**(1)** Overload resolution picks the `StateRotors` overload:

```cpp
template <typename DEVICE, typename T, typename T2, typename NEXT>
void scalar_multiply(DEVICE& d, const StateRotors<T,NEXT>& in, T2 s, StateRotors<T,NEXT>& out) {
    scalar_multiply(d, static_cast<const NEXT&>(in), s, static_cast<NEXT&>(out));   // ← (2)
    for (int i = 0; i < 4; i++) out.rpm[i] = s * in.rpm[i];                          // ← my layer
}
```

Here `NEXT = StateBase<double>`.

**(2)** The `static_cast<const NEXT&>(in)` is the key move. `StateRotors`
*inherits from* `StateBase`, so this cast reinterprets the object as *just its
base part* and changes its **static type** to `StateBase<double>`. Because
overload resolution uses the static type, this **recursive call now selects the
`StateBase` overload** instead of looping back to the `StateRotors` one:

```cpp
template <typename DEVICE, typename T, typename T2>
void scalar_multiply(DEVICE&, const StateBase<T>& in, T2 s, StateBase<T>& out) {
    for (int i = 0; i < 3; i++) { out.position[i] = s*in.position[i]; /* ...etc... */ }
    out.orientation[3] = s * in.orientation[3];     // base case: no further recursion
}
```

**(3)** Done. The "recursion" terminated not with an `if`, but because we reached
the bottom component, whose overload has no `static_cast` to a further base.

The profound part: **there is no loop and no recursion at runtime.** The compiler
flattened (2)+(1) into one straight-line function that scales the 13 base numbers
*and* the 4 rpm numbers. If you later stack a third component on top, the compiler
just adds one more inlined layer — the integrator code never changes. *The type
list drove the code generation.*

> **Mental tool:** read `static_cast<const NEXT&>(x)` as **"now treat x as the
> next-lower component, so the next-lower overload runs."** It is how you "call
> the rest of the stack."

---

## 4. `static constexpr` — values the compiler computes for itself

In `state.h`:

```cpp
struct StateBase   { static constexpr int DIM = 13; };
struct StateRotors { static constexpr int DIM = NEXT_COMPONENT::DIM + 4; };  // = 17
```

`constexpr` means "this value is known at compile time." `StateRotorsFull::DIM`
isn't computed when the program runs — the compiler evaluates `13 + 4` while
*building* the program and bakes `17` into the binary. You can use such values
where C++ demands a compile-time constant, e.g. an array size `T action[DIM]` or a
`static_assert(DIM == 17, "...")`. This is "metaprogramming" in the most literal
sense: code (the `+ 4`) that runs in the compiler, producing a number, not a
runtime computation.

---

## 5. The SPEC: passing a *bag of types* as one parameter (`quadrotor.h`)

```cpp
template <typename T_T, typename T_PARAMETERS, typename T_STATE>
struct Specification { using T = T_T; using PARAMETERS = T_PARAMETERS; using STATE = T_STATE; };
```

A `struct` whose only members are `using` aliases is a **compile-time record of
types**. `typename SPEC::T` is "member access," but for *types* instead of values,
and it happens in the compiler. So a function written against `Quadrotor<SPEC>`
can say `using State = typename SPEC::STATE;` and instantly knows the full 17-field
state type — without that type appearing in its signature.

Swap the SPEC (different precision, different vehicle, different state layout) and
every function downstream re-instantiates against the new types. **One code path,
infinitely reconfigurable, all decided at compile time.** That `typename` keyword
is just you promising the compiler "`SPEC::STATE` names a type, not a value," which
it needs to know to parse the template before `SPEC` is pinned down.

---

## 6. A function used as a *value*: `auto DYNAMICS` (your `integrators.h`)

This is the idiom that surprises people most, and it's the most literal answer to
"how is it callable?"

```cpp
template <typename DEVICE, typename T, typename PARAMS, typename STATE,
          int ACTION_DIM, auto DYNAMICS>          // ← DYNAMICS is a *value*, not a type
void rk4(...) {
    DYNAMICS(device, params, state, action, k1);  // ← and we *call* that value
}
```

`auto DYNAMICS` is a **non-type template parameter**: the template is
parameterized not by a *type* but by a *value* — here, the address of a function,
known at compile time. `step()` supplies it:

```cpp
integrators::rk4<DEVICE, T, PARAMS, STATE, 4,
                 multirotor_dynamics_dispatch<DEVICE, T, PARAMS, STATE>>( ... );
//               └──────────── this is a compile-time function pointer ───────────┘
```

So inside `rk4`, the name `DYNAMICS` *is* that specific function, and
`DYNAMICS(...)` calls it. Two consequences:

1. **It's callable** because a function's address is a perfectly good compile-time
   constant, and C++ lets you "call through" it with `(...)`.
2. **It inlines.** Since the exact function is fixed at compile time (not a runtime
   pointer that could be anything), the optimizer pastes the dynamics body
   straight into RK4 — you get genericity *and* the speed of hand-inlined code.

### Why the `_dispatch` wrapper exists

You have two `multirotor_dynamics` overloads. The name `multirotor_dynamics`
therefore refers to an **overload set**, which has no single address — so you
can't hand it to `auto DYNAMICS`. The fix (in `dynamics.h`):

```cpp
template <typename DEVICE, typename T, typename PARAMETERS, typename STATE>
void multirotor_dynamics_dispatch(DEVICE& device, const PARAMETERS& params,
                                  const STATE& state, const T* action, STATE& state_change) {
    multirotor_dynamics(device, params, state, action, state_change);  // overload picked HERE
}
```

`multirotor_dynamics_dispatch<...>` is **one** concrete function (no overloading on
it), so it *has* an address you can pass. Inside its body, the call to
`multirotor_dynamics` runs the normal overload resolution from §2 — picking the
`StateRotors` overload for the 17-state. The wrapper exists purely to turn "an
overload set" into "one takeable, callable thing."

---

## 7. Putting it together: trace one `step()`

```
step(device, env, state, action[4], next_state)                       // quadrotor.h
 │  scales the 4 normalized commands → action_scaled (rpm range)
 │
 └─ rk4<..., multirotor_dynamics_dispatch<...>>(device, params, state, action_scaled, dt, next_state)
     │   (§6: the dynamics is baked in as a compile-time value)
     │
     ├─ DYNAMICS(...)  ──►  multirotor_dynamics_dispatch(...)          // §6 wrapper
     │                       └─ multirotor_dynamics(StateRotors&)      // §2 overload pick
     │                            ├─ multirotor_dynamics(StateBase&)   // §3 static_cast to base
     │                            │    forces, torques, q̇, v̇, ω̇
     │                            └─ rpṁ = (cmd − rpm)/τ
     │
     ├─ scalar_multiply / add_accumulate / scalar_multiply_accumulate  // §3, on whole states
     │    each unrolls StateRotors → StateBase at compile time
     │
     └─ produces next_state
 │
 └─ post_integration(...)  renormalize quaternion, clamp rpm
```

Every arrow above is resolved **by the compiler**, before `main()` runs. The final
binary is just a flat sequence of `double` arithmetic — all the templates,
overloads, casts, and dispatch have evaporated. That evaporation *is* the point:
you write one expressive, reconfigurable source; the compiler emits tight,
specialized machine code.

---

## 8. See it with your own eyes

Two cheap experiments that make the abstract concrete:

**(a) Watch instantiation fail loudly.** In `tests/test_quadrotor.cpp`, change one
`T = double` usage to call something with a type that has no matching overload —
the compiler error names the exact stamp it *tried* to instantiate and why
deduction failed. Reading these errors is how you learn what the compiler is
doing.

**(b) Look at the generated code.** Compile the test to assembly and search for a
symbol:

```bash
g++ -std=c++17 -O2 -S -I. tests/test_quadrotor.cpp -o /tmp/quad.s
# the templates are gone; you'll see inlined FP math, not calls to scalar_multiply
```

Or on the web: paste a single `scalar_multiply` call into <https://godbolt.org>,
flip optimization to `-O2`, and watch the whole template collapse into a handful of
multiply instructions.

---

## TL;DR

| idiom | what it really is | how it's "callable" |
|-------|-------------------|---------------------|
| `template <typename T>` | a code stamp; one concrete function per `T` used | callable once `T` is fixed (written or deduced) |
| component stack + `static_cast<NEXT&>` | recursion through *types*, resolved by overloads | each cast "calls" the next-lower component's overload |
| `static constexpr DIM` | arithmetic the compiler runs for itself | a compile-time constant, usable as array size / `static_assert` |
| `SPEC` | a struct of `using` aliases = a bag of types | `typename SPEC::STATE` is compile-time member access |
| `auto DYNAMICS` | a function passed as a compile-time *value* | `DYNAMICS(...)` calls it, and it inlines |

Everything here is decided **before the program runs**. Metaprogramming is you
writing the rules; the compiler is the program that follows them and emits the
real, fast, specialized code.
