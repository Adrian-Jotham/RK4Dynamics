#ifndef QUADSIM_INTEGRATORS_H
#define QUADSIM_INTEGRATORS_H

// ═════════════════════════════════════════════════════════════════════════════
// quadsim/integrators.h   —   TODO #3 (YOU IMPLEMENT THIS)
//
// Classical 4th-order Runge–Kutta, generic over BOTH the state type and the
// dynamics function. Reference: external/rl_tools/.../integrators.h (rk4).
//
// THE METAPROGRAMMING IDEA
//   `DYNAMICS` is a non-type template parameter (`auto`): a function pointer
//   fixed at compile time. Because the compiler knows exactly which function it
//   is, it inlines the dynamics straight into RK4 — zero call overhead, full
//   optimization — while the SAME rk4 works for any state layout or vehicle.
//   The dynamics signature it expects is:
//       DYNAMICS(device, params, state_in, action, state_change_out)
//
// RK4 (for xdot = f(x, u), fixed u over the step):
//       k1 = f(x)
//       k2 = f(x + dt/2 · k1)
//       k3 = f(x + dt/2 · k2)
//       k4 = f(x + dt    · k3)
//       x_next = x + dt/6 · (k1 + 2·k2 + 2·k3 + k4)
//
// You only have whole-STATE arithmetic from state_ops.h:
//     scalar_multiply(device, in, s, out)              out = in * s
//     scalar_multiply_accumulate(device, in, s, out)   out += in * s
//     add_accumulate(device, in, out)                  out += in
//
// CLUE — a register-frugal evaluation order (matches the real codebase) that
// accumulates the weighted sum directly into k1:
//     next_state = state;  STATE& k1 = next_state;
//     DYNAMICS(device, params, state, action, k1);     // k1 = f(x)
//     STATE var = state;
//     scalar_multiply(device, k1, dt/2, var);          // var = dt/2 · k1
//     { STATE k2 = state; add_accumulate(device, state, var);   // var = x + dt/2·k1
//       DYNAMICS(device, params, var, action, k2);     // k2 = f(var)
//       scalar_multiply(device, k2, dt/2, var);        // var = dt/2 · k2
//       scalar_multiply_accumulate(device, k2, 2, k1); } // k1 += 2·k2
//     { STATE k3 = state; add_accumulate(device, state, var);   // var = x + dt/2·k2
//       DYNAMICS(device, params, var, action, k3);
//       scalar_multiply(device, k3, dt, var);          // var = dt · k3
//       scalar_multiply_accumulate(device, k3, 2, k1); } // k1 += 2·k3
//     { STATE k4 = state; add_accumulate(device, state, var);   // var = x + dt·k3
//       DYNAMICS(device, params, var, action, k4);
//       add_accumulate(device, k4, k1); }              // k1 += k4
//     scalar_multiply(device, k1, dt/6, ...);          // dt/6 · (k1+2k2+2k3+k4)
//     add_accumulate(device, state, k1);               // x_next = x + that
// (Watch the add_accumulate aliasing: `add_accumulate(device, state, var)` means
//  var += state, so build `var` as the *increment* first, then add state.)
// ═════════════════════════════════════════════════════════════════════════════

#include "state.h"

namespace quadsim::integrators {

    // Provided for reference — explicit Euler, the 1-line cousin of RK4.
    template <typename DEVICE, typename T, typename PARAMS, typename STATE, int ACTION_DIM, auto DYNAMICS>
    void euler(DEVICE& device, const PARAMS& params, const STATE& state,
               const T action[ACTION_DIM], const T dt, STATE& next_state) {
        DYNAMICS(device, params, state, action, next_state);   // next = f(x)
        scalar_multiply(device, next_state, dt, next_state);   // next = dt·f(x)
        add_accumulate(device, state, next_state);             // next = x + dt·f(x)
    }

    template <typename DEVICE, typename T, typename PARAMS, typename STATE, int ACTION_DIM, auto DYNAMICS>
    void rk4(DEVICE& device, const PARAMS& params, const STATE& state,
             const T action[ACTION_DIM], const T dt, STATE& next_state) {
        // TODO: implement RK4 using the CLUE above. End with the integrated
        //       result in `next_state`.
        next_state = state;
        STATE& k1 = next_state;
        DYNAMICS(device, params, state, action, k1);          // k1 = f(x)

        STATE var = state;
        scalar_multiply(device, k1, dt / 2, var);             // var = dt/2·k1
        {
            STATE k2 = state;
            add_accumulate(device, state, var);               // var = x + dt/2·k1
            DYNAMICS(device, params, var, action, k2);
            scalar_multiply(device, k2, dt / 2, var);         // var = dt/2·k2
            scalar_multiply_accumulate(device, k2, 2, k1);    // k1 += 2·k2
        }
        {
            STATE k3 = state;
            add_accumulate(device, state, var);               // var = x + dt/2·k2
            DYNAMICS(device, params, var, action, k3);
            scalar_multiply(device, k3, dt, var);             // var = dt·k3
            scalar_multiply_accumulate(device, k3, 2, k1);    // k1 += 2·k3
        }
        {
            STATE k4 = state;
            add_accumulate(device, state, var);               // var = x + dt·k3
            DYNAMICS(device, params, var, action, k4);
            add_accumulate(device, k4, k1);                   // k1 += k4
        }
        scalar_multiply(device, k1, dt / 6, k1);              // dt/6·(k1+2k2+2k3+k4)
        add_accumulate(device, state, k1);                    // x_next = x + that

    }
}

#endif
