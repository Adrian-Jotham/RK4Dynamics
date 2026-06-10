#ifndef QUADSIM_INTEGRATORS_H
#define QUADSIM_INTEGRATORS_H
// REFERENCE SOLUTION — RK4.
#include "../quadsim/state.h"

namespace quadsim::integrators {

    template <typename DEVICE, typename T, typename PARAMS, typename STATE, int ACTION_DIM, auto DYNAMICS>
    void euler(DEVICE& device, const PARAMS& params, const STATE& state,
               const T action[ACTION_DIM], const T dt, STATE& next_state) {
        DYNAMICS(device, params, state, action, next_state);
        scalar_multiply(device, next_state, dt, next_state);
        add_accumulate(device, state, next_state);
    }

    template <typename DEVICE, typename T, typename PARAMS, typename STATE, int ACTION_DIM, auto DYNAMICS>
    void rk4(DEVICE& device, const PARAMS& params, const STATE& state,
             const T action[ACTION_DIM], const T dt, STATE& next_state) {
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
