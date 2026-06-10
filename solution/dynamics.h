#ifndef QUADSIM_DYNAMICS_H
#define QUADSIM_DYNAMICS_H
// REFERENCE SOLUTION — equations of motion.
#include "../quadsim/math.h"
#include "../quadsim/state.h"

namespace quadsim {

    template <typename DEVICE, typename T, typename PARAMETERS>
    void multirotor_dynamics(DEVICE&, const PARAMETERS& params,
                             const StateBase<T>& state, const T* action,
                             StateBase<T>& state_change) {
        T thrust[3] = {0, 0, 0};
        T torque[3] = {0, 0, 0};

        // STEP A — sum rotor thrust (body frame) and torque.
        for (int i = 0; i < 4; i++) {
            T rpm = action[i];
            T mag = params.dynamics.thrust_constants[0]
                  + params.dynamics.thrust_constants[1] * rpm
                  + params.dynamics.thrust_constants[2] * rpm * rpm;
            T rotor_thrust[3];
            vec::scalar_multiply<T, 3>(params.dynamics.rotor_thrust_directions[i], mag, rotor_thrust);
            vec::add_accumulate<T, 3>(rotor_thrust, thrust);
            // reaction (drag) torque about the rotor axis
            vec::scalar_multiply_accumulate<T, 3>(params.dynamics.rotor_torque_directions[i],
                                                  mag * params.dynamics.torque_constant, torque);
            // moment arm: r × F
            vec::cross_product_accumulate<T>(params.dynamics.rotor_positions[i], rotor_thrust, torque);
        }

        // STEP B — position derivative = world-frame velocity.
        for (int i = 0; i < 3; i++) state_change.position[i] = state.linear_velocity[i];

        // STEP C — orientation derivative.
        quat::derivative<T>(state.orientation, state.angular_velocity, state_change.orientation);

        // STEP D — linear acceleration (world): R(q)·thrust / m + g.
        quat::rotate_vector<T>(state.orientation, thrust, state_change.linear_velocity);
        vec::scalar_multiply<T, 3>(state_change.linear_velocity, (T)1 / params.dynamics.mass);
        vec::add_accumulate<T, 3>(params.dynamics.gravity, state_change.linear_velocity);

        // STEP E — angular acceleration (body): J_inv·(torque - omega × Jomega).
        T Jw[3], w_x_Jw[3], rhs[3];
        vec::matrix_vector_product<T, 3, 3>(params.dynamics.J, state.angular_velocity, Jw);
        vec::cross_product<T>(state.angular_velocity, Jw, w_x_Jw);
        vec::sub<T, 3>(torque, w_x_Jw, rhs);
        vec::matrix_vector_product<T, 3, 3>(params.dynamics.J_inv, rhs, state_change.angular_velocity);
    }

    template <typename DEVICE, typename T, typename NEXT, typename PARAMETERS>
    void multirotor_dynamics(DEVICE& device, const PARAMETERS& params,
                             const StateRotors<T, NEXT>& state, const T* action,
                             StateRotors<T, NEXT>& state_change) {
        // rigid body is driven by the CURRENT rotor speeds
        multirotor_dynamics(device, params, static_cast<const NEXT&>(state), state.rpm,
                            static_cast<NEXT&>(state_change));
        // first-order motor lag toward the commanded action
        for (int i = 0; i < 4; i++)
            state_change.rpm[i] = (action[i] - state.rpm[i]) / params.dynamics.rpm_time_constant;
    }

    template <typename DEVICE, typename T, typename PARAMETERS, typename STATE>
    void multirotor_dynamics_dispatch(DEVICE& device, const PARAMETERS& params,
                                      const STATE& state, const T* action, STATE& state_change) {
        multirotor_dynamics(device, params, state, action, state_change);
    }
}
#endif
