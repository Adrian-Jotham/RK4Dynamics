#ifndef QUADSIM_DYNAMICS_H
#define QUADSIM_DYNAMICS_H

// ═════════════════════════════════════════════════════════════════════════════
// quadsim/dynamics.h   —   TODO #2 (YOU IMPLEMENT THIS)
//
// The continuous-time equations of motion: given a state and the 4 rotor speeds,
// compute the time-derivative `state_change` (xdot). RK4 calls this 4 times.
//
// Like the state, the dynamics is layered:
//   • multirotor_dynamics(StateBase&)   — the 6-DOF rigid body.
//   • multirotor_dynamics(StateRotors&) — adds the first-order motor lag, then
//                                         defers the rigid body to the base.
//   • multirotor_dynamics_dispatch(...) — a thin non-overloaded wrapper so the
//                                         function can be passed to RK4 as a
//                                         template parameter (see CLUE at bottom).
//
// Reference for the exact physics: operations_generic.h lines 121–204.
// ═════════════════════════════════════════════════════════════════════════════

#include "math.h"
#include "state.h"

namespace quadsim {

    // ── Rigid body (StateBase) ───────────────────────────────────────────────
    // `action` here is the 4 *actual rotor speeds* (rpm), NOT the normalized
    // command. Thrust per rotor = c0 + c1*rpm + c2*rpm^2.
    template <typename DEVICE, typename T, typename PARAMETERS>
    void multirotor_dynamics(DEVICE& device, const PARAMETERS& params,
                             const StateBase<T>& state, const T* action,
                             StateBase<T>& state_change) {
        T thrust[3] = {0, 0, 0};
        T torque[3] = {0, 0, 0};
        
        // STEP A — accumulate body-frame thrust[3] and torque[3] over 4 rotors:
        //   thrust_mag = c0 + c1*rpm + c2*rpm^2
        //   thrust    += thrust_dir[i]  * thrust_mag
        //   torque    += torque_dir[i]  * (thrust_mag * torque_constant)   (drag/yaw)
        //   torque    += rotor_pos[i] × (thrust_dir[i] * thrust_mag)       (r × F)
        for (int i = 0; i < 4; i++){
            T rpm = action[i];
            T mag = params.dynamics.thrust_constants[0] //thrust magnitude in Newton scalar convention
                + params.dynamics.thrust_constants[1] * rpm
                + params.dynamics.thrust_constants[2] * rpm * rpm;
            T rotor_thrust[3];
            vec::scalar_multiply<T, 3>(params.dynamics.rotor_thrust_directions[i], mag, rotor_thrust);
            vec::add_accumulate<T, 3>(rotor_thrust, thrust);
            vec::scalar_multiply_accumulate<T, 3>(params.dynamics.rotor_torque_directions[i], mag * params.dynamics.torque_constant, torque);
            vec::cross_product_accumulate<T>(params.dynamics.rotor_positions[i], rotor_thrust, torque);
        }

        // STEP B — position derivative = linear_velocity (already world frame).
        for(int i = 0; i < 3; i++){
            state_change.position[i] = state.linear_velocity[i];
        }
        // STEP C — orientation derivative = quat::derivative(orientation, omega).
        quat::derivative<T>(state.orientation, state.angular_velocity, state_change.orientation);
        
        // STEP D — linear acceleration (world):
        //   rotate body-frame thrust into world with quat::rotate_vector,
        //   divide by mass, then add gravity.
        quat::rotate_vector<T>(state.orientation, thrust, state_change.linear_velocity);
        vec::scalar_multiply<T, 3>(state_change.linear_velocity, (T)1 / params.dynamics.mass, state_change.linear_velocity);
        vec::add_accumulate<T, 3>(params.dynamics.gravity, state_change.linear_velocity);

        // STEP E — angular acceleration (body):
        //   Jw      = J * omega
        //   w_x_Jw  = omega × Jw
        //   rhs     = torque - w_x_Jw
        //   ang_acc = J_inv * rhs
        T Jw[3], w_x_Jw[3], rhs[3];
        vec::matrix_vector_product<T, 3, 3>(params.dynamics.J, state.angular_velocity, Jw);
        vec::cross_product<T>(state.angular_velocity, Jw, w_x_Jw);
        vec::sub<T, 3>(torque, w_x_Jw, rhs);
        vec::matrix_vector_product<T, 3, 3>(params.dynamics.J_inv, rhs, state_change.angular_velocity);
    
        // Use the helpers in quadsim::vec and quadsim::quat. Write into the four
        // arrays of `state_change` (position, orientation, linear_velocity,
        // angular_velocity).
        //
        // TODO: implement STEP A–E.
    }

    // ── Motor lag (StateRotors) ──────────────────────────────────────────────
    // The rigid body is driven by the *current* rotor speeds (state.rpm); the
    // commanded `action` only pulls rpm toward itself with a time constant.
    template <typename DEVICE, typename T, typename NEXT, typename PARAMETERS>
    void multirotor_dynamics(DEVICE& device, const PARAMETERS& params,
                             const StateRotors<T, NEXT>& state, const T* action,
                             StateRotors<T, NEXT>& state_change) {
        // TODO:
        //  (1) Call the rigid-body overload on the base, passing state.rpm as the
        //      action:
        //        multirotor_dynamics(device, params,
        //                            static_cast<const NEXT&>(state), state.rpm,
        //                            static_cast<NEXT&>(state_change));
        //  (2) rpm derivative: (action[i] - state.rpm[i]) / rpm_time_constant.
        multirotor_dynamics(device, params, static_cast<const NEXT&>(state), state.rpm, static_cast<NEXT&>(state_change));
        for (int i=0; i<4; i++){
            state_change.rpm[i] = (action[i]-state.rpm[i]) / params.dynamics.rpm_time_constant;
        }
    }

    // ── Dispatch wrapper ─────────────────────────────────────────────────────
    // CLUE: RK4 receives the dynamics as `auto DYNAMICS` (a compile-time function
    // pointer). It cannot deduce which overload you mean from an overload set, so
    // we wrap the call in this single, non-overloaded function and pass *its*
    // address. Leave this as-is once the two overloads above compile.
    template <typename DEVICE, typename T, typename PARAMETERS, typename STATE>
    void multirotor_dynamics_dispatch(DEVICE& device, const PARAMETERS& params,
                                      const STATE& state, const T* action, STATE& state_change) {
        multirotor_dynamics(device, params, state, action, state_change);
    }
}

#endif
