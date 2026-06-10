#ifndef QUADSIM_STATE_OPS_H
#define QUADSIM_STATE_OPS_H

// ═════════════════════════════════════════════════════════════════════════════
// quadsim/state_ops.h   —   TODO #1 (YOU IMPLEMENT THIS)
//
// RK4 needs to do arithmetic on whole states: k1*dt, state + k2, etc. But a
// "state" is a compile-time stack of components (StateBase, then StateRotors on
// top — Note 3 in state.h). So we teach the compiler to add and scale states by
// writing ONE overload per component that handles its own fields and then
// *recurses into its base* with a static_cast.
//
// This is the heart of the metaprogramming paradigm: no runtime `if`, no virtual
// calls — the recursion is resolved at compile time by overload resolution on
// the component type. Add a new component later and the integrator never changes.
//
// You must implement THREE operations, each with TWO overloads
// (StateBase = base case, StateRotors = recursive case):
//
//   1. scalar_multiply(device, in, scalar, out)            out = in * scalar
//   2. scalar_multiply_accumulate(device, in, scalar, out) out += in * scalar
//   3. add_accumulate(device, in, out)                     out += in
//
// CLUES
// • Base case (StateBase): loop the 3-vectors position / linear_velocity /
//   angular_velocity, and don't forget orientation has 4 entries.
// • Recursive case (StateRotors): FIRST forward to the base component, e.g.
//       scalar_multiply(device, static_cast<const NEXT_COMPONENT&>(in), scalar,
//                       static_cast<NEXT_COMPONENT&>(out));
//   THEN handle this layer's own 4 `rpm` entries.
// • Look at operations_generic.h lines 20–114 of the real codebase if you want
//   to see the exact shape — but type it yourself, that's the point.
// ═════════════════════════════════════════════════════════════════════════════

#include "state.h"

namespace quadsim {

    // ── 1. scalar_multiply : out = in * scalar ───────────────────────────────
    template <typename DEVICE, typename T, typename T2>
    void scalar_multiply(DEVICE& device, const StateBase<T>& in, T2 scalar, StateBase<T>& out) {
        // TODO: scale position[3], orientation[4], linear_velocity[3],
        //       angular_velocity[3] by `scalar` into `out`.
        for (int i = 0; i<3; i++) {
            out.position[i] = in.position[i] * scalar;
            out.linear_velocity[i] = in.linear_velocity[i] * scalar;
            out.angular_velocity[i] = in.angular_velocity[i] * scalar;
        }
        for (int i = 0; i<4; i++) {
            out.orientation[i] = in.orientation[i] * scalar;
        }
        //(void)device; (void)in; (void)scalar; (void)out;   // remove when done
    }
    template <typename DEVICE, typename T, typename T2, typename NEXT>
    void scalar_multiply(DEVICE& device, const StateRotors<T, NEXT>& in, T2 scalar, StateRotors<T, NEXT>& out) {
        // TODO: recurse into the base component, then scale the 4 rpm entries.
        scalar_multiply(device, static_cast<const NEXT&>(in), scalar, static_cast<NEXT&>(out));
        for (int i=0; i<4; i++){
            out.rpm[i] = scalar * in.rpm[i]; 
        }
    }

    // ── 2. scalar_multiply_accumulate : out += in * scalar ───────────────────
    template <typename DEVICE, typename T, typename T2>
    void scalar_multiply_accumulate(DEVICE& device, const StateBase<T>& in, T2 scalar, StateBase<T>& out) {
        // TODO
        for( int i = 0; i < 3; i++){
            out.position[i] += scalar * in.position[i];
            out.linear_velocity[i] += scalar * in.linear_velocity[i];
            out.orientation[i] += scalar * in.orientation[i];
            out.angular_velocity[i] += scalar * in.angular_velocity[i];
        }
        out.orientation[3] += scalar * in.orientation[3];
    }

    template <typename DEVICE, typename T, typename T2, typename NEXT>
    void scalar_multiply_accumulate(DEVICE& device, const StateRotors<T, NEXT>& in, T2 scalar, StateRotors<T, NEXT>& out) {
        // TODO
        scalar_multiply_accumulate(device, static_cast<const NEXT&>(in), scalar, static_cast<NEXT&>(out));
        for (int i=0; i<4; i++){
            out.rpm[i] += scalar * in.rpm[i];
        }
    }

    // ── 3. add_accumulate : out += in ────────────────────────────────────────
    template <typename DEVICE, typename T>
    void add_accumulate(DEVICE& device, const StateBase<T>& in, StateBase<T>& out) {
        // TODO
        for( int i = 0; i < 3; i++){
            out.position[i] += in.position[i];
            out.linear_velocity[i] += in.linear_velocity[i];
            out.angular_velocity[i] += in.angular_velocity[i];
        }
        for( int i = 0; i < 4; i++){
            out.orientation[i] += in.orientation[i];
        }
    }
    template <typename DEVICE, typename T, typename NEXT>
    void add_accumulate(DEVICE& device, const StateRotors<T, NEXT>& in, StateRotors<T, NEXT>& out) {
        // TODO
        add_accumulate(device, static_cast<const NEXT&>(in), static_cast<NEXT&>(out));
        for (int i=0; i<4; i++){
            out.rpm[i] += in.rpm[i];
        }
    }
}

#endif
