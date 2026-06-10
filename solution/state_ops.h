#ifndef QUADSIM_STATE_OPS_H
#define QUADSIM_STATE_OPS_H
// REFERENCE SOLUTION — state arithmetic (do not peek until you have tried!).
#include "../quadsim/state.h"

namespace quadsim {

    // scalar_multiply : out = in * scalar
    template <typename DEVICE, typename T, typename T2>
    void scalar_multiply(DEVICE&, const StateBase<T>& in, T2 s, StateBase<T>& out) {
        for (int i = 0; i < 3; i++) {
            out.position[i]         = s * in.position[i];
            out.orientation[i]      = s * in.orientation[i];
            out.linear_velocity[i]  = s * in.linear_velocity[i];
            out.angular_velocity[i] = s * in.angular_velocity[i];
        }
        out.orientation[3] = s * in.orientation[3];
    }
    template <typename DEVICE, typename T, typename T2, typename NEXT>
    void scalar_multiply(DEVICE& d, const StateRotors<T, NEXT>& in, T2 s, StateRotors<T, NEXT>& out) {
        scalar_multiply(d, static_cast<const NEXT&>(in), s, static_cast<NEXT&>(out));
        for (int i = 0; i < 4; i++) out.rpm[i] = s * in.rpm[i];
    }

    // scalar_multiply_accumulate : out += in * scalar
    template <typename DEVICE, typename T, typename T2>
    void scalar_multiply_accumulate(DEVICE&, const StateBase<T>& in, T2 s, StateBase<T>& out) {
        for (int i = 0; i < 3; i++) {
            out.position[i]         += s * in.position[i];
            out.orientation[i]      += s * in.orientation[i];
            out.linear_velocity[i]  += s * in.linear_velocity[i];
            out.angular_velocity[i] += s * in.angular_velocity[i];
        }
        out.orientation[3] += s * in.orientation[3];
    }
    template <typename DEVICE, typename T, typename T2, typename NEXT>
    void scalar_multiply_accumulate(DEVICE& d, const StateRotors<T, NEXT>& in, T2 s, StateRotors<T, NEXT>& out) {
        scalar_multiply_accumulate(d, static_cast<const NEXT&>(in), s, static_cast<NEXT&>(out));
        for (int i = 0; i < 4; i++) out.rpm[i] += s * in.rpm[i];
    }

    // add_accumulate : out += in
    template <typename DEVICE, typename T>
    void add_accumulate(DEVICE&, const StateBase<T>& in, StateBase<T>& out) {
        for (int i = 0; i < 3; i++) {
            out.position[i]         += in.position[i];
            out.orientation[i]      += in.orientation[i];
            out.linear_velocity[i]  += in.linear_velocity[i];
            out.angular_velocity[i] += in.angular_velocity[i];
        }
        out.orientation[3] += in.orientation[3];
    }
    template <typename DEVICE, typename T, typename NEXT>
    void add_accumulate(DEVICE& d, const StateRotors<T, NEXT>& in, StateRotors<T, NEXT>& out) {
        add_accumulate(d, static_cast<const NEXT&>(in), static_cast<NEXT&>(out));
        for (int i = 0; i < 4; i++) out.rpm[i] += in.rpm[i];
    }
}
#endif
