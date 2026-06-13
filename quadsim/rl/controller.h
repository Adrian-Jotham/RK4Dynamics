#ifndef QUADSIM_RL_CONTROLLER_H
#define QUADSIM_RL_CONTROLLER_H

// ─────────────────────────────────────────────────────────────────────────────
// quadsim/rl/controller.h   —   GIVEN (Lesson 4)
//
// A *controller* is the trained actor, used in closed loop to fly the drone. This
// is what the real l2f project flashes onto the Crazyflie: the policy network plus
// the code that turns the current state into the observation it expects.
//
// THE WAYPOINT TRICK (the heart of Lesson 4).
//   The actor was trained to drive its *observed position* to zero (hover at the
//   origin). To make it fly to an arbitrary target, we don't retrain — we just lie
//   to it about where it is: feed it (position − target). The policy dutifully
//   drives that relative position to zero, i.e. flies to the target. One hover
//   policy becomes a go-to-waypoint controller.
//
//   This is exactly how src/trajectory_test.cpp follows a path in the real repo.
// ─────────────────────────────────────────────────────────────────────────────

#include "td3_agent.h"
#include "environment.h"
#include <string>

namespace quadsim::rl {

    template <typename T_T>
    struct Controller {
        using T = T_T;
        static constexpr int OBS_DIM    = Environment<T>::OBS_DIM;     // 18
        static constexpr int ACTION_DIM = Environment<T>::ACTION_DIM;  // 4
        TD3<T, OBS_DIM, ACTION_DIM> agent;   // only the actor is used at run time
    };

    template <typename T>
    bool load_controller(Controller<T>& c, const std::string& path) {
        return load_actor(c.agent, path);
    }

    // Build the observation with position RELATIVE to `target`, then run the actor.
    // `state` is any Lesson-1 multirotor state (StateRotorsFull<T>); `action` is a
    // 4-element output buffer.
    template <typename T, typename STATE>
    void control(Controller<T>& c, const STATE& state, const T target[3], T* action) {
        const T* q = state.orientation;
        T obs[Controller<T>::OBS_DIM];
        // position relative to the active waypoint  ← the whole trick
        obs[0] = state.position[0] - target[0];
        obs[1] = state.position[1] - target[1];
        obs[2] = state.position[2] - target[2];
        // orientation as a rotation matrix (same layout as the training obs)
        obs[3]  = 1 - 2*q[2]*q[2] - 2*q[3]*q[3];
        obs[4]  =     2*q[1]*q[2] - 2*q[0]*q[3];
        obs[5]  =     2*q[1]*q[3] + 2*q[0]*q[2];
        obs[6]  =     2*q[1]*q[2] + 2*q[0]*q[3];
        obs[7]  = 1 - 2*q[1]*q[1] - 2*q[3]*q[3];
        obs[8]  =     2*q[2]*q[3] - 2*q[0]*q[1];
        obs[9]  =     2*q[1]*q[3] - 2*q[0]*q[2];
        obs[10] =     2*q[2]*q[3] + 2*q[0]*q[1];
        obs[11] = 1 - 2*q[1]*q[1] - 2*q[2]*q[2];
        obs[12] = state.linear_velocity[0];  obs[13] = state.linear_velocity[1];  obs[14] = state.linear_velocity[2];
        obs[15] = state.angular_velocity[0]; obs[16] = state.angular_velocity[1]; obs[17] = state.angular_velocity[2];
        // rotor speeds, normalized to ~[-1,1] (must match environment.h::observe)
        const auto& dyn = crazyflie_parameters<T>.dynamics;
        T half = (dyn.action_limit.max - dyn.action_limit.min) / 2;
        obs[18] = state.rpm[0]/half - 1; obs[19] = state.rpm[1]/half - 1;
        obs[20] = state.rpm[2]/half - 1; obs[21] = state.rpm[3]/half - 1;
        act(c.agent, obs, action);
    }
}

#endif
