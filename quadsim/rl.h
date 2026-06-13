#ifndef QUADSIM_RL_H
#define QUADSIM_RL_H

// ─────────────────────────────────────────────────────────────────────────────
// quadsim/rl.h   —   GIVEN umbrella header for the reinforcement-learning library.
//
// Pulls in the environment, replay buffer, TD3 agent, and the TD3 update. The
// update switches to the reference via QUADSIM_USE_SOLUTION, same as the others.
// ─────────────────────────────────────────────────────────────────────────────

#include "rl/environment.h"
#include "rl/replay_buffer.h"
#include "rl/td3_agent.h"

#ifdef QUADSIM_USE_SOLUTION
    #include "../solution/rl/td3_update.h"
#else
    #include "rl/td3_update.h"
#endif

#endif
