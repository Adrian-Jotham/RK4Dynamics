#ifndef QUADSIM_NN_H
#define QUADSIM_NN_H

// ─────────────────────────────────────────────────────────────────────────────
// quadsim/nn.h   —   GIVEN umbrella header for the neural-network library.
//
// Include this and you get Dense, MLP, activations, init, and Adam.
//
// Implementation switch (same idea as quadrotor.h): by default you get YOUR
// dense.h; the test harness can define QUADSIM_USE_SOLUTION to pull the reference
// forward/backward instead, so you can compare.
// ─────────────────────────────────────────────────────────────────────────────

#include "nn/activations.h"

#ifdef QUADSIM_USE_SOLUTION
    #include "../solution/nn/dense.h"
#else
    #include "nn/dense.h"
#endif

#include "nn/init.h"     // randomize()        — depends on dense.h
#include "nn/adam.h"     // adam_update()      — depends on dense.h
#include "nn/mlp.h"      // MLP + chaining     — depends on all of the above

#endif
