// ─────────────────────────────────────────────────────────────────────────────
// serve.cpp   —   live 3D visualization server (the UI capstone).
//
// Loads a trained actor, flies a grid of drones toward moving waypoints in the
// Lesson-1 simulator, and streams their telemetry to the browser over SSE. Open
// the printed URL to watch — multiple drones, ghost targets + error vectors, and
// live telemetry graphs.
//
// Build & run:
//     ./serve.sh                 # uses ./actor.txt, port 8000, 9 drones
//     ./serve.sh actor.txt 8000 9
//
// Then open http://localhost:8000
// ─────────────────────────────────────────────────────────────────────────────

#include "quadsim/rl.h"
#include "quadsim/rl/controller.h"
#include "quadsim/server/http_server.h"

#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <sstream>
#include <thread>
#include <chrono>
#include <random>

using T = float;
using namespace quadsim;
using namespace quadsim::rl;
using namespace quadsim::server;

// One simulated drone: its own environment, a home cell, and an orbiting target.
struct Drone {
    Environment<T> env;
    T home[3];
    T target[3];
};

static std::string g_actor_path = "actor.txt";
static int g_num_drones = 9;
static Controller<T> g_controller;
static bool g_have_actor = false;

static void append_vec(std::ostringstream& o, const char* key, const T* v, int n) {
    o << '"' << key << "\":[";
    for (int i = 0; i < n; i++) { if (i) o << ','; o << v[i]; }
    o << ']';
}

// Run one live flight session for a connected browser, streaming until it leaves.
static void stream_flight(Connection& c) {
    begin_sse(c);
    std::mt19937 rng(std::random_device{}());

    // lay the drones out on a grid, hovering at z = 1
    int cols = (int)std::ceil(std::sqrt((double)g_num_drones));
    std::vector<Drone> drones(g_num_drones);
    for (int i = 0; i < g_num_drones; i++) {
        int r = i / cols, cc = i % cols;
        drones[i].home[0] = (T)((cc - (cols - 1) / 2.0) * 1.6);
        drones[i].home[1] = (T)((r  - (cols - 1) / 2.0) * 1.6);
        drones[i].home[2] = (T)1.0;
        // start cleanly at the hover point: upright, still, motors at hover speed.
        // (The policy was trained near a 0.5 m offset, so we keep targets close.)
        auto& s = drones[i].env.state;
        for (int k = 0; k < 3; k++) { s.position[k] = drones[i].home[k]; s.linear_velocity[k] = 0; s.angular_velocity[k] = 0; }
        s.orientation[0] = 1; s.orientation[1] = s.orientation[2] = s.orientation[3] = 0;
        for (int k = 0; k < 4; k++) s.rpm[k] = drones[i].env.hover_rpm;
        for (int k = 0; k < 3; k++) drones[i].target[k] = drones[i].home[k];
    }

    const T dt = drones[0].env.sim.parameters.integration.dt;
    const int substeps = 2;                       // sim steps per streamed frame
    double t = 0;
    for (;;) {
        // advance every drone (same simulation time t for all)
        for (auto& d : drones) {
            // moving waypoint: a slow, small circle around the home cell, kept
            // well inside the policy's training distribution (~0.5 m offsets).
            // d.target[0] = d.home[0] + (T)(0.30 * std::cos(0.4 * t));
            // d.target[1] = d.home[1] + (T)(0.30 * std::sin(0.4 * t));
            // d.target[2] = d.home[2] + (T)(0.15 * std::sin(0.3 * t));
            
            // Alternative: a Lissajous curve that covers more of the state space, but is less intuitive to watch.
            d.target[0] = d.home[0] + (T)(0.3 * std::sin(0.5 * t));
            d.target[1] = d.home[1] + (T)(0.3 * std::sin(0.5 * t) * std::cos(0.5 * t));
            d.target[2] = d.home[2];

            for (int s = 0; s < substeps; s++) {
                T a[4];
                if (g_have_actor) control(g_controller, d.env.state, d.target, a);
                else for (int k = 0; k < 4; k++) a[k] = d.env.hover_action;  // fallback: bare hover
                typename Crazyflie<T>::State next;
                quadsim::step(d.env.device, d.env.sim, d.env.state, a, next);
                d.env.state = next;
            }
        }
        t += substeps * dt;

        // build one JSON telemetry frame
        std::ostringstream o;
        o.precision(4);
        o << "{\"t\":" << t << ",\"drones\":[";
        for (size_t i = 0; i < drones.size(); i++) {
            auto& s = drones[i].env.state;
            T rpm_norm[4];
            T half = (drones[i].env.sim.parameters.dynamics.action_limit.max
                    - drones[i].env.sim.parameters.dynamics.action_limit.min) / 2;
            for (int k = 0; k < 4; k++) rpm_norm[k] = (s.rpm[k] - half) / half;  // ~[-1,1]
            if (i) o << ',';
            o << '{';
            append_vec(o, "p", s.position, 3);            o << ',';
            append_vec(o, "q", s.orientation, 4);         o << ',';
            append_vec(o, "v", s.linear_velocity, 3);     o << ',';
            append_vec(o, "w", s.angular_velocity, 3);    o << ',';
            append_vec(o, "rpm", rpm_norm, 4);            o << ',';
            append_vec(o, "tgt", drones[i].target, 3);
            o << '}';
        }
        o << "]}";

        if (!push_event(c, o.str())) break;          // browser closed the tab
        std::this_thread::sleep_for(std::chrono::milliseconds((int)(substeps * dt * 1000)));
    }
}

int main(int argc, char** argv) {
    if (argc > 1) g_actor_path = argv[1];
    int port = argc > 2 ? std::atoi(argv[2]) : 8000;
    if (argc > 3) g_num_drones = std::atoi(argv[3]);

    g_have_actor = load_controller(g_controller, g_actor_path);
    std::printf("actor: %s\n", g_have_actor ? ("loaded from " + g_actor_path).c_str()
                                            : "NOT FOUND — drones will bare-hover. Train first (./train.sh).");
    std::printf("Serving http://localhost:%d   (%d drones)\n", port, g_num_drones);

    std::string ui_dir = "ui";
    int rc = run(port, [&](const Request& req, Connection& c) {
        if (req.path == "/stream") {
            stream_flight(c);
        } else {
            std::string p = req.path == "/" ? "/index.html" : req.path;
            if (p.find("..") != std::string::npos) { send_text(c, 400, "text/plain", "bad path"); return; }
            send_file(c, ui_dir + p);
        }
    });
    if (rc < 0) std::printf("server failed to start (code %d) — is port %d in use?\n", rc, port);
    return rc;
}
