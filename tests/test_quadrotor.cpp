// ─────────────────────────────────────────────────────────────────────────────
// tests/test_quadrotor.cpp
//
// Physics sanity checks for your simplified quadrotor + RK4, plus a CSV dump you
// can plot. ZERO dependencies — just a C++17 compiler.
//
// Build & run YOUR implementation:
//     g++ -std=c++17 -O2 -I.. tests/test_quadrotor.cpp -o /tmp/quadtest && /tmp/quadtest
// Build & run the REFERENCE solution (to compare):
//     g++ -std=c++17 -O2 -I.. -DQUADSIM_USE_SOLUTION tests/test_quadrotor.cpp -o /tmp/quadref && /tmp/quadref
//
// (Or just run ./build.sh)
//
// The four checks correspond to physical truths that hold regardless of the
// numerical details — if your dynamics or RK4 is wrong, at least one will fail
// with a clear message pointing you at the bug.
// ─────────────────────────────────────────────────────────────────────────────

#include "quadsim/quadrotor.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

using T = double;
using namespace quadsim;

static int g_failures = 0;

static void check(bool ok, const std::string& name, const std::string& detail = "") {
    std::printf("  [%s] %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(),
                detail.empty() ? "" : "  — ", detail.c_str());
    if (!ok) g_failures++;
}

// rpm that exactly balances gravity, and its normalized [-1,1] command.
static T hover_rpm(const Parameters<T>& p) {
    return std::sqrt(p.dynamics.mass * std::abs(p.dynamics.gravity[2])
                     / (4 * p.dynamics.thrust_constants[2]));
}
static T to_action(const Parameters<T>& p, T rpm) {
    T half = (p.dynamics.action_limit.max - p.dynamics.action_limit.min) / 2;
    return (rpm - p.dynamics.action_limit.min - half) / half;
}

static StateRotorsFull<T> level_state(T rpm) {
    StateRotorsFull<T> s{};
    s.position[0] = s.position[1] = s.position[2] = 0;
    s.orientation[0] = 1; s.orientation[1] = s.orientation[2] = s.orientation[3] = 0;
    for (int i = 0; i < 3; i++) s.linear_velocity[i] = s.angular_velocity[i] = 0;
    for (int i = 0; i < 4; i++) s.rpm[i] = rpm;
    return s;
}

int main() {
    Device device;
    Crazyflie<T> env;
    env.parameters = crazyflie_parameters<T>;
    const auto& p = env.parameters;
    const T hr = hover_rpm(p);
    const T dt = p.integration.dt;

    std::printf("Crazyflie sim — dt=%.3f s, hover rpm=%.1f, hover action=%.4f\n\n",
                dt, hr, to_action(p, hr));

    // ── Check 1: hover equilibrium ───────────────────────────────────────────
    // Start level with motors already at hover speed and command hover. Net
    // force should be ~0: the drone must barely move over 2 s.
    {
        auto s = level_state(hr);
        T a[4]; for (int i = 0; i < 4; i++) a[i] = to_action(p, hr);
        StateRotorsFull<T> n;
        for (int k = 0; k < 200; k++) { step(device, env, s, a, n); s = n; }
        T drift = std::sqrt(s.position[0]*s.position[0] + s.position[1]*s.position[1]
                          + s.position[2]*s.position[2]);
        check(drift < 1e-3, "hover equilibrium",
              "position drift after 2 s = " + std::to_string(drift) + " m");
    }

    // ── Check 2: free fall matches g ─────────────────────────────────────────
    // Motors off (rpm 0, command -1): pure gravity. After t seconds,
    // z = -1/2 g t^2 and vz = -g t. RK4 integrates constant acceleration exactly.
    {
        auto s = level_state(0);
        T a[4]; for (int i = 0; i < 4; i++) a[i] = -1;        // -> 0 rpm
        StateRotorsFull<T> n;
        const int K = 100;                                    // 1.0 s
        for (int k = 0; k < K; k++) { step(device, env, s, a, n); s = n; }
        T t = K * dt;
        T z_expected  = -0.5 * std::abs(p.dynamics.gravity[2]) * t * t;
        T vz_expected = -std::abs(p.dynamics.gravity[2]) * t;
        check(std::abs(s.position[2] - z_expected) < 1e-6
              && std::abs(s.linear_velocity[2] - vz_expected) < 1e-6,
              "free fall = 1/2 g t^2",
              "z=" + std::to_string(s.position[2]) + " (exp " + std::to_string(z_expected)
              + "), vz=" + std::to_string(s.linear_velocity[2]));
    }

    // ── Check 3: symmetric over-thrust climbs straight up ────────────────────
    // All four motors equal and above hover -> ascend with no rotation and no
    // horizontal drift.
    {
        auto s = level_state(hr);
        T a[4]; for (int i = 0; i < 4; i++) a[i] = to_action(p, hr) + 0.1;
        StateRotorsFull<T> n;
        for (int k = 0; k < 100; k++) { step(device, env, s, a, n); s = n; }
        bool up      = s.position[2] > 0.05 && s.linear_velocity[2] > 0;
        bool no_horz = std::abs(s.position[0]) < 1e-9 && std::abs(s.position[1]) < 1e-9;
        bool no_rot  = std::abs(s.angular_velocity[0]) < 1e-9
                    && std::abs(s.angular_velocity[1]) < 1e-9
                    && std::abs(s.angular_velocity[2]) < 1e-9;
        check(up && no_horz && no_rot, "symmetric thrust -> pure climb",
              "z=" + std::to_string(s.position[2]) + " m");
    }

    // ── Check 4: differential CW/CCW thrust yaws (and only yaws) ──────────────
    // Speed up the two +z-reaction rotors (1,3), slow the two -z (0,2). By the
    // arm symmetry roll/pitch cancel, leaving a pure +z body torque.
    {
        auto s = level_state(hr);
        T base = to_action(p, hr);
        T a[4] = { base - 0.05, base + 0.05, base - 0.05, base + 0.05 };
        StateRotorsFull<T> n;
        for (int k = 0; k < 50; k++) { step(device, env, s, a, n); s = n; }
        bool yaw   = s.angular_velocity[2] > 1e-3;            // spins up about +z
        bool clean = std::abs(s.angular_velocity[0]) < 1e-6
                  && std::abs(s.angular_velocity[1]) < 1e-6;
        check(yaw && clean, "differential thrust -> pure yaw",
              "wz=" + std::to_string(s.angular_velocity[2])
              + ", wx=" + std::to_string(s.angular_velocity[0])
              + ", wy=" + std::to_string(s.angular_velocity[1]));
    }

    // ── CSV dump: hover (1s) -> climb (1s) -> hover (1s) ──────────────────────
    {
        std::ofstream csv("trajectory.csv");
        csv << "t,x,y,z,qw,qx,qy,qz,vx,vy,vz,wx,wy,wz,rpm0,rpm1,rpm2,rpm3\n";
        auto s = level_state(hr);
        StateRotorsFull<T> n;
        T t = 0;
        for (int k = 0; k < 300; k++) {
            T cmd = to_action(p, hr) + (k >= 100 && k < 200 ? (T)0.05 : (T)0);
            T a[4]; for (int i = 0; i < 4; i++) a[i] = cmd;
            csv << t;
            csv << ',' << s.position[0] << ',' << s.position[1] << ',' << s.position[2];
            csv << ',' << s.orientation[0] << ',' << s.orientation[1] << ',' << s.orientation[2] << ',' << s.orientation[3];
            csv << ',' << s.linear_velocity[0] << ',' << s.linear_velocity[1] << ',' << s.linear_velocity[2];
            csv << ',' << s.angular_velocity[0] << ',' << s.angular_velocity[1] << ',' << s.angular_velocity[2];
            csv << ',' << s.rpm[0] << ',' << s.rpm[1] << ',' << s.rpm[2] << ',' << s.rpm[3];
            csv << '\n';
            t += step(device, env, s, a, n);
            s = n;
        }
        std::printf("\n  wrote trajectory.csv (300 steps, 3 s)\n");
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
