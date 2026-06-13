# The live UI — how it's wired

A browser-based 3D viewer that watches the trained policy fly, streamed live from
the C++ simulator. No build tools, no npm, no WebSocket library — just a C++
binary and vendored Three.js.

```
  C++ (serve.cpp)                         Browser (ui/)
  ┌────────────────────┐   HTTP/SSE     ┌──────────────────────┐
  │ load actor.txt     │  ───────────▶  │ EventSource('/stream')│
  │ N drones × sim+ctrl │  data: {json} │ Three.js scene        │
  │ JSON telemetry/frame│  ───────────▶  │ drones + ghosts +     │
  │ (50 fps)           │                │ error lines + graphs  │
  └────────────────────┘                └──────────────────────┘
```

## Run

```bash
./train.sh solution 250000 actor.txt   # produce a policy (Lesson 3)
./serve.sh actor.txt 8000 9            # serve it (actor, port, #drones)
# open http://localhost:8000
```

If `actor.txt` is missing the drones fall back to a bare hover so you can still
see the pipeline; train first for real flight.

## What you see

- **Grid of drones**, each an independent closed-loop controller (Lesson 4).
- **Green ghost ring** = that drone's current target (a slow orbit around its cell).
- **Red line** = live position error the controller is driving to zero.
- **Telemetry graph** (drone 0): position error, vertical speed, mean rotor speed.
- Rotors spin at a rate reflecting their commanded rpm; CW/CCW pairs are colored.

Drag to orbit · scroll to zoom.

## Why these technology choices

- **Server-Sent Events (SSE), not WebSockets.** SSE is plain HTTP — the server
  keeps a response open and writes `data: <json>\n\n` lines; the browser's built-in
  `EventSource` reads them. One-directional server→browser is all telemetry needs,
  and it removes the WebSocket handshake/framing/ masking entirely. The whole
  server is ~120 lines of POSIX sockets (`quadsim/server/http_server.h`).
- **Vendored Three.js** (`ui/lib/`, copied from the l2f viewer). No package manager;
  an HTML `importmap` points `import 'three'` at the local file. Dependency-free in
  the sense that matters here: nothing to install.
- **Z-up scene.** The simulator is z-up (gravity along −z), so the viewer sets
  `camera.up = (0,0,1)` and uses simulator coordinates directly — no axis swap,
  fewer bugs. Quaternions map `[w,x,y,z]` (sim) → `[x,y,z,w]` (Three.js).

## Files

| file | role |
|------|------|
| `serve.cpp` | loads the actor, flies the drones, streams JSON telemetry |
| `quadsim/server/http_server.h` | the tiny HTTP + SSE server (POSIX sockets) |
| `ui/index.html` | page + `importmap` for the vendored Three.js |
| `ui/app.js` | scene, drones, ghosts/error lines, telemetry graph, SSE client |
| `ui/style.css` | HUD styling |
| `ui/lib/` | vendored `three.module.js` + `OrbitControls.js` |

## Extending it

- **Stream training, not just flight:** have `train_hover.cpp` host the same SSE
  endpoint and push a frame every K steps — watch the policy improve live.
- **More telemetry:** the JSON frame already carries `v`, `w`, `rpm`, `tgt`; add
  series to `SERIES` in `app.js` to plot them.
- **Trails:** keep a ring buffer of past positions per drone and draw a fading
  `THREE.Line` — a nice addition the base build leaves out.
