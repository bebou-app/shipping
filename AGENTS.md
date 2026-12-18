# Notes for agents

Project: poly mailer calculator + 3D simulation of the film (see README.md). The UI and all text are in English.

## Useful commands
- `npm run dev`: builds the wasm engine, then the development server
- `npm run build:wasm`: Rust engine → `public/wasm/` (needs `wasm32-unknown-unknown` + `wasm-pack`)
- `npm test`, `npm run test:rust`, `npm run typecheck` before each commit
- `npm run build`: static export into `out/`

## Rules
- All physics lives in `sim/` (Rust compiled to WebAssembly). The page only renders and sends the pointer. There is no TypeScript engine: do not add one back.
- Two backends, one algorithm. `engine.rs` (with `parcel.rs`, `hand.rs`) is the CPU engine and the reference: each step is a sequence of per-particle / per-constraint functions. `kernels.wgsl` runs the same functions on the GPU (WebGPU in the browser, Metal/Vulkan natively), driven by `gpu.rs`; per-frame work (hand, packing timeline, normals, metrics) stays on the CPU. The browser uses the GPU when it has WebGPU (finer mesh), the CPU otherwise. Any physics change goes into both, kernel by function, and `gpu::tests` must pass (they compare the GPU with the CPU; on a machine without a GPU, such as CI, they skip).
- Parallel-safe by construction: constraints are stored by color (no two in a color share a particle), sums over particles use fixed-point integers (identical in any order, integer atomics on the GPU), taut contacts are listed in parallel and pushed in turn by one thread. Do not add a step that reads what another thread of the same pass writes.
- A finer mesh needs shorter steps (a constraint pass carries a correction about one cell per step): the step scales with the spacing (`Engine::step`), and the compliances with the cell area.
- WGSL: `patch` is a reserved word; WebGPU allows 8 storage buffers per kernel (`collide` uses 7).
- The wasm API (`sim/src/lib.rs`, classes `Sim` and `GpuSim`) must match the `ClothEngine` interface in `src/sim/types.ts`.
- Stability criterion: after settling, visible displacement < 0.03 mm per frame (`frameRms < 0.003`). Do not reintroduce a per-particle "sleep" threshold: it creates stick-slip that makes the film vibrate.
- Units: centimeters and seconds, ground at y = 0, Y axis vertical.
- Fixed time step (`STEP` in `engine.rs`): never make the step length vary with the frame. Velocities are implied by the last two positions, so a longer step rescales them all and the film jumps. The `diag` tests in `engine.rs` measure this.
- The film carries the parcel through its contacts (two-way, by the real mass ratio). Where the film is taut toward the hand (long-range limits from the held patch), the parcel takes the push, up to the film's strength per step. "Toward the hand" is the straight line, like the limits: a smarter rule (film on a face pushes nothing) made the limits and the contacts fight. The film held between the fingers, and a 1.5 cm collar around it, does not touch the parcel: otherwise the fingers and the taut film fought over the parcel, threw it out of the bag, or tore the film at the fingers' edge.
- The grip is measured along the film (geodesic), not in a straight line: a straight-line radius took film from the other sheet and tore it.
- The hand force is low-passed and the long-range slack is constant: tying the slack to the measured force made a feedback loop that shook the film every other frame.
- Film leaves the parcel through the face it came from, whichever sheet it belongs to. A rule from the static first version (the top sheet never leaves through the bottom face) shoved a carried bag's loose end, folded under the parcel, through it: jumps of 10 to 40 cm per frame. `diag_carry_hz` (`gpu.rs`) measures carrying jumps at the browser's mesh at 60 and 120 Hz.
- Film pressed by the load (taut contacts) has Coulomb friction on the parcel (`FILM_FRICTION`), except within `FRICTION_FROM` of the fingers. The long-range limits are straight lines through the parcel: without friction they dragged the film along the faces away from the edges, and links stretched across an edge cut through the drawn parcel by over 2 cm (`diag_hand_inside`). Friction on loose film made stick-slip at rest; near the fingers, stuck film overstretched and snapped. Measuring the limits around the parcel instead (over one or two edges) did not hold up: the parcel no longer lifted from a side seam.
- `npm run ci` (Rust tests, Vitest, typecheck, full build) is what CI runs.
