# 3D Shipping Simulator

Shipping poly mailer calculator (polyethylene plastic envelopes) with a real-time 3D physics simulation of the film. Target: **https://shipping.bebou.app**.

You enter the box dimensions and the bubble wrap. The site gives the smallest poly mailer that closes with room to spare, then the smallest one that closes when squeezed (film stretched, bubbles compressed). A simulation shows the result, with a tension map of the film.

## Tech stack

| Part | Tech |
|---|---|
| UI | Next.js 16 (App Router, static export), React 19, TypeScript |
| 3D rendering | Three.js |
| Simulation | Rust → WebAssembly (`sim/`), in a Web Worker. Its steps run on the GPU with WebGPU (WGSL compute shaders driven by wgpu, ~17,000 film points), or on the CPU without it (~5,000 points) |
| Hosting | Cloudflare Workers (static assets), custom domain `shipping.bebou.app` |
| CI/CD | Shared org workflow (`npm run ci`, then `wrangler deploy` on `main`) |

## Getting started

Needs Rust with the WebAssembly target and `wasm-pack` (once):

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-pack
```

```bash
nvm use            # Node 22
npm install
npm run dev        # builds the wasm engine, then http://localhost:3000
```

## Commands

| Command | Purpose |
|---|---|
| `npm run dev` | wasm build + development server |
| `npm run build:wasm` | compiles `sim/` to WebAssembly (SIMD) |
| `npm run build` | static export into `out/` |
| `npm run build:all` | wasm + site |
| `npm test` | Vitest tests (poly mailer fit) |
| `npm run test:rust` | Rust engine tests (film, parcel, hand) |
| `npm run typecheck` | TypeScript check |
| `npm run preview` | build + `wrangler dev` (as in production) |
| `npm run deploy` | full build + `wrangler deploy` from your machine |

Physics checks (`cargo test --release --manifest-path sim/Cargo.toml <name> -- --ignored --nocapture`): `diag` prints film and parcel accelerations per scenario (jumps), `diag_carry_hz` the jumps while carrying at the browser's mesh at 60 and 120 Hz, with the worst film points, `diag_hand_inside` how far the film cuts into the parcel while the hand drags the bag, `bench` the CPU compute per frame, `bench_gpu` CPU vs GPU at finer meshes, `print_fine` the physics at a finer mesh on the GPU.

## Layout

```
sim/                      Rust engine (XPBD) + wasm-bindgen binding
  src/engine.rs           CPU engine and reference: film, steps, metrics + tests
  src/parcel.rs           the parcel: rigid body with rotation, floor, hand link
  src/hand.rs             pulling the bag: rupture point
  src/gpu.rs              GPU engine (wgpu): buffers, one compute pass per frame + GPU tests
  src/kernels.wgsl        the steps as compute shaders, function by function
  src/lib.rs              API exposed to JavaScript (Sim on the CPU, GpuSim on the GPU)
src/
  app/                    Next.js page, styles
  components/
    ShippingCalculator.tsx  settings, ticket, list of sizes
    Stage.tsx               3D scene, mouse, indicators, toys
  lib/fit.ts              poly mailer fit (with room / squeezed)
  sim/
    types.ts              engine interface (matches sim/src/lib.rs)
    pose.ts               parcel pose, points in the parcel frame
    sim.worker.ts         Web Worker: loads the wasm, adapts the substeps
    client.ts             UI-side driver for the worker
  three/                  Three.js rendering, generated textures
scripts/build-wasm.mjs    wasm-pack → public/wasm/
wrangler.jsonc            "shipping" Worker, assets ./out, domain shipping.bebou.app
```

## The simulation in short

- **Poly mailer**: two sheets of particles welded around the edge, plus an adhesive flap that folds and sticks: a 0.5 cm grid (~17,000 points) on the GPU, ~1 cm (~5,000) on the CPU.
- **Solver**: small-step XPBD in fixed steps (1/960 s at 1 cm, shorter on a finer mesh; a frame runs as many as its duration needs, and when the computer is too slow, time slows down instead of the steps getting longer), one constraint pass per step in parallel colors, Verlet integration.
- **GPU**: one compute pass per frame (parcel, film, constraints by color, long-range limits, contacts, parcel again, per step), then the state is read back for rendering. Sums use integer atomics, so the GPU adds exactly what the CPU adds.
- **Film**: elastic up to the set stretch limit, then a hard stop. It wrinkles rather than compresses. Weak bending, with no stiffness across the flap fold.
- **Bubble wrap**: soft layer (compliance), then a hard stop at maximum compression.
- **Parcel**: rigid box with rotation under gravity (mass from the weight setting), resting on the floor by its corners with friction. The film pushes it by the real mass ratio, so the bag can carry it. Held directly by a point ("Carry parcel"), it hangs and swings.
- **Hand**: grabbing the bag holds an 8 cm patch of film. Long-range limits keep every film point within its length along the film from the hand, and where the film is taut toward the hand it cannot give way: the parcel takes the push, so the film carries it. The force on the hand (N) comes from those corrections; past the film's strength (10 MPa × 8 cm × thickness) the hand stops: the rupture point.
- **Continuous collisions**: a particle that enters the parcel exits through the face it came from at the previous substep, so no tunneling when the parcel is moved fast.
- **Air**: drag along the normal (the film floats), internal pressure ("Air inside"), gusty wind.
- **Measurements**: girth stretch (perimeter of the film around the parcel compared with the flat film, the quantity the fit calculation predicts), local peak (98th percentile) and visible displacement from one frame to the next (sleep once everything has settled).

The CPU engine is the reference: the GPU tests run the same scenarios on both and compare them (the first frames agree to hundredths of a millimetre; after a drop, the wrinkles are chaotic on either engine, so the tests then compare the parcel, the girth and the forces).

## Deployment

A push to `main` tests and deploys the app to `shipping.bebou.app` via GitHub Actions. From your machine: `npm run deploy` (after `npx wrangler login`).

## Ideas

- Film self-collisions (disabled for now: they made the film vibrate near the welds).
- Non-box-shaped parcels.
- `SharedArrayBuffer` between the worker and the renderer (requires the COOP/COEP headers) to avoid copying the positions every frame.
