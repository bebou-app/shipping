/// <reference lib="webworker" />
/**
 * Simulation thread: runs the Rust engine compiled to WebAssembly (public/wasm, built by
 * `npm run build:wasm`), with its steps on the GPU (WebGPU) when the browser has it, on the CPU
 * otherwise. Rendering stays on the main thread.
 */
import type { FromWorker, ToWorker } from './protocol';
import { METRIC, type ClothEngine, type EngineConfig } from './types';

declare const self: DedicatedWorkerGlobalScope;

type EngineArgs = (number | boolean)[];
interface WasmModule {
  default: (opts: { module_or_path: string }) => Promise<unknown>;
  Sim: new (...args: EngineArgs) => ClothEngine;
  GpuSim: { create: (...args: EngineArgs) => Promise<ClothEngine & { adapter(): string }> };
}

let wasm: WasmModule | null = null;
let engine: ClothEngine | null = null;
/** False once WebGPU failed: the CPU engine from then on. */
let gpuOk = true;
let gen = 0;
/** Most fixed steps per frame: lowered when the computer is too slow (time then slows down). */
let maxSteps = 32;
let steps = 0;
let stepMsAvg = 4;
let quiet = 0;
let sleeping = false;
let lastInputs = '';

async function loadWasm(): Promise<WasmModule> {
  if (wasm) return wasm;
  const base = self.location.origin;
  const mod = (await import(/* webpackIgnore: true */ /* turbopackIgnore: true */ `${base}/wasm/shipping_sim.js`)) as WasmModule;
  await mod.default({ module_or_path: `${base}/wasm/shipping_sim_bg.wasm` });
  return (wasm = mod);
}

async function create(w: WasmModule, cfg: EngineConfig): Promise<ClothEngine> {
  const args: EngineArgs = [cfg.wb, cfg.lb, cfg.flap, cfg.hx, cfg.hy, cfg.hz, cfg.ix, cfg.iy, cfg.iz, cfg.stretch, cfg.drop];
  if (gpuOk && 'gpu' in self.navigator) {
    try {
      const g = await w.GpuSim.create(...args);
      console.info(`[simulation] GPU: ${g.adapter()}, ${g.particleCount()} film points`);
      return g;
    } catch (err) {
      gpuOk = false;
      console.info('[simulation] no WebGPU, CPU engine:', err);
    }
  }
  return new w.Sim(...args);
}

const post = (msg: FromWorker, transfer: Transferable[] = []) => self.postMessage(msg, transfer);
const wake = () => { sleeping = false; quiet = 0; };

async function handle(msg: ToWorker) {
  if (msg.type === 'init') {
    const w = await loadWasm();
    engine?.free?.();
    engine = null;
    engine = await create(w, msg.cfg);
    gen = msg.gen;
    wake();
    post({
      type: 'topology', gen,
      n: engine.particleCount(), cols: engine.cols(), rows: engine.rows(), flapRows: engine.flapRows(),
      top: engine.topIndices(), bottom: engine.bottomIndices(),
    });
    return;
  }
  if (!engine) return;
  if (msg.type === 'shake') { engine.shake(msg.seed); wake(); return; }
  if (msg.type === 'drop') { if (engine.dropFrom(msg.lift)) wake(); return; }
  if (msg.type === 'stretch') { engine.setStretch(msg.value); wake(); return; }
  if (msg.type === 'step') {
    const inputs = JSON.stringify([msg.wind, msg.air, msg.grab, msg.box, msg.speed]);
    if (inputs !== lastInputs || msg.grab || msg.box || msg.wind) wake();
    lastInputs = inputs;
    engine.setLoad(msg.load.weight, msg.load.film);
    if (msg.grab) engine.setGrab(msg.grab.id, msg.grab.x, msg.grab.y, msg.grab.z);
    else engine.clearGrab();
    if (msg.box) engine.setBoxHeld(true, msg.box.ax, msg.box.ay, msg.box.az, msg.box.x, msg.box.y, msg.box.z, msg.box.len);
    else engine.setBoxHeld(false, 0, 0, 0, 0, 0, 0, 0);

    if (sleeping) {
      post({ type: 'frame', gen, box: engine.boxState(), metrics: engine.metrics(), substeps: 0, stepMs: 0, sleeping: true });
      return;
    }
    const t0 = performance.now();
    steps = await engine.advance(msg.frameDt, msg.speed, maxSteps, msg.wind, msg.air);
    const ms = performance.now() - t0;
    // aim for less than 9 ms of compute per frame: fewer steps per frame means slow motion, never
    // longer steps (they would make the film jump)
    stepMsAvg = stepMsAvg * 0.9 + ms * 0.1;
    if (stepMsAvg > 9 && maxSteps > 4) { maxSteps -= 2; stepMsAvg = 7; }
    else if (stepMsAvg < 4 && maxSteps < 64) { maxSteps += 2; stepMsAvg = 6; }

    const metrics = engine.metrics();
    const calm = !msg.wind && msg.air === 0 && !msg.grab && !msg.box && metrics[METRIC.ready] === 1;
    quiet = calm && metrics[METRIC.frameRms] < 0.002 && metrics[METRIC.boxSpeed] < 0.5 ? quiet + 1 : 0;
    if (quiet > 30) sleeping = true;

    const positions = engine.positions(), strain = engine.strain();
    post({ type: 'frame', gen, positions, strain, box: engine.boxState(), metrics, substeps: steps, stepMs: ms, sleeping },
      [positions.buffer, strain.buffer]);
  }
}

// one message at a time: a GPU frame is read back asynchronously, and a message handled meanwhile
// (a shake, a new grab) would be overwritten by its results
let queue: Promise<void> = Promise.resolve();
self.onmessage = (ev: MessageEvent<ToWorker>) => {
  queue = queue.then(() => handle(ev.data)).catch((err) => {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  });
};
