import type { Frame, FromWorker, StepRequest, ToWorker, Topology } from './protocol';
import type { EngineConfig } from './types';

/** Main-thread side: drives the simulation Web Worker, one frame in flight at a time. */
export class SimClient {
  private worker: Worker;
  private gen = 0;
  private inFlight = false;
  private ready = false;

  constructor(
    private onTopology: (t: Topology) => void,
    private onFrame: (f: Frame) => void,
    private onError: (message: string) => void = (m) => console.error('[simulation]', m),
  ) {
    this.worker = new Worker(new URL('./sim.worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (ev: MessageEvent<FromWorker>) => {
      const msg = ev.data;
      if (msg.type === 'topology') {
        if (msg.gen !== this.gen) return;
        this.ready = true;
        this.inFlight = false;
        this.onTopology(msg);
      } else if (msg.type === 'frame') {
        this.inFlight = false;
        if (msg.gen === this.gen) this.onFrame(msg);
      } else if (msg.type === 'error') {
        this.inFlight = false;
        this.onError(msg.message);
      }
    };
  }

  private send(msg: ToWorker) { this.worker.postMessage(msg); }

  init(cfg: EngineConfig) {
    this.gen += 1;
    this.ready = false;
    this.inFlight = false;
    this.send({ type: 'init', gen: this.gen, cfg });
  }

  /** Requests a frame if the previous one has come back. Returns whether it was sent. */
  step(req: Omit<StepRequest, 'type'>) {
    if (!this.ready || this.inFlight) return false;
    this.inFlight = true;
    this.send({ type: 'step', ...req });
    return true;
  }

  shake() { this.send({ type: 'shake', seed: Math.floor(Math.random() * 1e6) }); }
  drop(lift = 40) { this.send({ type: 'drop', lift }); }
  setStretch(value: number) { this.send({ type: 'stretch', value }); }
  dispose() { this.worker.terminate(); }
}
