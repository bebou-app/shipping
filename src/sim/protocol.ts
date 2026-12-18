import type { EngineConfig } from './types';

export interface StepRequest {
  type: 'step';
  frameDt: number;
  speed: number;
  wind: boolean;
  air: number;
  /** Bag grabbed at particle id, pulled toward the pointer at (x, y, z). */
  grab: { id: number; x: number; y: number; z: number } | null;
  /** Parcel held by the hand: anchor (parcel frame, from its center), hand point, link length. */
  box: { ax: number; ay: number; az: number; x: number; y: number; z: number; len: number } | null;
  /** Parcel weight in g and film thickness in µm: whether pulling the bag lifts the parcel. */
  load: { weight: number; film: number };
}

export type ToWorker =
  | { type: 'init'; gen: number; cfg: EngineConfig }
  | StepRequest
  | { type: 'shake'; seed: number }
  | { type: 'drop'; lift: number }
  | { type: 'stretch'; value: number };

export interface Topology {
  gen: number;
  n: number;
  cols: number;
  rows: number;
  flapRows: number;
  top: Int32Array;
  bottom: Int32Array;
}

export interface Frame {
  gen: number;
  /** absent when the simulation is at rest (nothing moved) */
  positions?: Float32Array;
  strain?: Float32Array;
  box: Float32Array;
  metrics: Float32Array;
  substeps: number;
  stepMs: number;
  sleeping: boolean;
}

export type FromWorker =
  | ({ type: 'topology' } & Topology)
  | ({ type: 'frame' } & Frame)
  | { type: 'error'; message: string };
