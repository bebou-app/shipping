/**
 * Interface of the simulation engine: Rust compiled to WebAssembly (`sim/src/lib.rs`, classes `Sim`
 * on the CPU and `GpuSim` on the GPU).
 * Units: centimeters, seconds. Y axis vertical, ground at y = 0.
 */
export interface EngineConfig {
  /** Flat width of the poly mailer (X axis), excluding the flap. */
  wb: number;
  /** Flat length of the poly mailer (Z axis), excluding the flap. */
  lb: number;
  /** Length of the adhesive flap. */
  flap: number;
  /** Outer half-dimensions of the parcel (box + uncompressed bubble wrap). */
  hx: number;
  hy: number;
  hz: number;
  /** Inner half-dimensions: bubble wrap fully compressed (hard stop). */
  ix: number;
  iy: number;
  iz: number;
  /** Maximum film stretch, as a fraction (0.08 = 8%). */
  stretch: number;
  /** true: full sequence (drop, air pushed out, flap). false: draped start, just the flap. */
  drop: boolean;
}

export interface StepInput {
  frameDt: number;
  speed: number;
  substeps: number;
  wind: boolean;
  air: number;
}

/** Order of the values returned by metrics(). */
export const METRIC = {
  time: 0,
  girth: 1,
  peak: 2,
  ready: 3,
  frameRms: 4,
  boxSpeed: 5,
  /** Highest film strain where the hand holds the bag (0 when not grabbing). */
  grip: 6,
  /** 1 while the hand is held back at the film's rupture point. */
  torn: 7,
  /** Force the film pulls the hand with, N (the parcel's weight when carried, plus the film's pull). */
  force: 8,
  /** Force the film bears in one hand before it tears, N. */
  capacity: 9,
} as const;

export interface ClothEngine {
  particleCount(): number;
  cols(): number;
  rows(): number;
  flapRows(): number;
  topIndices(): Int32Array;
  bottomIndices(): Int32Array;
  /** Advances by realDt seconds at speed, in fixed steps, at most maxSubsteps. Returns the steps run (a Promise on the GPU). */
  advance(realDt: number, speed: number, maxSubsteps: number, wind: boolean, air: number): number | Promise<number>;
  /** Grabs the bag at particle id and pulls toward the pointer at (x, y, z), up to the rupture point. */
  setGrab(id: number, x: number, y: number, z: number): void;
  /** Parcel weight in g and film thickness in µm. */
  setLoad(weightG: number, filmMicrons: number): void;
  clearGrab(): void;
  /** Holds the parcel at an anchor (parcel frame, from its center) from the hand at (x, y, z), by a link of length len. */
  setBoxHeld(held: boolean, ax: number, ay: number, az: number, x: number, y: number, z: number, len: number): void;
  shake(seed: number): void;
  dropFrom(lift: number): boolean;
  setStretch(fraction: number): void;
  positions(): Float32Array;
  strain(): Float32Array;
  /** [x, y, z, vx, vy, vz, qx, qy, qz, qw]: bottom center when flat (the center is y + hy), velocity, rotation. */
  boxState(): Float32Array;
  metrics(): Float32Array;
  free?(): void;
}

/** Height of the parcel's bottom resting on the floor (sim/src/parcel.rs). */
export const BOX_FLOOR = 0.26;
