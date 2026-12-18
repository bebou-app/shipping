/** Parcel pose from the engine's boxState(), and points in the parcel frame. */
import type { Frame } from './protocol';

export type Vec = { x: number; y: number; z: number };
/** Bottom center when flat (center = y + hy), rotation, half-dimensions. */
export interface Pose { x: number; y: number; z: number; qx: number; qy: number; qz: number; qw: number; hx: number; hy: number; hz: number }

export const poseOf = (f: Frame, c: { hx: number; hy: number; hz: number }): Pose => ({
  x: f.box[0], y: f.box[1], z: f.box[2], qx: f.box[6], qy: f.box[7], qz: f.box[8], qw: f.box[9], hx: c.hx, hy: c.hy, hz: c.hz,
});

/** A world point in the parcel frame, from its center. */
export function toParcel(b: Pose, p: Vec): Vec {
  const { qx, qy, qz, qw } = b;
  const wx = p.x - b.x, wy = p.y - (b.y + b.hy), wz = p.z - b.z;
  const tx = 2 * (qz * wy - qy * wz), ty = 2 * (qx * wz - qz * wx), tz = 2 * (qy * wx - qx * wy);
  return { x: wx + qw * tx + (qz * ty - qy * tz), y: wy + qw * ty + (qx * tz - qz * tx), z: wz + qw * tz + (qy * tx - qx * ty) };
}
