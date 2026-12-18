//! The parcel: a rigid box (position and rotation) under gravity, resting on the floor by its
//! corners with friction, and hanging from the hand by a rope-like link when carried.
//!
//! Position-based dynamics: each substep predicts the pose (`predict`), lets the film push on it
//! (`push`, from the engine), corrects it (`constrain`: hand link, floor), then derives the velocities
//! from the corrected pose (`finish`). The maths here use mass 1 and the inertia of a solid box; the
//! engine scales the film's pushes by the real mass ratio.

/// Height of the parcel's bottom when it rests on the floor (the film under it).
pub const BOX_FLOOR: f32 = 0.26;
const GRAVITY: f32 = 981.0;
/// Fastest the hand moves the parcel, in cm/s.
const HAND_SPEED: f32 = 220.0;
/// Largest turn per correction, in radians: big corrections spread over substeps.
pub const MAX_TURN: f32 = 0.1;
const FRICTION: f32 = 0.6;

pub type V3 = [f32; 3];

#[inline]
fn len3(v: V3) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Row-major rotation matrix of a unit quaternion [x, y, z, w].
pub fn quat_mat(q: [f32; 4]) -> [f32; 9] {
    let [x, y, z, w] = q;
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}
#[inline]
pub fn mul(r: &[f32; 9], v: V3) -> V3 {
    [
        r[0] * v[0] + r[1] * v[1] + r[2] * v[2],
        r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
        r[6] * v[0] + r[7] * v[1] + r[8] * v[2],
    ]
}
#[inline]
pub fn mul_t(r: &[f32; 9], v: V3) -> V3 {
    [
        r[0] * v[0] + r[3] * v[1] + r[6] * v[2],
        r[1] * v[0] + r[4] * v[1] + r[7] * v[2],
        r[2] * v[0] + r[5] * v[1] + r[8] * v[2],
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct Parcel {
    /// Bottom center when flat: the center is (x, y + hy, z).
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub px: f32,
    pub py: f32,
    pub pz: f32,
    pub v: V3,
    /// Rotation [x, y, z, w], at the start of the substep, and as matrices.
    pub q: [f32; 4],
    pub pq: [f32; 4],
    pub r: [f32; 9],
    pub rp: [f32; 9],
    /// Angular velocity, world frame, rad/s.
    pub w: V3,
    /// Outer half-dimensions (box + bubble wrap) and inner half-width (bubble wrap squashed).
    pub hx: f32,
    pub hy: f32,
    pub hz: f32,
    pub ix: f32,
    /// Held: `anchor` (parcel frame, from the center) hangs from the hand point `s` by a link of
    /// length `len`; `s` follows the requested point `t` at a capped speed.
    pub held: bool,
    /// Set by the engine when the taut film carried the parcel during the substep.
    pub carried: bool,
    pub anchor: V3,
    pub len: f32,
    pub s: V3,
    pub t: V3,
    /// Per substep: the hand point's velocity, the link direction when taut, corners on the floor,
    /// and the vertical speed before the floor (for the bounce).
    hand_v: V3,
    taut: Option<V3>,
    touching: u32,
    fall: f32,
}

impl Parcel {
    pub fn new(hx: f32, hy: f32, hz: f32, ix: f32, y: f32) -> Parcel {
        let id = quat_mat([0.0, 0.0, 0.0, 1.0]);
        Parcel {
            x: 0.0,
            y,
            z: 0.0,
            px: 0.0,
            py: y,
            pz: 0.0,
            v: [0.0; 3],
            q: [0.0, 0.0, 0.0, 1.0],
            pq: [0.0, 0.0, 0.0, 1.0],
            r: id,
            rp: id,
            w: [0.0; 3],
            hx,
            hy,
            hz,
            ix,
            held: false,
            carried: false,
            anchor: [0.0; 3],
            len: 0.0,
            s: [0.0; 3],
            t: [0.0; 3],
            hand_v: [0.0; 3],
            taut: None,
            touching: 0,
            fall: 0.0,
        }
    }

    pub fn center(&self) -> V3 {
        [self.x, self.y + self.hy, self.z]
    }
    pub fn prev_center(&self) -> V3 {
        [self.px, self.py + self.hy, self.pz]
    }
    /// The state as the flat array the GPU kernels use (`kernels.wgsl`, `B_*`). The per-step slots
    /// (grip, hand force, overloaded steps, step counter) start at zero.
    pub fn to_array(&self) -> [f32; 64] {
        let mut a = [0.0f32; 64];
        a[0..3].copy_from_slice(&[self.x, self.y, self.z]);
        a[3..6].copy_from_slice(&[self.px, self.py, self.pz]);
        a[6..9].copy_from_slice(&self.v);
        a[9..13].copy_from_slice(&self.q);
        a[13..17].copy_from_slice(&self.pq);
        a[17..20].copy_from_slice(&self.w);
        a[20..24].copy_from_slice(&[self.hx, self.hy, self.hz, self.ix]);
        a[24] = self.held as u8 as f32;
        a[25] = self.carried as u8 as f32;
        a[26..29].copy_from_slice(&self.anchor);
        a[29] = self.len;
        a[30..33].copy_from_slice(&self.s);
        a[33..36].copy_from_slice(&self.t);
        a[36..39].copy_from_slice(&self.hand_v);
        a[39..42].copy_from_slice(&self.taut.unwrap_or([0.0; 3]));
        a[42] = self.taut.is_some() as u8 as f32;
        a[43] = self.touching as f32;
        a[44] = self.fall;
        a
    }

    /// Back from the GPU's flat array (the fields the kernels change).
    pub fn from_array(&mut self, a: &[f32]) {
        (self.x, self.y, self.z) = (a[0], a[1], a[2]);
        (self.px, self.py, self.pz) = (a[3], a[4], a[5]);
        self.v = [a[6], a[7], a[8]];
        self.q = [a[9], a[10], a[11], a[12]];
        self.pq = [a[13], a[14], a[15], a[16]];
        self.r = quat_mat(self.q);
        self.rp = quat_mat(self.pq);
        self.w = [a[17], a[18], a[19]];
        self.carried = a[25] > 0.5;
        self.s = [a[30], a[31], a[32]];
        self.hand_v = [a[36], a[37], a[38]];
        self.taut = if a[42] > 0.5 { Some([a[39], a[40], a[41]]) } else { None };
        self.touching = a[43] as u32;
        self.fall = a[44];
    }

    /// A world point in the parcel frame (from its center).
    pub fn to_local(&self, p: V3) -> V3 {
        let c = self.center();
        mul_t(&self.r, [p[0] - c[0], p[1] - c[1], p[2] - c[2]])
    }
    /// Tests: turns the parcel upside down in place (half a turn about z). The box looks the same.
    #[cfg(test)]
    pub fn turn_over(&mut self) {
        self.q = [0.0, 0.0, 1.0, 0.0];
        self.pq = self.q;
        self.r = quat_mat(self.q);
        self.rp = self.r;
    }
    /// Linear speed plus the speed of the corners from the spin.
    pub fn speed(&self) -> f32 {
        len3(self.v) + len3(self.w) * self.hx.max(self.hz)
    }
    pub fn state(&self) -> [f32; 10] {
        let [qx, qy, qz, qw] = self.q;
        [self.x, self.y, self.z, self.v[0], self.v[1], self.v[2], qx, qy, qz, qw]
    }
    /// True when resting on the floor and not held.
    pub fn grounded(&self) -> bool {
        !self.held && self.y <= BOX_FLOOR + 0.01
    }

    /// Holds the parcel at `anchor` (parcel frame) from the hand at `target`, by a link of length `len`.
    pub fn set_hold(&mut self, held: bool, anchor: V3, target: V3, len: f32) {
        if !held {
            self.held = false;
            return;
        }
        if !self.held {
            self.s = target;
        }
        self.held = true;
        self.anchor = anchor;
        self.len = len.max(0.0);
        self.t = target;
    }

    pub fn begin_substep(&mut self) {
        self.px = self.x;
        self.py = self.y;
        self.pz = self.z;
        self.pq = self.q;
        self.rp = self.r;
    }

    /// Turns the parcel by the small rotation vector `d` (world frame).
    fn rotate_by(&mut self, d: V3) {
        let [qx, qy, qz, qw] = self.q;
        let mut n = [
            qx + 0.5 * (d[0] * qw + d[1] * qz - d[2] * qy),
            qy + 0.5 * (d[1] * qw + d[2] * qx - d[0] * qz),
            qz + 0.5 * (d[2] * qw + d[0] * qy - d[1] * qx),
            qw - 0.5 * (d[0] * qx + d[1] * qy + d[2] * qz),
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] + n[3] * n[3]).sqrt();
        n.iter_mut().for_each(|v| *v /= l);
        self.q = n;
        self.r = quat_mat(n);
    }

    /// For a push at arm `a` along `n`: the angular response I⁻¹(a × n) and the generalized inverse mass.
    pub fn response(&self, a: V3, n: V3) -> (V3, f32) {
        let k = [a[1] * n[2] - a[2] * n[1], a[2] * n[0] - a[0] * n[2], a[0] * n[1] - a[1] * n[0]];
        let l = mul_t(&self.r, k);
        let (hx2, hy2, hz2) = (self.hx * self.hx, self.hy * self.hy, self.hz * self.hz);
        let j = mul(&self.r, [3.0 * l[0] / (hy2 + hz2), 3.0 * l[1] / (hx2 + hz2), 3.0 * l[2] / (hx2 + hy2)]);
        (j, 1.0 + k[0] * j[0] + k[1] * j[1] + k[2] * j[2])
    }

    /// Moves the parcel so that the point at arm `a` (world, from the center) goes by `c` along `n`.
    pub fn push(&mut self, a: V3, n: V3, c: f32) -> f32 {
        let (j, wgen) = self.response(a, n);
        let mut lam = c / wgen;
        let turn = len3(j) * lam.abs();
        if turn > MAX_TURN {
            lam *= MAX_TURN / turn;
        }
        self.x += n[0] * lam;
        self.y += n[1] * lam;
        self.z += n[2] * lam;
        self.rotate_by([j[0] * lam, j[1] * lam, j[2] * lam]);
        lam
    }

    /// The hand link: the anchor stays within `len` of the hand point, pulled at most at hand speed.
    /// Returns the link direction (anchor to hand) when it is taut.
    fn hold_pass(&mut self, h: f32) -> Option<V3> {
        let a = mul(&self.r, self.anchor);
        let c = self.center();
        let d = [self.s[0] - (c[0] + a[0]), self.s[1] - (c[1] + a[1]), self.s[2] - (c[2] + a[2])];
        let dist = len3(d);
        let over = dist - self.len;
        if over <= 1e-6 {
            return None;
        }
        let n = [d[0] / dist, d[1] / dist, d[2] / dist];
        self.push(a, n, over.min(HAND_SPEED * h));
        Some(n)
    }

    /// Floor under the 8 corners, with friction. Returns how many corners touch.
    fn floor_pass(&mut self) -> u32 {
        let mut touching = 0;
        for c in 0..8 {
            let l = [
                if c & 1 != 0 { self.hx } else { -self.hx },
                if c & 2 != 0 { self.hy } else { -self.hy },
                if c & 4 != 0 { self.hz } else { -self.hz },
            ];
            let a = mul(&self.r, l);
            let pen = BOX_FLOOR - (self.y + self.hy + a[1]);
            if pen < -0.02 {
                continue;
            }
            touching += 1;
            if pen <= 0.0 {
                continue;
            }
            let lam = self.push(a, [0.0, 1.0, 0.0], pen);
            // friction: undo the corner's sliding since the start of the substep, up to mu × the push
            let a = mul(&self.r, l);
            let ap = mul(&self.rp, l);
            let sx = self.x + a[0] - (self.px + ap[0]);
            let sz = self.z + a[2] - (self.pz + ap[2]);
            let slide = (sx * sx + sz * sz).sqrt();
            if slide > 1e-7 {
                self.push(a, [-sx / slide, 0.0, -sz / slide], slide.min(FRICTION * lam));
            }
        }
        touching
    }

    /// Start of a substep: hand point, gravity, damping, free motion.
    pub fn predict(&mut self, h: f32) {
        self.hand_v = [0.0; 3];
        if self.held {
            // the hand point follows the pointer at a capped speed
            let k = (18.0 * h).min(1.0);
            let mut m = [(self.t[0] - self.s[0]) * k, (self.t[1] - self.s[1]) * k, (self.t[2] - self.s[2]) * k];
            let ml = len3(m);
            let cap = HAND_SPEED * h;
            if ml > cap {
                m.iter_mut().for_each(|v| *v *= cap / ml);
            }
            for i in 0..3 {
                self.s[i] += m[i];
                self.hand_v[i] = m[i] / h;
            }
        }
        self.v[1] -= GRAVITY * h;
        // held by a hand or hanging in the film: it swings, damped by the hand and the film
        let hung = self.held || self.carried;
        self.carried = false;
        let dl = if hung { (-3.0 * h).exp() } else { 1.0 };
        let da = (-(if hung { 4.0 } else { 1.5 }) * h).exp();
        self.v.iter_mut().for_each(|v| *v *= dl);
        self.w.iter_mut().for_each(|v| *v *= da);
        self.x += self.v[0] * h;
        self.y += self.v[1] * h;
        self.z += self.v[2] * h;
        self.rotate_by([self.w[0] * h, self.w[1] * h, self.w[2] * h]);
        self.fall = self.v[1];
    }

    /// Moves and turns the parcel by the film's averaged push (the turn capped at MAX_TURN).
    pub fn apply_correction(&mut self, dx: V3, dth: V3) {
        let t = len3(dth);
        let k = if t > MAX_TURN { MAX_TURN / t } else { 1.0 };
        self.x += dx[0] * k;
        self.y += dx[1] * k;
        self.z += dx[2] * k;
        self.rotate_by([dth[0] * k, dth[1] * k, dth[2] * k]);
    }

    /// Floor only: after the film has pushed the parcel.
    pub fn floor(&mut self) {
        self.touching = self.floor_pass();
    }

    /// Hand link and floor.
    pub fn constrain(&mut self, h: f32) {
        self.taut = None;
        for _ in 0..2 {
            if self.held {
                self.taut = self.hold_pass(h).or(self.taut);
            }
            self.touching = self.floor_pass();
        }
    }

    /// End of a substep: velocities from the corrected pose.
    pub fn finish(&mut self, h: f32) {
        self.v = [(self.x - self.px) / h, (self.y - self.py) / h, (self.z - self.pz) / h];
        let ([qx, qy, qz, qw], [px, py, pz, pw]) = (self.q, self.pq);
        let mut d = [
            qx * pw - qw * px - qy * pz + qz * py,
            qy * pw - qw * py - qz * px + qx * pz,
            qz * pw - qw * pz - qx * py + qy * px,
        ];
        if qw * pw + qx * px + qy * py + qz * pz < 0.0 {
            d.iter_mut().for_each(|v| *v = -*v);
        }
        self.w = [2.0 * d[0] / h, 2.0 * d[1] / h, 2.0 * d[2] / h];
        if let Some(n) = self.taut {
            // the link is inelastic: the anchor does not move toward the hand faster than the hand
            let a = mul(&self.r, self.anchor);
            let w = self.w;
            let va = [self.v[0] + w[1] * a[2] - w[2] * a[1], self.v[1] + w[2] * a[0] - w[0] * a[2], self.v[2] + w[0] * a[1] - w[1] * a[0]];
            let hv = self.hand_v;
            let closing = (va[0] - hv[0]) * n[0] + (va[1] - hv[1]) * n[1] + (va[2] - hv[2]) * n[2];
            if closing > 0.0 {
                let (j, wgen) = self.response(a, n);
                let lam = closing / wgen;
                for i in 0..3 {
                    self.v[i] -= n[i] * lam;
                    self.w[i] -= j[i] * lam;
                }
            }
        }
        if self.touching > 0 && !self.held {
            if self.fall < -45.0 && self.v[1] > -1.0 {
                self.v[1] = -self.fall * 0.28; // bounce
            }
            let f = (-7.0 * h).exp();
            self.v[0] *= f;
            self.v[2] *= f;
            // at rest on a face: stop
            if self.touching >= 4 && len3(self.v) < 2.0 && len3(self.w) < 0.2 {
                self.v = [0.0; 3];
                self.w = [0.0; 3];
            }
        }
        self.x = self.x.clamp(-140.0, 140.0);
        self.z = self.z.clamp(-140.0, 140.0);
    }

    /// A whole substep for the parcel alone.
    pub fn step(&mut self, h: f32) {
        self.predict(h);
        self.constrain(h);
        self.finish(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(p: &mut Parcel, seconds: f32) {
        let h = 1.0 / 720.0;
        for _ in 0..(seconds / h) as usize {
            p.begin_substep();
            p.step(h);
        }
    }
    fn up(p: &Parcel) -> f32 {
        p.r[4]
    }

    #[test]
    fn rests_flat_without_creeping() {
        let mut p = Parcel::new(15.15, 3.9, 15.15, 15.0, BOX_FLOOR);
        run(&mut p, 2.0);
        assert!((p.y - BOX_FLOOR).abs() < 1e-4 && up(&p) > 0.9999 && p.speed() < 1e-3);
    }

    #[test]
    fn lifted_by_one_edge_it_tips_then_hangs_below_the_hand() {
        let mut p = Parcel::new(15.15, 3.9, 15.15, 15.0, BOX_FLOOR);
        // the middle of the left face, held 1 cm out, hand raised to 60 cm
        p.set_hold(true, [-15.15, 0.0, 0.0], [-16.0, 4.2, 0.0], 1.0);
        for k in 0..240 {
            let y = 4.2 + 56.0 * (k as f32 / 240.0);
            p.set_hold(true, [-15.15, 0.0, 0.0], [-16.0, y, 0.0], 1.0);
            run(&mut p, 1.0 / 60.0);
        }
        run(&mut p, 3.0);
        // the held face is now on top, the center hangs under the hand
        assert!(up(&p).abs() < 0.2, "up {}", up(&p));
        let c = p.center();
        assert!((c[0] + 16.0).abs() < 2.0 && c[1] > 30.0, "center {c:?}");
        assert!(p.speed() < 20.0);
    }

    #[test]
    fn released_tilted_it_lands_and_settles_on_a_face() {
        let mut p = Parcel::new(15.15, 3.9, 15.15, 15.0, 30.0);
        p.w = [2.0, 0.0, 1.0];
        run(&mut p, 4.0);
        assert!(p.speed() < 1e-3);
        assert!(up(&p).abs() > 0.999 || p.r[1].abs() > 0.999 || p.r[7].abs() > 0.999);
        assert!(p.y > 0.0);
    }

    #[test]
    fn a_quick_hand_cannot_yank_it() {
        let mut p = Parcel::new(15.15, 3.9, 15.15, 15.0, BOX_FLOOR);
        p.set_hold(true, [0.0, 3.9, 0.0], [0.0, 8.2, 0.0], 0.0);
        p.set_hold(true, [0.0, 3.9, 0.0], [0.0, 100.0, 0.0], 0.0);
        let mut fastest = 0.0f32;
        for _ in 0..120 {
            run(&mut p, 1.0 / 60.0);
            fastest = fastest.max(len3(p.v));
        }
        assert!(fastest < HAND_SPEED * 1.2, "fastest {fastest}");
    }
}
