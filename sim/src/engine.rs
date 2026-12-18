//! Poly mailer simulation engine.
//!
//! Two sheets of particles (top, bottom) welded around their edge + a flap.
//! Small-step XPBD solver: one constraint pass per substep, Verlet integration.
//! - film: elastic up to the stretch limit, then a hard stop; wrinkles rather than compresses
//! - bubble wrap: soft layer (compliance) then a hard stop
//! - continuous collisions: the particle exits through the face it came from at the previous substep
//! - air drag along the normal, internal pressure, wind
//!
//! The parcel is a rigid body (`parcel.rs`); the hand that pulls the bag is in `hand.rs`.

use std::collections::HashSet;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::hand::{capacity_newtons, Hand, HAND_RADIUS};
pub use crate::parcel::BOX_FLOOR;
use crate::parcel::{mul, mul_t, Parcel, V3};

pub const DROP_HEIGHT: f32 = 18.0;
/// Fixed physics step at the reference mesh (REF_SPACING), in simulated seconds. Frames run as many
/// steps as their duration needs: a step that changed length would rescale every velocity (they
/// are implied by the last two positions) and make the film jump. A finer mesh needs shorter steps
/// (a constraint pass carries a correction about one cell per step), so the engine's step scales
/// with its spacing (`Engine::step`).
pub const STEP: f32 = 1.0 / 960.0;
/// Density of LDPE film, g/cm³.
const FILM_DENSITY: f32 = 0.92;
/// Friction of film pressed on the parcel by the load, applied to taut contacts only (on loose film
/// at rest it made stick-slip). Above about 0.2 the stuck film ends up inside the swinging parcel.
const FILM_FRICTION: f32 = 0.15;
/// No friction within this distance (along the film) of the held patch, cm: film stuck next to the
/// fingers overstretched, then snapped over the edge.
const FRICTION_FROM: f32 = 5.0;
/// Film within this distance (along the film) of the held patch does not touch the parcel, cm.
pub const GRIP_COLLAR: f32 = 1.5;
/// Mesh spacing the film's compliances were tuned at, cm.
const REF_SPACING: f32 = 0.95;

/// Fixed-point scale for the film's pull on the hand (1e-5 cm). The GPU sums it with integer
/// atomics; the CPU adds the same integers, so both engines sum exactly the same, in any order.
pub const FIX_PULL: f32 = 1.0e5;
#[inline]
pub fn fixed(v: f32, scale: f32) -> i32 {
    (v * scale).clamp(-2.0e9, 2.0e9).round_ties_even() as i32
}

/// A taut contact: film pulled toward the hand pressing on the parcel. The contact pass (in
/// parallel) lists them; `box_post` (one thread) pushes the parcel by each in turn, against its
/// updated pose, so pushes along the same direction do not add up.
#[derive(Clone, Copy, Debug, Default)]
pub struct TautContact {
    /// Film particle position, face of the parcel (0..6: -x, +x, -y, +y, -z, +z), contact margin,
    /// and the parcel's share of the push.
    pub pos: V3,
    pub face: u32,
    pub margin: f32,
    pub share: f32,
}

/// Everything a frame's steps need, computed once per frame and shared by the CPU and GPU engines.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameParams {
    pub n: u32,
    pub h: f32,
    pub holding: bool,
    pub grab: u32,
    /// Grip position at the start of the frame and its target at the end: the grip moves evenly
    /// over the steps.
    pub from: V3,
    pub to: V3,
    pub slack: f32,
    pub t: f32,
    pub wind: bool,
    pub wdx: f32,
    pub wdz: f32,
    /// Air pressure push per step, velocity kept per step, drag along the normal, gravity per step.
    pub air: f32,
    pub keep: f32,
    pub drag_n: f32,
    pub g: f32,
    /// Compliances divided by h², and the film's hard stop (1 + stretch).
    pub a_el: f32,
    pub a_cmp: f32,
    pub a_sh: f32,
    pub a_be: f32,
    pub emax: f32,
    /// Film mass per particle over h² (positions to force), parcel mass, mass ratio, and how far the
    /// taut film can move the parcel per step.
    pub fk: f32,
    pub mass: f32,
    pub ratio: f32,
    pub budget: f32,
    /// Bubble wrap: soft depth and its compliance factor; floor and parcel friction factors.
    pub soft: f32,
    pub bub_k: f32,
    pub gf: f32,
    pub cf: f32,
}
const TL_AIR0: f32 = 0.8;
const TL_AIR1: f32 = 1.9;
const TL_FOLD0: f32 = 2.1;
const TL_FOLD1: f32 = 2.9;
pub const TL_END: f32 = 3.6;

const KIND_TOP: u8 = 0;
const KIND_BOTTOM: u8 = 1;
const KIND_SEAM: u8 = 2;
const C_STRUCT: u8 = 0;
const C_SHEAR: u8 = 1;
const C_BEND: u8 = 2;

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}
#[inline]
fn clampf(v: f32, a: f32, b: f32) -> f32 {
    v.max(a).min(b)
}
#[inline]
fn len3(x: f32, y: f32, z: f32) -> f32 {
    (x * x + y * y + z * z).sqrt()
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub wb: f32,
    pub lb: f32,
    pub flap: f32,
    pub hx: f32,
    pub hy: f32,
    pub hz: f32,
    pub ix: f32,
    pub iy: f32,
    pub iz: f32,
    pub stretch: f32,
    pub drop: bool,
    /// Mesh: target spacing in cm, and the most points per face (the spacing grows past that).
    pub spacing: f32,
    pub max_points: f32,
}

impl Config {
    /// The CPU engine's resolution: ~1 cm.
    pub const CPU_SPACING: f32 = 0.95;
    pub const CPU_MAX_POINTS: f32 = 2500.0;
    /// The GPU engine's: 0.5 cm, about four times as many points (and steps half as long).
    pub const GPU_SPACING: f32 = 0.5;
    pub const GPU_MAX_POINTS: f32 = 12000.0;
}

struct Fold {
    start: Vec<[f32; 3]>,
    end: Vec<[f32; 3]>,
    anchor: Vec<usize>,
}

pub struct Engine {
    n_cols: usize,
    m_rows: usize,
    f_rows: usize,
    wb: f32,
    lb: f32,
    flap_len: f32,
    pub(crate) n: usize,
    top_i: Vec<i32>,
    bot_i: Vec<i32>,
    pub(crate) pos: Vec<f32>,
    pub(crate) prev: Vec<f32>,
    last: Vec<f32>,
    pub(crate) inv: Vec<f32>,
    pub(crate) kind: Vec<u8>,
    pub(crate) is_flap: Vec<u8>,
    pub(crate) ca: Vec<u32>,
    pub(crate) cb: Vec<u32>,
    pub(crate) cr: Vec<f32>,
    pub(crate) ct: Vec<u8>,
    pub(crate) pn: Vec<f32>,
    strain_a: Vec<f32>,
    flap_tip: Vec<usize>,
    pub(crate) glue: Vec<(usize, usize)>,
    fold: Option<Fold>,
    glued: bool,
    stretch: f32,
    pub(crate) t: f32,
    anim_air: f32,
    last_h: f32,
    wind: bool,
    air: f32,
    girth: f32,
    peak: f32,
    frame_rms: f32,
    pub(crate) grab_id: i64,
    grab_target: [f32; 3],
    grip: f32,
    /// Particles held by the hand (a patch around the grabbed one): id, saved inverse mass, offset.
    pub(crate) held: Vec<(usize, f32, [f32; 3])>,
    pub(crate) is_held: Vec<bool>,
    hand: Option<Hand>,
    /// Parcel held directly by the hand (anchor, hand point, link length).
    box_hold: Option<(V3, V3, f32)>,
    /// Parcel weight in g and film thickness in µm: whether the hand can lift it by the film.
    load_g: f32,
    film_um: f32,
    /// Film area per particle, cm².
    cell_area: f32,
    /// Simulated time not stepped yet, and the fixed step for this mesh.
    acc: f64,
    pub(crate) step: f32,
    /// Long-range limits while the hand holds the film: for each particle, its distance along the
    /// film to the hand at rest, and the held particle it is measured from (infinite: unreachable).
    pub(crate) tether: Vec<(f32, u32)>,
    /// Force the film pulls the hand with: summed over the frame's substeps (dyn), then the frame's
    /// mean in newtons; and whether the film gave way (the parcel too heavy for it) this frame.
    pub(crate) hand_acc: V3,
    hand_n: f32,
    gave_way: bool,
    pub(crate) overloaded_steps: u32,
    /// Constraints are stored by color: no two in a color share a particle, so a color can be
    /// solved in parallel. Ranges into ca/cb/cr/ct.
    pub(crate) color_ranges: Vec<(u32, u32)>,
    /// Compliance scale for the mesh spacing (film mass per particle grows with the cell area).
    alpha_scale: f32,
    /// Grip position this step, and the per-step sums.
    pub(crate) grip_pos: V3,
    /// Per step: the film's pull on the hand (fixed point) and the taut contacts.
    pub(crate) pull: [i32; 3],
    pub(crate) taut: Vec<TautContact>,
    pub(crate) bx: Parcel,
}

impl Engine {
    pub fn new(cfg: Config) -> Engine {
        let bx = Parcel::new(cfg.hx, cfg.hy, cfg.hz, cfg.ix, BOX_FLOOR + if cfg.drop { DROP_HEIGHT } else { 0.0 });
        let (wb, lb) = (cfg.wb, cfg.lb);

        // Resolution: the configured spacing, capped at max_points per face
        let sp = (wb * lb / cfg.max_points).sqrt().max(cfg.spacing);
        let n_cols = ((wb / sp).round() as i64 + 1).clamp(16, 400) as usize;
        let m_rows = ((lb / sp).round() as i64 + 1).clamp(16, 400) as usize;
        let sx = wb / (n_cols as f32 - 1.0);
        let sz = lb / (m_rows as f32 - 1.0);
        let f_rows = if cfg.flap > 0.0 {
            ((cfg.flap / sz).round() as usize).max(2)
        } else {
            0
        };
        let fstep = if f_rows > 0 {
            cfg.flap / f_rows as f32
        } else {
            0.0
        };
        let (nn, mm, ff) = (n_cols, m_rows, f_rows);

        let mut pos: Vec<f32> = Vec::new();
        let mut fx: Vec<f32> = Vec::new();
        let mut fz: Vec<f32> = Vec::new();
        let mut kind: Vec<u8> = Vec::new();
        let mut is_flap: Vec<u8> = Vec::new();
        let mut top_i = vec![0i32; nn * (mm + ff)];
        let mut bot_i = vec![0i32; nn * mm];

        // Starting shape: the film draped around the parcel, almost unstretched
        let mg = 0.34f32;
        let (a, b, c) = (bx.hx + mg, bx.hy + mg, bx.hz + mg);
        let cy = bx.y + bx.hy;
        let prof = |s: f32, half: f32, ac: f32| -> (f32, f32) {
            let sg = if s < 0.0 { -1.0 } else { 1.0 };
            let u = s.abs();
            let e = half - ac;
            if u <= ac || e <= 0.0 {
                return (s, 1.0);
            }
            let t = (u - ac) / e;
            if e >= b {
                (sg * (ac + t * (e * e - b * b).sqrt()), 1.0 - t)
            } else {
                (sg * ac, 1.0 - t * e / b)
            }
        };
        let end_z = prof(lb / 2.0, lb / 2.0, c);
        let is_seam =
            |i: usize, j: usize| j < mm && (i == 0 || i == nn - 1 || j == 0 || j == mm - 1);

        let add = |x: f32,
                   z: f32,
                   k: u8,
                   xx: f32,
                   yy: f32,
                   zz: f32,
                   fl: bool,
                   pos: &mut Vec<f32>,
                   fx: &mut Vec<f32>,
                   fz: &mut Vec<f32>,
                   kind: &mut Vec<u8>,
                   is_flap: &mut Vec<u8>|
         -> i32 {
            pos.extend_from_slice(&[xx, yy, zz]);
            fx.push(x);
            fz.push(z);
            kind.push(k);
            is_flap.push(fl as u8);
            (kind.len() - 1) as i32
        };

        for j in 0..mm + ff {
            for i in 0..nn {
                let x = -wb / 2.0 + i as f32 * sx;
                let z = if j < mm {
                    -lb / 2.0 + j as f32 * sz
                } else {
                    lb / 2.0 + (j - mm + 1) as f32 * fstep
                };
                let px = prof(x, wb / 2.0, a);
                let (zz, f) = if j < mm {
                    let pz = prof(z, lb / 2.0, c);
                    (pz.0, px.1.min(pz.1))
                } else {
                    (end_z.0 + (z - lb / 2.0), px.1.min(end_z.1))
                };
                let k = if is_seam(i, j) { KIND_SEAM } else { KIND_TOP };
                top_i[j * nn + i] = add(
                    x,
                    z,
                    k,
                    px.0 + bx.x,
                    cy + b * f + 0.02,
                    zz + bx.z,
                    j >= mm,
                    &mut pos,
                    &mut fx,
                    &mut fz,
                    &mut kind,
                    &mut is_flap,
                );
            }
        }
        for j in 0..mm {
            for i in 0..nn {
                if is_seam(i, j) {
                    bot_i[j * nn + i] = top_i[j * nn + i];
                    continue;
                }
                let x = -wb / 2.0 + i as f32 * sx;
                let z = -lb / 2.0 + j as f32 * sz;
                let px = prof(x, wb / 2.0, a);
                let pz = prof(z, lb / 2.0, c);
                let y = (cy - b * px.1.min(pz.1) - 0.02).max(0.02);
                bot_i[j * nn + i] = add(
                    x,
                    z,
                    KIND_BOTTOM,
                    px.0 + bx.x,
                    y,
                    pz.0 + bx.z,
                    false,
                    &mut pos,
                    &mut fx,
                    &mut fz,
                    &mut kind,
                    &mut is_flap,
                );
            }
        }
        let n = kind.len();

        let mut ca = Vec::new();
        let mut cb = Vec::new();
        let mut cr = Vec::new();
        let mut ct = Vec::new();
        let mut seen: HashSet<u64> = HashSet::new();
        let mut con = |p: i32, q: i32, ty: u8| {
            if p == q {
                return;
            }
            let (lo, hi) = if p < q {
                (p as u64, q as u64)
            } else {
                (q as u64, p as u64)
            };
            if !seen.insert(lo * 100_000 + hi) {
                return;
            }
            let (pu, qu) = (p as usize, q as usize);
            ca.push(p as u32);
            cb.push(q as u32);
            cr.push(((fx[pu] - fx[qu]).powi(2) + (fz[pu] - fz[qu]).powi(2)).sqrt());
            ct.push(ty);
        };
        let grid_cons = |idx: &Vec<i32>, rows: usize, con: &mut dyn FnMut(i32, i32, u8)| {
            // the flap folds 180° over the weld: no bending stiffness across this fold
            let crease = |j: usize| rows > mm && (j + 2 == mm || j + 1 == mm);
            for j in 0..rows {
                for i in 0..nn {
                    let id = idx[j * nn + i];
                    if i + 1 < nn {
                        con(id, idx[j * nn + i + 1], C_STRUCT);
                    }
                    if j + 1 < rows {
                        con(id, idx[(j + 1) * nn + i], C_STRUCT);
                    }
                    if i + 1 < nn && j + 1 < rows {
                        con(id, idx[(j + 1) * nn + i + 1], C_SHEAR);
                        con(idx[j * nn + i + 1], idx[(j + 1) * nn + i], C_SHEAR);
                    }
                    if i + 2 < nn {
                        con(id, idx[j * nn + i + 2], C_BEND);
                    }
                    if j + 2 < rows && !crease(j) {
                        con(id, idx[(j + 2) * nn + i], C_BEND);
                    }
                }
            }
        };
        grid_cons(&top_i, mm + ff, &mut con);
        grid_cons(&bot_i, mm, &mut con);

        // color the constraints (greedy): no two in a color share a particle
        let nc = ca.len();
        let mut used = vec![0u64; n];
        let mut color = vec![0u32; nc];
        for c in 0..nc {
            let (a, b) = (ca[c] as usize, cb[c] as usize);
            let k = (!(used[a] | used[b])).trailing_zeros();
            assert!(k < 64, "too many constraint colors");
            color[c] = k;
            used[a] |= 1 << k;
            used[b] |= 1 << k;
        }
        let mut order: Vec<usize> = (0..nc).collect();
        order.sort_by_key(|&c| color[c]);
        let ca: Vec<u32> = order.iter().map(|&c| ca[c]).collect();
        let cb: Vec<u32> = order.iter().map(|&c| cb[c]).collect();
        let cr: Vec<f32> = order.iter().map(|&c| cr[c]).collect();
        let ct: Vec<u8> = order.iter().map(|&c| ct[c]).collect();
        let mut color_ranges: Vec<(u32, u32)> = Vec::new();
        for (i, &c) in order.iter().enumerate() {
            let k = color[c] as usize;
            if color_ranges.len() <= k {
                color_ranges.push((i as u32, i as u32));
            }
            color_ranges[k].1 = i as u32 + 1;
        }
        let cell = (wb / (nn - 1) as f32) * (lb / (mm - 1) as f32);

        let flap_tip: Vec<usize> = if ff > 0 {
            (0..nn)
                .map(|i| top_i[(mm + ff - 1) * nn + i] as usize)
                .collect()
        } else {
            Vec::new()
        };

        let mut e = Engine {
            n_cols: nn,
            m_rows: mm,
            f_rows: ff,
            wb,
            lb,
            flap_len: cfg.flap,
            n,
            top_i,
            bot_i,
            prev: pos.clone(),
            last: pos.clone(),
            pos,
            inv: vec![1.0; n],
            kind,
            is_flap,
            ca,
            cb,
            cr,
            ct,
            pn: vec![0.0; n * 3],
            strain_a: vec![0.0; n],
            flap_tip,
            glue: Vec::new(),
            fold: None,
            glued: false,
            stretch: cfg.stretch,
            t: if cfg.drop { 0.0 } else { TL_FOLD0 - 0.45 },
            anim_air: if cfg.drop { 1.0 } else { 0.0 },
            last_h: 1.0 / 960.0,
            wind: false,
            air: 0.0,
            girth: 0.0,
            peak: 0.0,
            frame_rms: 0.0,
            grab_id: -1,
            grab_target: [0.0; 3],
            grip: 0.0,
            held: Vec::new(),
            is_held: vec![false; n],
            hand: None,
            box_hold: None,
            load_g: 1000.0,
            film_um: 60.0,
            cell_area: cell,
            acc: 0.0,
            step: STEP * (sp / REF_SPACING).clamp(0.25, 1.0),
            tether: Vec::new(),
            hand_acc: [0.0; 3],
            hand_n: 0.0,
            gave_way: false,
            overloaded_steps: 0,
            color_ranges,
            alpha_scale: cell / (REF_SPACING * REF_SPACING),
            grip_pos: [0.0; 3],
            pull: [0; 3],
            taut: Vec::new(),
            bx,
        };
        e.compute_normals();
        e.compute_metrics();
        e
    }

    pub fn particle_count(&self) -> usize {
        self.n
    }
    pub fn cols(&self) -> usize {
        self.n_cols
    }
    pub fn rows(&self) -> usize {
        self.m_rows
    }
    pub fn flap_rows(&self) -> usize {
        self.f_rows
    }
    pub fn top_indices(&self) -> &[i32] {
        &self.top_i
    }
    pub fn bottom_indices(&self) -> &[i32] {
        &self.bot_i
    }
    pub fn positions(&self) -> &[f32] {
        &self.pos
    }
    pub fn strain(&self) -> &[f32] {
        &self.strain_a
    }
    pub fn time(&self) -> f32 {
        self.t
    }
    pub fn girth(&self) -> f32 {
        self.girth
    }
    pub fn peak(&self) -> f32 {
        self.peak
    }
    pub fn frame_rms(&self) -> f32 {
        self.frame_rms
    }
    /// [x, y, z, vx, vy, vz, qx, qy, qz, qw]: bottom center when flat (the center is y + hy), velocity, rotation.
    pub fn box_state(&self) -> [f32; 10] {
        self.bx.state()
    }
    pub fn metrics(&self) -> [f32; 10] {
        let hand = self.hand.as_ref();
        [
            self.t,
            self.girth,
            self.peak,
            if self.t > TL_END { 1.0 } else { 0.0 },
            self.frame_rms,
            self.bx.speed(),
            self.grip,
            if hand.is_some_and(|h| h.torn) { 1.0 } else { 0.0 },
            self.hand_n,
            capacity_newtons(self.film_um),
        ]
    }
    pub fn set_stretch(&mut self, f: f32) {
        self.stretch = f;
    }

    pub(crate) fn flap_tip_count(&self) -> usize {
        self.flap_tip.len()
    }

    /// Parcel weight in g and film thickness in µm: the parcel's mass, the film's and its strength.
    pub fn set_load(&mut self, weight_g: f32, film_um: f32) {
        self.load_g = weight_g.max(1.0);
        self.film_um = film_um.max(1.0);
    }
    /// Film mass per particle, in g.
    fn particle_mass(&self) -> f32 {
        FILM_DENSITY * self.film_um * 1e-4 * self.cell_area
    }
    /// How much longer than at rest the film between the hand and any particle may get. Constant on
    /// purpose: tying it to the measured load made a feedback loop (more load, more slack, less load,
    /// less slack...) that shook the film every other frame.
    fn tether_slack(&self) -> f32 {
        self.stretch.min(0.015)
    }

    /// Distances along the film from the held patch to every particle (Dijkstra over the structural
    /// and shear links at rest, and the glued flap).
    fn compute_tethers(&mut self) {
        let sources: Vec<usize> = self.held.iter().map(|&(j, _, _)| j).collect();
        let (dist, src) = self.geodesic(&sources, f32::INFINITY);
        self.tether = dist.into_iter().zip(src).collect();
    }

    /// Distances along the film at rest from the `sources` (and which source is nearest), up to
    /// `cutoff`: Dijkstra over the structural and shear links and the glued flap.
    fn geodesic(&self, sources: &[usize], cutoff: f32) -> (Vec<f32>, Vec<u32>) {
        let n = self.n;
        let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
        for c in 0..self.ca.len() {
            if self.ct[c] == C_BEND {
                continue;
            }
            let (a, b) = (self.ca[c] as usize, self.cb[c] as usize);
            adj[a].push((b as u32, self.cr[c]));
            adj[b].push((a as u32, self.cr[c]));
        }
        for &(a, b) in &self.glue {
            adj[a].push((b as u32, 0.0));
            adj[b].push((a as u32, 0.0));
        }
        let mut dist = vec![f32::INFINITY; n];
        let mut src = vec![0u32; n];
        let mut heap = BinaryHeap::new();
        for &j in sources {
            dist[j] = 0.0;
            src[j] = j as u32;
            heap.push(Reverse((0u32, j as u32)));
        }
        // keys in 1/10000 cm: integers order exactly
        while let Some(Reverse((key, i))) = heap.pop() {
            let i = i as usize;
            if key as f32 * 1e-4 > dist[i] + 1e-3 {
                continue;
            }
            for &(j, w) in &adj[i] {
                let j = j as usize;
                let nd = dist[i] + w;
                if nd < dist[j] && nd <= cutoff {
                    dist[j] = nd;
                    src[j] = src[i];
                    heap.push(Reverse(((nd * 1e4) as u32, j as u32)));
                }
            }
        }
        (dist, src)
    }

    /// Grabs the bag at particle `id` and pulls toward the pointer at (x, y, z). The hand holds every
    /// free particle within HAND_RADIUS of the grabbed one along the film (fingers pinch the film
    /// locally: a straight-line radius took film from the other sheet and tore it) as a rigid patch;
    /// it follows the pointer up to the rupture point, and the film lifts the parcel when it can.
    pub fn set_grab(&mut self, id: usize, x: f32, y: f32, z: f32) {
        if id >= self.n {
            return;
        }
        if self.grab_id != id as i64 {
            self.clear_grab();
            let o = id * 3;
            let (along, _) = self.geodesic(&[id], HAND_RADIUS);
            for j in 0..self.n {
                if j != id && (self.inv[j] == 0.0 || along[j] > HAND_RADIUS) {
                    continue;
                }
                let jo = j * 3;
                let d = [
                    self.pos[jo] - self.pos[o],
                    self.pos[jo + 1] - self.pos[o + 1],
                    self.pos[jo + 2] - self.pos[o + 2],
                ];
                self.held.push((j, self.inv[j], d));
                self.is_held[j] = true;
                self.inv[j] = 0.0;
            }
            self.grab_id = id as i64;
            self.grab_target = [self.pos[o], self.pos[o + 1], self.pos[o + 2]];
            self.hand = Some(Hand::new(self.grab_target));
            self.compute_tethers();
        }
        if let Some(h) = self.hand.as_mut() {
            h.want = [x, y.max(0.05), z];
        }
    }
    pub fn clear_grab(&mut self) {
        for &(j, w, _) in &self.held {
            self.inv[j] = w;
            self.is_held[j] = false;
        }
        self.held.clear();
        self.grab_id = -1;
        self.grip = 0.0;
        self.hand = None;
        self.tether.clear();
        self.hand_n = 0.0;
        self.gave_way = false;
    }
    /// Holds the parcel at `anchor` (parcel frame, from its center) from the hand at `target`, by a link of length `len`.
    pub fn set_box_held(&mut self, held: bool, anchor: V3, target: V3, len: f32) {
        self.box_hold = if held && self.t > TL_END { Some((anchor, target, len)) } else { None };
    }
    pub fn shake(&mut self, seed: u32) {
        let mut s: u64 = (seed as u64 % 2_147_483_646) + 1;
        let mut r = move || {
            s = (s * 16807) % 2_147_483_647;
            s as f32 / 2_147_483_647.0
        };
        let h = self.last_h;
        for i in 0..self.n {
            if self.inv[i] == 0.0 {
                continue;
            }
            let o = i * 3;
            self.prev[o] -= (r() - 0.5) * 50.0 * h;
            self.prev[o + 1] -= (40.0 + r() * 70.0) * h;
            self.prev[o + 2] -= (r() - 0.5) * 50.0 * h;
        }
        let b = &mut self.bx;
        if self.t > TL_END && b.grounded() {
            b.v = [(r() - 0.5) * 30.0, 110.0, (r() - 0.5) * 30.0];
            b.w = [(r() - 0.5) * 3.0, 0.0, (r() - 0.5) * 3.0];
        }
    }
    pub fn drop_from(&mut self, lift: f32) -> bool {
        if self.t <= TL_END || self.bx.held {
            return false;
        }
        let b = &mut self.bx;
        b.y += lift;
        b.py = b.y;
        b.v = [0.0; 3];
        b.w = [0.0; 3];
        for i in 0..self.n {
            self.pos[i * 3 + 1] += lift;
            self.prev[i * 3 + 1] += lift;
            self.last[i * 3 + 1] += lift;
        }
        true
    }

    /// Advances by `real_dt` seconds of real time at `speed`, in fixed steps of STEP, at most
    /// `max_substeps` of them: when the computer is too slow, time slows down instead of the steps
    /// getting longer. Returns the number of steps run.
    pub fn advance(&mut self, real_dt: f32, speed: f32, max_substeps: u32, wind: bool, air: f32) -> u32 {
        let n = self.take_steps(real_dt, speed, max_substeps);
        if n > 0 {
            self.step_n(n, wind, air);
        }
        n
    }

    /// How many fixed steps this frame runs (and keeps the leftover time for the next frame).
    pub(crate) fn take_steps(&mut self, real_dt: f32, speed: f32, max_substeps: u32) -> u32 {
        let max_sub = max_substeps.max(1);
        self.acc += (real_dt.max(0.0) * speed.max(0.0)) as f64;
        let step = self.step as f64;
        let n = ((self.acc / step + 1e-6).floor() as u32).min(max_sub);
        self.acc = (self.acc - n as f64 * step).max(0.0);
        if n == max_sub {
            self.acc = self.acc.min(step);
        }
        n
    }

    /// One frame of `n` fixed steps on the CPU.
    fn step_n(&mut self, n: u32, wind: bool, air: f32) {
        let p = self.frame_begin(n, wind, air);
        for k in 0..n {
            self.substep(k, &p);
        }
        self.frame_end(n);
    }

    /// Start of a frame: the hand, the packing timeline, normals, and the steps' parameters.
    pub(crate) fn frame_begin(&mut self, n: u32, wind: bool, air: f32) -> FrameParams {
        self.wind = wind;
        self.air = air;
        let dt = n as f32 * self.step;
        self.t += dt;
        let t = self.t;
        // the hand follows the pointer up to what the film bears; the parcel is held only when the
        // hand holds it directly (the bag carries it through the film)
        let capacity = capacity_newtons(self.film_um);
        // the hand moves evenly over the frame's steps, from where the grip is now
        let grab_from = if self.grab_id >= 0 {
            let o = self.grab_id as usize * 3;
            [self.pos[o], self.pos[o + 1], self.pos[o + 2]]
        } else {
            [0.0; 3]
        };
        if let Some(h) = self.hand.as_mut() {
            h.update(self.hand_n, capacity, self.gave_way, dt);
            self.grab_target = h.target;
        }
        match self.box_hold {
            Some((a, tg, len)) => self.bx.set_hold(true, a, tg, len),
            None => self.bx.set_hold(false, [0.0; 3], [0.0; 3], 0.0),
        }
        self.hand_acc = [0.0; 3];
        self.overloaded_steps = 0;
        if t >= TL_AIR0 {
            self.anim_air = 1.0 - smooth(clampf((t - TL_AIR0) / (TL_AIR1 - TL_AIR0), 0.0, 1.0));
        }
        if self.f_rows > 0 && t >= TL_FOLD0 && !self.glued {
            if self.fold.is_none() {
                self.init_fold();
            }
            let v = smooth(clampf((t - TL_FOLD0) / (TL_FOLD1 - TL_FOLD0), 0.0, 1.0));
            let lift = (std::f32::consts::PI * v).sin() * self.flap_len * 0.9;
            let fold = self.fold.as_ref().unwrap();
            for (k, &id) in self.flap_tip.iter().enumerate() {
                if self.is_held[id] {
                    continue;
                }
                let (s0, s1, o) = (fold.start[k], fold.end[k], id * 3);
                self.inv[id] = 0.0;
                self.prev[o] = self.pos[o];
                self.prev[o + 1] = self.pos[o + 1];
                self.prev[o + 2] = self.pos[o + 2];
                self.pos[o] = s0[0] + (s1[0] - s0[0]) * v;
                self.pos[o + 1] = s0[1] + (s1[1] - s0[1]) * v + lift;
                self.pos[o + 2] = s0[2] + (s1[2] - s0[2]) * v;
            }
            if t >= TL_FOLD1 {
                // the adhesive sticks: the pins become links to the film
                let anchors = fold.anchor.clone();
                for (k, &id) in self.flap_tip.clone().iter().enumerate() {
                    if !self.is_held[id] {
                        self.inv[id] = 1.0;
                        let o = id * 3;
                        self.prev[o] = self.pos[o];
                        self.prev[o + 1] = self.pos[o + 1];
                        self.prev[o + 2] = self.pos[o + 2];
                    }
                    self.glue.push((id, anchors[k]));
                }
                self.glued = true;
            }
        }
        self.compute_normals();
        let h = self.step;
        self.last_h = h;
        let ih2 = 1.0 / (h * h);
        let a = self.alpha_scale * ih2;
        let ang = t * 0.17;
        let mass = self.load_g;
        FrameParams {
            n,
            h,
            holding: self.grab_id >= 0 && !self.tether.is_empty(),
            grab: self.grab_id.max(0) as u32,
            from: grab_from,
            to: self.grab_target,
            slack: self.tether_slack(),
            t,
            wind: self.wind,
            wdx: ang.cos(),
            wdz: ang.sin(),
            air: self.air.max(self.anim_air * 0.7) * 1400.0 * h * h,
            keep: (-1.5 * h).exp(),
            drag_n: 1.0 - (-7.0 * h).exp(),
            g: -981.0 * h * h,
            a_el: 3e-7 * a,
            a_cmp: 3e-6 * a,
            a_sh: 4e-6 * a,
            a_be: 2.5e-5 * a,
            emax: 1.0 + self.stretch,
            fk: self.particle_mass() * ih2,
            mass,
            ratio: self.particle_mass() / mass,
            budget: capacity * 1e5 * h * h / mass,
            soft: (self.bx.hx - self.bx.ix).max(0.0),
            bub_k: 1.0 / (1.0 + 2.5e-6 * ih2),
            gf: (-28.0 * h).exp(),
            cf: (-45.0 * h).exp(),
        }
    }

    /// One fixed step. Each part matches a GPU kernel (`kernels.wgsl`): the parcel and the grip
    /// (one thread), then per particle or per constraint.
    pub(crate) fn substep(&mut self, k: u32, p: &FrameParams) {
        // the parcel moves first (gravity, hand, floor), then the film, which pushes it back
        self.bx.begin_substep();
        self.bx.predict(p.h);
        self.bx.constrain(p.h);
        if p.holding {
            self.grip_step(k, p);
        }
        self.integrate(p);
        if p.holding {
            self.patch();
        }
        self.solve(p);
        self.glue_pass();
        if p.holding {
            self.tethers(p);
        }
        self.collide(p);
        self.box_post(p);
    }

    /// End of a frame: the force on the hand, whether the film gave way, metrics.
    pub(crate) fn frame_end(&mut self, n: u32) {
        let dt = n as f32 * self.step;
        // force on the hand, smoothed over about 0.1 s: the per-step sum of corrections is noisy
        let f = self.hand_acc;
        let now = len3(f[0], f[1], f[2]) / n as f32 * 1e-5;
        self.hand_n += (now - self.hand_n) * (1.0 - (-dt / 0.1).exp());
        // the film gave way if it was overloaded for most of the frame
        self.gave_way = self.overloaded_steps * 2 > n;
        self.compute_metrics();
    }

    fn init_fold(&mut self) {
        let (nn, mm) = (self.n_cols, self.m_rows);
        let p = &self.pos;
        // anchor: first top row located at ~85% of the flap length from the weld
        let s_id = self.top_i[(mm - 1) * nn + nn / 2] as usize;
        let mut best_j = mm - 2;
        let mut j = mm - 2;
        while j > 0 {
            let id = self.top_i[j * nn + nn / 2] as usize;
            let d = len3(
                p[id * 3] - p[s_id * 3],
                p[id * 3 + 1] - p[s_id * 3 + 1],
                p[id * 3 + 2] - p[s_id * 3 + 2],
            );
            if d >= self.flap_len * 0.85 {
                best_j = j;
                break;
            }
            j -= 1;
        }
        let mut fold = Fold {
            start: Vec::new(),
            end: Vec::new(),
            anchor: Vec::new(),
        };
        for (i, &id) in self.flap_tip.iter().enumerate() {
            let anc = self.top_i[best_j * nn + i] as usize;
            let ao = anc * 3;
            fold.start.push([p[id * 3], p[id * 3 + 1], p[id * 3 + 2]]);
            fold.end.push([
                p[ao] + self.pn[ao] * 0.3,
                p[ao + 1] + self.pn[ao + 1] * 0.3,
                p[ao + 2] + self.pn[ao + 2] * 0.3,
            ]);
            fold.anchor.push(anc);
        }
        self.fold = Some(fold);
    }

    fn compute_normals(&mut self) {
        let nn = self.n_cols;
        let p = &self.pos;
        let pn = &mut self.pn;
        pn.iter_mut().for_each(|v| *v = 0.0);
        let mut tri = |a: usize, b: usize, c: usize| {
            let (ao, bo, co) = (a * 3, b * 3, c * 3);
            let (ux, uy, uz) = (p[bo] - p[ao], p[bo + 1] - p[ao + 1], p[bo + 2] - p[ao + 2]);
            let (vx, vy, vz) = (p[co] - p[ao], p[co + 1] - p[ao + 1], p[co + 2] - p[ao + 2]);
            let (nx, ny, nz) = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
            for o in [ao, bo, co] {
                pn[o] += nx;
                pn[o + 1] += ny;
                pn[o + 2] += nz;
            }
        };
        let grid =
            |idx: &[i32], rows: usize, flip: bool, tri: &mut dyn FnMut(usize, usize, usize)| {
                for j in 0..rows - 1 {
                    for i in 0..nn - 1 {
                        let a = idx[j * nn + i] as usize;
                        let b = idx[j * nn + i + 1] as usize;
                        let c = idx[(j + 1) * nn + i] as usize;
                        let d = idx[(j + 1) * nn + i + 1] as usize;
                        if !flip {
                            tri(a, c, b);
                            tri(b, c, d);
                        } else {
                            tri(a, b, c);
                            tri(b, d, c);
                        }
                    }
                }
            };
        grid(&self.top_i, self.m_rows + self.f_rows, false, &mut tri);
        grid(&self.bot_i, self.m_rows, true, &mut tri);
        for i in 0..self.n {
            let o = i * 3;
            let l = len3(pn[o], pn[o + 1], pn[o + 2]);
            if l > 1e-9 {
                pn[o] /= l;
                pn[o + 1] /= l;
                pn[o + 2] /= l;
            } else {
                pn[o] = 0.0;
                pn[o + 1] = 1.0;
                pn[o + 2] = 0.0;
            }
        }
    }

    fn integrate(&mut self, p: &FrameParams) {
        let (t, g, keep, drag_n, pa) = (p.t, p.g, p.keep, p.drag_n, p.air);
        let (wdx, wdz) = (p.wdx, p.wdz);
        let wind_a = 420.0 * p.h * p.h;
        for i in 0..self.n {
            if self.inv[i] == 0.0 {
                continue;
            }
            let o = i * 3;
            let (nx, ny, nz) = (self.pn[o], self.pn[o + 1], self.pn[o + 2]);
            let pos = &mut self.pos;
            let pv = &mut self.prev;
            let mut vx = pos[o] - pv[o];
            let mut vy = pos[o + 1] - pv[o + 1];
            let mut vz = pos[o + 2] - pv[o + 2];
            // air drag: the film brakes mostly when it moves against the wind
            let vn = (vx * nx + vy * ny + vz * nz) * drag_n;
            vx = (vx - nx * vn) * keep;
            vy = (vy - ny * vn) * keep;
            vz = (vz - nz * vn) * keep;
            pv[o] = pos[o];
            pv[o + 1] = pos[o + 1];
            pv[o + 2] = pos[o + 2];
            pos[o] += vx;
            pos[o + 1] += vy + g;
            pos[o + 2] += vz;
            if pa > 0.0 && self.is_flap[i] == 0 {
                pos[o] += nx * pa;
                pos[o + 1] += ny * pa;
                pos[o + 2] += nz * pa;
            }
            if p.wind {
                let gust = 0.55
                    + 0.3 * (t * 1.1 + pos[o] * 0.05).sin()
                    + 0.2 * (t * 2.6 + pos[o + 2] * 0.08).sin();
                let a = wind_a * gust;
                let fnn = wdx * nx + wdz * nz + 0.25 * ny;
                pos[o] += nx * a * fnn + wdx * a * 0.12;
                pos[o + 1] += ny * a * fnn + a * 0.04;
                pos[o + 2] += nz * a * fnn + wdz * a * 0.12;
            }
        }
    }

    /// The grip moves evenly from where it was toward the hand over the frame's steps, at most
    /// 650 cm/s (one thread on the GPU, in `box_pre`).
    fn grip_step(&mut self, k: u32, p: &FrameParams) {
        let o = p.grab as usize * 3;
        let f = (k + 1) as f32 / p.n as f32;
        let tg = [0, 1, 2].map(|d| p.from[d] + (p.to[d] - p.from[d]) * f);
        let now = [self.pos[o], self.pos[o + 1], self.pos[o + 2]];
        let d = [tg[0] - now[0], tg[1] - now[1], tg[2] - now[2]];
        let l = len3(d[0], d[1], d[2]);
        let s = if l > 1e-6 { l.min(650.0 * p.h) / l } else { 0.0 };
        self.grip_pos = [now[0] + d[0] * s, now[1] + d[1] * s, now[2] + d[2] * s];
    }

    /// The held patch follows the grip rigidly.
    fn patch(&mut self) {
        let g = self.grip_pos;
        for &(j, _, off) in &self.held {
            let jo = j * 3;
            self.prev[jo] = self.pos[jo];
            self.prev[jo + 1] = self.pos[jo + 1];
            self.prev[jo + 2] = self.pos[jo + 2];
            self.pos[jo] = g[0] + off[0];
            self.pos[jo + 1] = (g[1] + off[1]).max(0.015);
            self.pos[jo + 2] = g[2] + off[2];
        }
    }

    /// Film constraints, color by color (each color in parallel on the GPU). The pull of the film on
    /// the held patch is summed in fixed point.
    fn solve(&mut self, p: &FrameParams) {
        let (a_el, a_cmp, a_sh, a_be, emax) = (p.a_el, p.a_cmp, p.a_sh, p.a_be, p.emax);
        let pos = &mut self.pos;
        let inv = &self.inv;
        let held = &self.is_held;
        let mut pull = self.pull;
        for c in 0..self.ca.len() {
            let t = self.ct[c];
            let (a, b) = (self.ca[c] as usize, self.cb[c] as usize);
            let (wa, wb) = (inv[a], inv[b]);
            let w = wa + wb;
            if w == 0.0 {
                continue;
            }
            let (ao, bo) = (a * 3, b * 3);
            let (dx, dy, dz) = (pos[bo] - pos[ao], pos[bo + 1] - pos[ao + 1], pos[bo + 2] - pos[ao + 2]);
            let len = len3(dx, dy, dz);
            if len < 1e-7 {
                continue;
            }
            let r = self.cr[c];
            let (cc, al) = if t == C_STRUCT {
                let rmax = r * emax;
                if len > rmax {
                    // hard stop: the film no longer stretches
                    (len - rmax, 0.0)
                } else if len > r {
                    // elastic range
                    (len - r, a_el)
                } else {
                    // the film wrinkles rather than compresses
                    (len - r, a_cmp)
                }
            } else {
                (len - r, if t == C_SHEAR { a_sh } else { a_be })
            };
            let s = cc / (len * (w + al));
            pos[ao] += dx * s * wa;
            pos[ao + 1] += dy * s * wa;
            pos[ao + 2] += dz * s * wa;
            pos[bo] -= dx * s * wb;
            pos[bo + 1] -= dy * s * wb;
            pos[bo + 2] -= dz * s * wb;
            if held[a] != held[b] {
                // the free end moved by ±d·s; the hand feels the opposite
                let k = if held[a] { s * wb } else { -s * wa };
                pull[0] = pull[0].wrapping_add(fixed(dx * k, FIX_PULL));
                pull[1] = pull[1].wrapping_add(fixed(dy * k, FIX_PULL));
                pull[2] = pull[2].wrapping_add(fixed(dz * k, FIX_PULL));
            }
        }
        self.pull = pull;
    }

    /// The glued flap: each tip sticks to its anchor (one pair per tip, in parallel on the GPU).
    fn glue_pass(&mut self) {
        let pos = &mut self.pos;
        let inv = &self.inv;
        for &(a, b) in &self.glue {
            let (wa, wb) = (inv[a], inv[b]);
            let w = wa + wb;
            if w == 0.0 {
                continue;
            }
            let (ao, bo) = (a * 3, b * 3);
            for d in 0..3 {
                let diff = (pos[bo + d] - pos[ao + d]) / w;
                pos[ao + d] += diff * wa;
                pos[bo + d] -= diff * wb;
            }
        }
    }

    /// Long-range limits from the hand: no particle gets farther from the held patch than the film
    /// between them allows (its length at rest, plus a small constant stretch). Pulled-in particles
    /// pull on the hand.
    fn tethers(&mut self, p: &FrameParams) {
        let pos = &mut self.pos;
        let mut pull = self.pull;
        for i in 0..self.n {
            let (l, a) = self.tether[i];
            if !l.is_finite() || self.is_held[i] || self.inv[i] == 0.0 {
                continue;
            }
            let (o, ao) = (i * 3, a as usize * 3);
            let d = [pos[o] - pos[ao], pos[o + 1] - pos[ao + 1], pos[o + 2] - pos[ao + 2]];
            let dist = len3(d[0], d[1], d[2]);
            let lim = l * (1.0 + p.slack);
            if dist > lim {
                let k = (dist - lim) / dist;
                for c in 0..3 {
                    pos[o + c] -= d[c] * k;
                    pull[c] = pull[c].wrapping_add(fixed(d[c] * k, FIX_PULL));
                }
            }
        }
        self.pull = pull;
    }

    /// Film against the floor and the parcel, per particle against the parcel's pose at the start of
    /// the pass. Contacts split the push by the real mass ratio (a film particle weighs milligrams,
    /// the parcel a kilogram): loose film just moves. Where the film is pulled taut toward the hand
    /// it cannot give way, so the parcel takes the push; those pushes are summed and averaged in
    /// `box_post`. That is how the bag carries the parcel, up to the force the film bears.
    fn collide(&mut self, p: &FrameParams) {
        let bx = self.bx;
        let (soft, bub_k, gf, cf, slack) = (p.soft, p.bub_k, p.gf, p.cf, p.slack);
        let c = bx.center();
        let pc = bx.prev_center();
        let (r, rp) = (bx.r, bx.rp);
        let mut taut = std::mem::take(&mut self.taut);
        taut.clear();
        let pos = &mut self.pos;
        let pv = &mut self.prev;
        for i in 0..self.n {
            if self.inv[i] == 0.0 && !self.is_held[i] {
                continue;
            }
            let o = i * 3;
            let k = self.kind[i];
            let (mut x, mut y, mut z) = (pos[o], pos[o + 1], pos[o + 2]);
            let gy = if k == KIND_TOP {
                0.06
            } else if k == KIND_SEAM {
                0.04
            } else {
                0.015
            };
            if y < gy {
                y = gy;
                pv[o + 1] = gy;
                pv[o] = x - (x - pv[o]) * gf;
                pv[o + 2] = z - (z - pv[o + 2]) * gf;
            }
            if self.is_held[i] || (p.holding && self.tether[i].0 < GRIP_COLLAR) {
                // film pinched between the fingers, and just around them, does not touch the parcel:
                // pushing it there made the fingers and the taut film fight over the parcel, and a
                // parcel swinging into the hand tore the film at the fingers' edge
                pos[o] = x;
                pos[o + 1] = y;
                pos[o + 2] = z;
                continue;
            }
            let m = if k == KIND_BOTTOM { 0.22 } else { 0.34 };
            let (ex, ey, ez) = (bx.hx + m, bx.hy + m, bx.hz + m);
            // in the parcel frame (from its center)
            let [mut dx, mut dy, mut dz] = mul_t(&r, [x - c[0], y - c[1], z - c[2]]);
            if dx.abs() < ex && dy.abs() < ey && dz.abs() < ez {
                // continuous collision: exit through the face the particle came from at the previous
                // step, whichever sheet it belongs to. The loose end of a carried bag folds under the
                // parcel: keeping the top sheet off the bottom face shoved that film through the parcel.
                let [rx, ry, rz] = mul_t(&rp, [pv[o] - pc[0], pv[o + 1] - pc[1], pv[o + 2] - pc[2]]);
                let mut face: i32 = -1;
                let mut best_r = 1.0f32;
                let ox = rx.abs() / ex;
                if ox >= best_r {
                    best_r = ox;
                    face = if rx < 0.0 { 0 } else { 1 };
                }
                let oy = ry.abs() / ey;
                if oy >= best_r {
                    best_r = oy;
                    face = if ry < 0.0 { 2 } else { 3 };
                }
                let oz = rz.abs() / ez;
                if oz >= best_r {
                    face = if rz < 0.0 { 4 } else { 5 };
                }
                if face < 0 {
                    // already inside: the nearest face
                    let mut best = ex - rx.abs();
                    face = if rx < 0.0 { 0 } else { 1 };
                    if ey - ry.abs() < best {
                        best = ey - ry.abs();
                        face = if ry < 0.0 { 2 } else { 3 };
                    }
                    if ez - rz.abs() < best {
                        face = if rz < 0.0 { 4 } else { 5 };
                    }
                }
                let pen = match face {
                    0 => ex + dx,
                    1 => ex - dx,
                    2 => ey + dy,
                    3 => ey - dy,
                    4 => ez + dz,
                    _ => ez - dz,
                };
                let mv = if pen <= soft { pen * bub_k } else { pen - soft + soft * bub_k };
                let nl: V3 = match face {
                    0 => [-1.0, 0.0, 0.0],
                    1 => [1.0, 0.0, 0.0],
                    2 => [0.0, -1.0, 0.0],
                    3 => [0.0, 1.0, 0.0],
                    4 => [0.0, 0.0, -1.0],
                    _ => [0.0, 0.0, 1.0],
                };
                let nw = mul(&r, nl);
                // the film taut toward the hand cannot give way away from it: the parcel takes the
                // push. "Toward the hand" is the straight line, like the long-range limits: a rule that
                // let film on a face press without pushing (since the real film wraps around the
                // edge) made the limits and the contacts fight over that film.
                let mut wp = 1.0f32;
                if p.holding {
                    let (l, a) = self.tether[i];
                    if l.is_finite() {
                        let ao = a as usize * 3;
                        let u = [pos[ao] - x, pos[ao + 1] - y, pos[ao + 2] - z];
                        let du = len3(u[0], u[1], u[2]);
                        if du > 1e-6 && du >= l * (1.0 + slack) - 0.05 {
                            let nu = (nw[0] * u[0] + nw[1] * u[1] + nw[2] * u[2]) / du;
                            if nu < 0.0 {
                                wp = 1.0 - nu * nu;
                            }
                        }
                    }
                }
                let arm = mul(&r, [dx.clamp(-bx.hx, bx.hx), dy.clamp(-bx.hy, bx.hy), dz.clamp(-bx.hz, bx.hz)]);
                let wb = p.ratio * bx.response(arm, nw).1;
                let mvp = mv * wp / (wp + wb);
                let cb = mv - mvp;
                match face {
                    0 => dx -= mvp,
                    1 => dx += mvp,
                    2 => dy -= mvp,
                    3 => dy += mvp,
                    4 => dz -= mvp,
                    _ => dz += mvp,
                }
                if wp < 1.0 && cb > 1e-9 {
                    // the parcel's part, pushed in turn in box_post (from where the particle was)
                    taut.push(TautContact { pos: [x, y, z], face: face as u32, margin: m, share: cb / mv });
                }
                if wp < 1.0 && self.tether[i].0 > FRICTION_FROM {
                    // Coulomb friction for film pressed by the load: it does not slide along the parcel
                    // while the sideways pull stays under FILM_FRICTION times the press (the depth pushed
                    // out this step stands for both). Without it the long-range limits, straight lines
                    // through the parcel, dragged the film along the faces away from the edges.
                    let rel = [dx - rx, dy - ry, dz - rz];
                    let rn = rel[0] * nl[0] + rel[1] * nl[1] + rel[2] * nl[2];
                    let t = [rel[0] - nl[0] * rn, rel[1] - nl[1] * rn, rel[2] - nl[2] * rn];
                    let tl = len3(t[0], t[1], t[2]);
                    if tl > 1e-9 {
                        let k = (FILM_FRICTION * mv / tl).min(1.0);
                        dx -= t[0] * k;
                        dy -= t[1] * k;
                        dz -= t[2] * k;
                    }
                }
                let wd = mul(&r, [dx, dy, dz]);
                x = c[0] + wd[0];
                y = c[1] + wd[1];
                z = c[2] + wd[2];
                if face == 2 || face == 3 {
                    // friction: the film follows the parcel along its top and bottom faces. Motion
                    // relative to the parcel, tangential part damped, plus the parcel's own motion there.
                    let u = mul(&r, [(dx - rx) * cf, dy - ry, (dz - rz) * cf]);
                    let was = mul(&rp, [dx, dy, dz]);
                    let mo = [x - (pc[0] + was[0]), y - (pc[1] + was[1]), z - (pc[2] + was[2])];
                    pv[o] = x - (mo[0] + u[0]);
                    pv[o + 1] = y - (mo[1] + u[1]);
                    pv[o + 2] = z - (mo[2] + u[2]);
                }
            }
            pos[o] = x;
            pos[o + 1] = y;
            pos[o + 2] = z;
        }
        self.taut = taut;
    }

    /// End of a step for the parcel (one thread on the GPU): the taut film pushes the parcel, contact
    /// by contact against its updated pose (pushes along the same direction do not add up), as far
    /// as the film bears; then the forces on the hand, floor, velocities.
    pub(crate) fn box_post(&mut self, p: &FrameParams) {
        let pull = std::mem::take(&mut self.pull);
        for d in 0..3 {
            self.hand_acc[d] += pull[d] as f32 / FIX_PULL * p.fk;
        }
        let mut load = [0.0f32; 3];
        let mut overloaded = false;
        for tc in &self.taut {
            let bx = &mut self.bx;
            let l = bx.to_local(tc.pos);
            let (ex, ey, ez) = (bx.hx + tc.margin, bx.hy + tc.margin, bx.hz + tc.margin);
            let pen = match tc.face {
                0 => ex + l[0],
                1 => ex - l[0],
                2 => ey + l[1],
                3 => ey - l[1],
                4 => ez + l[2],
                _ => ez - l[2],
            };
            if pen <= 0.0 {
                continue;
            }
            let mv = if pen <= p.soft { pen * p.bub_k } else { pen - p.soft + p.soft * p.bub_k };
            let mut cb = mv * tc.share;
            // the taut film moves the parcel only as far as its strength allows this step
            let room = p.budget - len3(load[0], load[1], load[2]);
            if cb > room {
                if cb > 2.0 * room.max(0.0) {
                    overloaded = true;
                }
                cb = room.max(0.0);
            }
            if cb <= 1e-9 {
                continue;
            }
            let nl: V3 = match tc.face {
                0 => [-1.0, 0.0, 0.0],
                1 => [1.0, 0.0, 0.0],
                2 => [0.0, -1.0, 0.0],
                3 => [0.0, 1.0, 0.0],
                4 => [0.0, 0.0, -1.0],
                _ => [0.0, 0.0, 1.0],
            };
            let nw = mul(&bx.r, nl);
            let arm = mul(&bx.r, [l[0].clamp(-bx.hx, bx.hx), l[1].clamp(-bx.hy, bx.hy), l[2].clamp(-bx.hz, bx.hz)]);
            // the push's linear part: the impulse in mass-1 units
            let lam = bx.push(arm, [-nw[0], -nw[1], -nw[2]], cb);
            bx.carried = true;
            for d in 0..3 {
                load[d] += nw[d] * lam;
            }
        }
        if overloaded {
            self.overloaded_steps += 1;
        }
        // the parcel's weight carried by the taut film pulls on the hand
        let fk = p.mass / (p.h * p.h);
        for d in 0..3 {
            self.hand_acc[d] += load[d] * fk;
        }
        self.bx.floor();
        self.bx.finish(p.h);
    }

    fn compute_metrics(&mut self) {
        let (nn, mm) = (self.n_cols, self.m_rows);
        let p = &self.pos;
        let s = &mut self.strain_a;
        s.iter_mut().for_each(|v| *v = 0.0);
        let mut hist = [0u32; 201];
        let mut cnt = 0u32;
        for c in 0..self.ca.len() {
            if self.ct[c] != C_STRUCT {
                continue;
            }
            let (a, b) = (self.ca[c] as usize, self.cb[c] as usize);
            let (ao, bo) = (a * 3, b * 3);
            let e = len3(p[bo] - p[ao], p[bo + 1] - p[ao + 1], p[bo + 2] - p[ao + 2]) / self.cr[c]
                - 1.0;
            if e > s[a] {
                s[a] = e;
            }
            if e > s[b] {
                s[b] = e;
            }
            hist[((e * 400.0).floor() as i64).clamp(0, 200) as usize] += 1;
            cnt += 1;
        }
        // strain where the hand holds the film: the highest among the held particles
        self.grip = self.held.iter().fold(0.0f32, |g, &(j, _, _)| g.max(s[j]));
        let mut acc = 0u32;
        self.peak = 0.0;
        for (k, &hk) in hist.iter().enumerate() {
            acc += hk;
            if acc as f32 >= cnt as f32 * 0.98 {
                self.peak = k as f32 / 400.0;
                break;
            }
        }
        // "girth" stretch: length of the film around the parcel, across the width and the length
        let dist = |u: i32, v: i32| {
            let (u, v) = (u as usize * 3, v as usize * 3);
            len3(p[v] - p[u], p[v + 1] - p[u + 1], p[v + 2] - p[u + 2])
        };
        let (jm, im) = (mm / 2, nn / 2);
        let mut gw = 0.0;
        let mut gl = 0.0;
        for i in 0..nn - 1 {
            gw += dist(self.top_i[jm * nn + i], self.top_i[jm * nn + i + 1])
                + dist(self.bot_i[jm * nn + i], self.bot_i[jm * nn + i + 1]);
        }
        for j in 0..mm - 1 {
            gl += dist(self.top_i[j * nn + im], self.top_i[(j + 1) * nn + im])
                + dist(self.bot_i[j * nn + im], self.bot_i[(j + 1) * nn + im]);
        }
        self.girth = (gw / (2.0 * self.wb) - 1.0)
            .max(gl / (2.0 * self.lb) - 1.0)
            .max(0.0);
        let mut e = 0.0f32;
        for i in 0..self.n * 3 {
            let d = p[i] - self.last[i];
            e += d * d;
        }
        self.frame_rms = (e / self.n as f32).sqrt();
        self.last.copy_from_slice(&self.pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Box 29.5 × 29.5 × 7 cm + one layer of 4 mm bubble wrap (30% compression).
    fn cfg(wb: f32, lb: f32, drop: bool) -> Config {
        let add = 0.8f32;
        let comp = 0.7f32;
        Config {
            wb,
            lb,
            flap: 4.0,
            hx: (29.5 + add) / 2.0,
            hy: (7.0 + add) / 2.0,
            hz: (29.5 + add) / 2.0,
            ix: 29.5 / 2.0 + add * comp / 2.0,
            iy: 7.0 / 2.0 + add * comp / 2.0,
            iz: 29.5 / 2.0 + add * comp / 2.0,
            stretch: 0.08,
            drop,
            spacing: Config::CPU_SPACING,
            max_points: Config::CPU_MAX_POINTS,
        }
    }

    fn run(e: &mut Engine, seconds: f32) {
        let frames = (seconds * 60.0) as usize;
        for _ in 0..frames {
            e.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
        }
    }

    fn particles_inside_box(e: &Engine) -> usize {
        let b = e.bx;
        let iy = b.hy - (b.hx - b.ix);
        (0..e.n)
            .filter(|&i| {
                let l = b.to_local([e.pos[i * 3], e.pos[i * 3 + 1], e.pos[i * 3 + 2]]);
                l[0].abs() < b.ix - 0.05 && l[1].abs() < iy - 0.05 && l[2].abs() < b.ix - 0.05
            })
            .count()
    }

    #[test]
    fn comfortable_bag_settles_without_jitter() {
        let mut e = Engine::new(cfg(40.0, 52.5, true));
        run(&mut e, 12.0);
        assert!(
            e.metrics()[3] == 1.0,
            "the wrapping sequence must be finished"
        );
        assert!(
            e.girth() < 0.01,
            "comfortable poly mailer: girth stretch {} too large",
            e.girth()
        );
        // visible displacement from one frame to the next: < 0.03 mm on average
        assert!(
            e.frame_rms() < 0.003,
            "the film is still vibrating: {} cm/frame",
            e.frame_rms()
        );
        assert!(e.positions().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tight_bag_stretches_close_to_the_limit() {
        let mut e = Engine::new(cfg(35.0, 45.0, true));
        run(&mut e, 12.0);
        let g = e.girth();
        assert!(
            g > 0.04 && g < 0.12,
            "tight poly mailer: unexpected girth stretch {}",
            g
        );
        assert!(
            e.frame_rms() < 0.003,
            "the film is still vibrating: {} cm/frame",
            e.frame_rms()
        );
    }

    /// Film leaves the parcel through the face it came from, whichever sheet it belongs to: turned
    /// upside down in the bag, the (symmetric) parcel leaves the film where it is. A rule keeping the
    /// top sheet off the bottom face shoved that film through the parcel when a carried bag's loose
    /// end folded under it.
    #[test]
    fn upside_down_the_parcel_leaves_the_film_in_place() {
        let mut e = Engine::new(cfg(40.0, 52.5, false));
        run(&mut e, 4.0);
        e.bx.turn_over();
        let before = e.pos.clone();
        run(&mut e, 0.5);
        let moved = before
            .chunks(3)
            .zip(e.pos.chunks(3))
            .map(|(a, b)| len3(a[0] - b[0], a[1] - b[1], a[2] - b[2]))
            .fold(0.0, f32::max);
        assert!(moved < 0.5, "the film moved {moved} cm");
        assert_eq!(particles_inside_box(&e), 0);
    }

    /// Lifted by hand, the film stays wrapped around the parcel's edges: the long-range limits
    /// (straight lines through the parcel) dragged the film along the faces away from the edges, and
    /// links stretched across an edge cut through the drawn parcel by over 2 cm. Friction of the
    /// pressed film holds it.
    #[test]
    fn lifted_by_hand_the_film_stays_around_the_edges() {
        // at the browser's mesh (WebGPU): the coarse CPU mesh's longer links cut deeper either way
        let fine = Config { spacing: Config::GPU_SPACING, max_points: Config::GPU_MAX_POINTS, ..cfg(40.0, 52.5, false) };
        for col in [0.5f32, 0.2] {
            let mut e = Engine::new(fine);
            e.set_load(1200.0, 60.0);
            run(&mut e, 4.0);
            let (rows, cols) = (e.rows(), e.cols());
            let id = e.top_indices()[(rows / 2) * cols + ((cols - 1) as f32 * col) as usize] as usize;
            let p = e.positions().to_vec();
            let mut deepest = 0.0f32;
            for f in 0..240 {
                let t = (f as f32 / 60.0).min(2.0);
                e.set_grab(id, p[id * 3], p[id * 3 + 1] + 25.0 * t, p[id * 3 + 2]);
                e.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
                // how deep the middle of a film link goes into the parcel
                for c in 0..e.ca.len() {
                    let (a, b) = (e.ca[c] as usize * 3, e.cb[c] as usize * 3);
                    let m = [0, 1, 2].map(|d| (e.pos[a + d] + e.pos[b + d]) / 2.0);
                    let l = e.bx.to_local(m);
                    deepest = deepest.max((e.bx.hx - l[0].abs()).min(e.bx.hy - l[1].abs()).min(e.bx.hz - l[2].abs()));
                }
            }
            assert!(e.bx.y > BOX_FLOOR + 10.0, "parcel not lifted: {}", e.bx.y);
            assert!(deepest < 1.5, "grab at column {col}: the film cuts {deepest} cm into the parcel");
        }
    }

    #[test]
    fn fast_box_moves_do_not_tunnel_through_the_film() {
        let mut e = Engine::new(cfg(40.0, 52.5, false));
        run(&mut e, 4.0);
        for target in [[60.0f32, 10.0, 30.0], [-20.0, 30.0, -10.0], [0.0, 0.0, 0.0]] {
            // held by its center: it moves without turning
            e.set_box_held(true, [0.0; 3], [target[0], target[1] + e.bx.hy, target[2]], 0.0);
            for _ in 0..40 {
                e.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
                assert_eq!(particles_inside_box(&e), 0, "the film tunneled through the parcel");
            }
            e.set_box_held(false, [0.0; 3], [0.0; 3], 0.0);
            run(&mut e, 1.0);
        }
    }

    #[test]
    fn a_hand_grip_spreads_the_pull() {
        let mut e = Engine::new(cfg(40.0, 52.5, false));
        e.set_load(1e6, 60.0); // too heavy to lift: only the film moves
        run(&mut e, 4.0);
        let id = e.top_indices()[(e.rows() / 2) * e.cols() + e.cols() / 2] as usize;
        let p = e.positions();
        let (x, y, z) = (p[id * 3], p[id * 3 + 1], p[id * 3 + 2]);
        for f in 0..60 {
            e.set_grab(id, x, y + 8.0 * (f + 1) as f32 / 60.0, z);
            e.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
        }
        let grip = e.metrics()[6];
        assert!(grip > 0.02 && grip < 0.45, "grip strain {grip}");
        e.clear_grab();
        run(&mut e, 1.0);
        assert!(e.positions().iter().all(|v| v.is_finite()));
        assert_eq!(e.metrics()[6], 0.0);
    }

    /// Packs the bag, grabs the middle of a side seam, and moves the pointer up and out for 4 s.
    /// Returns the highest grip strain after the first half second, and the mean over the last 2 s.
    fn pull_by_the_seam(e: &mut Engine) -> (f32, f32) {
        run(e, 4.0);
        let id = e.top_indices()[(e.rows() / 2) * e.cols()] as usize;
        let p = e.positions();
        let (x, y, z) = (p[id * 3], p[id * 3 + 1], p[id * 3 + 2]);
        let (mut worst, mut sum) = (0.0f32, 0.0f32);
        for f in 0..240 {
            e.set_grab(id, x - 10.0, y + 40.0, z);
            e.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
            let g = e.metrics()[6];
            if f > 30 {
                worst = worst.max(g);
            }
            if f >= 120 {
                sum += g;
            }
        }
        (worst, sum / 120.0)
    }

    #[test]
    fn a_light_parcel_is_carried_by_the_film_and_tips() {
        let mut e = Engine::new(cfg(40.0, 52.5, false));
        e.set_load(1200.0, 60.0);
        let (worst, mean) = pull_by_the_seam(&mut e);
        let m = e.metrics();
        // the hand bears the parcel's weight (11.8 N), through the film
        assert!(m[8] > 8.0 && m[8] < 25.0, "hand force {} N", m[8]);
        assert_eq!(m[7], 0.0, "rupture warning for a parcel the film can carry");
        // brief peaks next to the fingers while the parcel swings; low on average
        assert!(worst < 1.0 && mean < 0.3, "film strained to {worst} (mean {mean})");
        assert!(e.bx.y > BOX_FLOOR + 10.0, "parcel at {}", e.bx.y);
        assert!(e.bx.r[4] < 0.9, "parcel still flat: up {}", e.bx.r[4]);
        // no free film inside the parcel; the film between the fingers may overlap its face a little
        let b = e.bx;
        for i in 0..e.n {
            let l = b.to_local([e.pos[i * 3], e.pos[i * 3 + 1], e.pos[i * 3 + 2]]);
            let depth = (b.hx - l[0].abs()).min(b.hy - l[1].abs()).min(b.hz - l[2].abs());
            if e.is_held[i] {
                assert!(depth < 1.5, "fingers {depth} cm into the parcel");
            } else {
                assert!(depth < 0.4, "film {depth} cm inside the parcel (particle {i})");
            }
        }
    }

    #[test]
    fn a_parcel_too_heavy_for_the_film_stays_and_the_hand_stops() {
        let mut e = Engine::new(cfg(40.0, 52.5, false));
        e.set_load(20000.0, 60.0);
        pull_by_the_seam(&mut e);
        let m = e.metrics();
        assert!((e.bx.y - BOX_FLOOR).abs() < 0.5, "parcel at {}", e.bx.y);
        assert!(m[8] < crate::hand::capacity_newtons(60.0) * 1.3, "hand force {} N", m[8]);
        assert_eq!(m[7], 1.0, "no rupture warning");
    }

    #[test]
    fn toys_keep_the_simulation_finite() {
        let mut e = Engine::new(cfg(40.0, 52.5, false));
        run(&mut e, 4.0);
        e.shake(42);
        assert!(e.drop_from(40.0));
        for _ in 0..120 {
            e.advance(1.0 / 60.0, 1.0, 64, true, 0.6);
        }
        assert!(e.positions().iter().all(|v| v.is_finite()));
        assert!(e.box_state()[1] >= BOX_FLOOR - 1e-4);
    }
}

/// Jump diagnostics: run with `cargo test --release diag -- --ignored --nocapture`.
#[cfg(test)]
mod diag {
    use super::*;

    fn cfg(drop: bool) -> Config {
        Config { wb: 40.0, lb: 52.5, flap: 4.0, hx: 15.15, hy: 3.9, hz: 15.15, ix: 15.03, iy: 3.78, iz: 15.03, stretch: 0.08, drop, spacing: Config::CPU_SPACING, max_points: Config::CPU_MAX_POINTS }
    }

    /// Frame durations: steady 60 Hz (0), steady 120 Hz (1), or a 120 Hz display with hitches (2).
    fn frame_dt(f: usize, mode: u8) -> f32 {
        if mode == 0 {
            1.0 / 60.0
        } else if mode == 1 {
            1.0 / 120.0
        } else if f % 47 == 0 {
            1.0 / 30.0
        } else if f % 13 == 0 {
            1.0 / 60.0
        } else {
            1.0 / 120.0
        }
    }

    struct Stats {
        film: Vec<f32>,
        boxa: Vec<f32>,
        worst: Vec<(f32, usize, u8)>,
    }

    /// Runs `frames` frames, calling `act(engine, frame)` before each, and records accelerations
    /// normalized to cm per (1/60 s)².
    fn run(e: &mut Engine, frames: usize, jitter: u8, speed: f32, mut act: impl FnMut(&mut Engine, usize)) -> Stats {
        let mut hist: Vec<Vec<f32>> = vec![];
        let mut bhist: Vec<[f32; 3]> = vec![];
        let mut dts: Vec<f32> = vec![];
        let mut st = Stats { film: vec![], boxa: vec![], worst: vec![] };
        for f in 0..frames {
            act(e, f);
            let n = e.advance(frame_dt(f, jitter), speed, 64, false, 0.0);
            if n == 0 {
                continue;
            }
            hist.push(e.positions().to_vec());
            bhist.push(e.bx.center());
            dts.push(n as f32 * e.step);
            let k = hist.len();
            if k >= 3 {
                // second difference with uneven steps: a = 2/(t1+t2) * ((x2-x1)/t2 - (x1-x0)/t1), scaled to (1/60 s)²
                let (t1, t2) = (dts[k - 2], dts[k - 1]);
                let s = 2.0 / (t1 + t2) / 3600.0;
                let (x0, x1, x2) = (&hist[k - 3], &hist[k - 2], &hist[k - 1]);
                let mut worst = (0.0f32, 0usize);
                for i in 0..e.n {
                    if e.is_held[i] || e.inv[i] == 0.0 {
                        continue;
                    }
                    let mut a2 = 0.0;
                    for d in 0..3 {
                        let o = i * 3 + d;
                        let a = s * ((x2[o] - x1[o]) / t2 - (x1[o] - x0[o]) / t1);
                        a2 += a * a;
                    }
                    if a2 > worst.0 {
                        worst = (a2, i);
                    }
                }
                let wa = worst.0.sqrt();
                st.film.push(wa);
                st.worst.push((wa, f, e.kind[worst.1]));
                let (b0, b1, b2) = (bhist[k - 3], bhist[k - 2], bhist[k - 1]);
                let ba: f32 = (0..3).map(|d| (s * ((b2[d] - b1[d]) / t2 - (b1[d] - b0[d]) / t1)).powi(2)).sum::<f32>().sqrt();
                st.boxa.push(ba);
            }
        }
        st
    }

    fn report(name: &str, st: &Stats) {
        let pct = |v: &Vec<f32>, p: f32| {
            let mut s = v.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[((s.len() - 1) as f32 * p) as usize]
        };
        let mut w = st.worst.clone();
        w.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let top: Vec<String> = w.iter().take(3).map(|(a, f, k)| format!("{a:.1}@f{f}/k{k}")).collect();
        println!(
            "{name:<34} film accel p50 {:>6.2} p99 {:>7.2} max {:>7.2} | box p99 {:>6.2} | worst {}",
            pct(&st.film, 0.5), pct(&st.film, 0.99), pct(&st.film, 1.0), pct(&st.boxa, 0.99), top.join(" ")
        );
    }

    fn packed() -> Engine {
        let mut e = Engine::new(cfg(false));
        for _ in 0..240 {
            e.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
        }
        e
    }

    fn max(v: &[f32]) -> f32 {
        v.iter().cloned().fold(0.0, f32::max)
    }
    fn p99(v: &[f32]) -> f32 {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[((s.len() - 1) as f32 * 0.99) as usize]
    }

    #[test]
    fn uneven_frames_do_not_shake_the_film_at_rest() {
        let mut e = packed();
        let st = run(&mut e, 240, 2, 1.0, |_, _| {});
        assert!(max(&st.film) < 0.01, "film shakes at rest: {}", max(&st.film));
    }

    #[test]
    fn carrying_by_the_seam_is_smooth() {
        // 5 s at 60 Hz and on a 120 Hz display, in cm per (1/60 s)² (free fall is 0.27). Shorter
        // frames show more of the per-step noise, hence the looser bounds at 120 Hz.
        for (jitter, frames, p99_max, max_max) in [(0u8, 300, 10.0, 15.0), (1, 600, 15.0, 30.0)] {
            let mut e = packed();
            e.set_load(1200.0, 60.0);
            let id = e.top_indices()[(e.rows() / 2) * e.cols()] as usize;
            let p = e.positions().to_vec();
            let st = run(&mut e, frames, jitter, 1.0, |e, _| e.set_grab(id, p[id * 3] - 10.0, p[id * 3 + 1] + 40.0, p[id * 3 + 2]));
            let (q, m) = (p99(&st.film), max(&st.film));
            assert!(q < p99_max && m < max_max, "{} Hz: p99 {q} max {m}", [60, 120][jitter as usize]);
        }
    }

    #[test]
    #[ignore]
    fn diag_jumps() {
        for jitter in [0u8, 1, 2] {
            let tag = ["60 Hz", "120 Hz", "uneven"][jitter as usize];
            let mut e = Engine::new(cfg(true));
            report(&format!("pack+drop [{tag}]"), &run(&mut e, 420, jitter, 1.0, |_, _| {}));

            let mut e = packed();
            report(&format!("rest [{tag}]"), &run(&mut e, 240, jitter, 1.0, |_, _| {}));

            let mut e = packed();
            let id = e.top_indices()[(e.rows() / 2) * e.cols() + e.cols() / 2] as usize;
            let p = e.positions().to_vec();
            report(&format!("lift top center [{tag}]"), &run(&mut e, 300, jitter, 1.0, |e, f| {
                if f < 200 { e.set_grab(id, p[id * 3], p[id * 3 + 1] + 30.0, p[id * 3 + 2]) } else { e.clear_grab() }
            }));

            let mut e = packed();
            e.set_load(1200.0, 60.0);
            let id = e.top_indices()[(e.rows() / 2) * e.cols()] as usize;
            let p = e.positions().to_vec();
            report(&format!("carry by seam [{tag}]"), &run(&mut e, 360, jitter, 1.0, |e, f| {
                if f < 240 { e.set_grab(id, p[id * 3] - 10.0, p[id * 3 + 1] + 40.0, p[id * 3 + 2]) } else { e.clear_grab() }
            }));

            let mut e = packed();
            report(&format!("shake + drop [{tag}]"), &run(&mut e, 360, jitter, 1.0, |e, f| {
                if f == 10 { e.shake(7) }
                if f == 150 { e.drop_from(40.0); }
            }));

            let mut e = packed();
            report(&format!("carry parcel by corner [{tag}]"), &run(&mut e, 300, jitter, 1.0, |e, f| {
                let t = f as f32 / 60.0;
                if f < 240 { e.set_box_held(true, [15.0, 3.9, 15.0], [30.0 * (t * 2.0).sin(), 25.0, 20.0 * (t * 3.0).cos()], 0.0) } else { e.set_box_held(false, [0.0; 3], [0.0; 3], 0.0) }
            }));
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    /// Compute per frame: `cargo test --release bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_frame() {
        let mut e = Engine::new(Config { wb: 40.0, lb: 52.5, flap: 4.0, hx: 15.15, hy: 3.9, hz: 15.15, ix: 15.03, iy: 3.78, iz: 15.03, stretch: 0.08, drop: false, spacing: Config::CPU_SPACING, max_points: Config::CPU_MAX_POINTS });
        for _ in 0..240 { e.advance(1.0 / 60.0, 1.0, 64, false, 0.0); }
        let id = e.top_indices()[(e.rows() / 2) * e.cols()] as usize;
        let p = e.positions().to_vec();
        for (name, grab) in [("resting", false), ("carrying", true)] {
            let t0 = std::time::Instant::now();
            for _ in 0..300 {
                if grab { e.set_grab(id, p[id * 3] - 10.0, p[id * 3 + 1] + 40.0, p[id * 3 + 2]) }
                e.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 300.0;
            println!("{name}: {} particles, 16 steps per frame: {ms:.2} ms per frame ({:.0} µs per step)", e.n, ms * 1000.0 / 16.0);
        }
    }
}

