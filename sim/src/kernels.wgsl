// GPU version of one fixed step of the simulation (see engine.rs `substep`). Each entry point is a
// function of the CPU engine run in parallel: same order, same maths, same fixed-point sums.
// Units: cm, s. Y up, ground at y = 0.

const BOX_FLOOR: f32 = 0.26;
const GRAVITY: f32 = 981.0;
const HAND_SPEED: f32 = 220.0;
const MAX_TURN: f32 = 0.1;
const FRICTION: f32 = 0.6;
const FIX_PULL: f32 = 1.0e5;
const FILM_FRICTION: f32 = 0.15;
const FRICTION_FROM: f32 = 5.0;
const KIND_TOP: u32 = 0u;
const KIND_BOTTOM: u32 = 1u;
const KIND_SEAM: u32 = 2u;
const C_STRUCT: u32 = 0u;
const C_SHEAR: u32 = 1u;
// particle info bits: kind (2 bits), flap, held by the hand, pinned (inverse mass 0)
const INFO_FLAP: u32 = 4u;
const INFO_HELD: u32 = 8u;
const INFO_PINNED: u32 = 16u;
// film within this distance (along the film) of the held patch does not touch the parcel
const GRIP_COLLAR: f32 = 1.5;

// Parcel state: a flat array shared with Parcel::to_array (parcel.rs)
const B_X: u32 = 0u;
const B_PX: u32 = 3u;
const B_V: u32 = 6u;
const B_Q: u32 = 9u;
const B_PQ: u32 = 13u;
const B_W: u32 = 17u;
const B_H: u32 = 20u;
const B_IX: u32 = 23u;
const B_HELD: u32 = 24u;
const B_CARRIED: u32 = 25u;
const B_ANCHOR: u32 = 26u;
const B_LEN: u32 = 29u;
const B_S: u32 = 30u;
const B_T: u32 = 33u;
const B_HV: u32 = 36u;
const B_TAUT: u32 = 39u;
const B_TAUTF: u32 = 42u;
const B_TOUCHING: u32 = 43u;
const B_FALL: u32 = 44u;
const B_GRIP: u32 = 45u;
const B_HAND: u32 = 48u;
const B_OVER: u32 = 51u;
const B_K: u32 = 52u;

struct Params {
    n: u32,
    h: f32,
    holding: u32,
    grab: u32,
    from_x: f32, from_y: f32, from_z: f32,
    to_x: f32, to_y: f32, to_z: f32,
    slack: f32,
    t: f32,
    wind: u32,
    wdx: f32,
    wdz: f32,
    air: f32,
    keep: f32,
    drag_n: f32,
    g: f32,
    a_el: f32,
    a_cmp: f32,
    a_sh: f32,
    a_be: f32,
    emax: f32,
    fk: f32,
    mass: f32,
    ratio: f32,
    budget: f32,
    soft: f32,
    bub_k: f32,
    gf: f32,
    cf: f32,
    n_particles: u32,
    n_held: u32,
    n_glue: u32,
    taut_cap: u32,
};

struct Con { a: u32, b: u32, r: f32, t: u32 };
struct Held { id: u32, ox: f32, oy: f32, oz: f32 };
struct Tether { l: f32, a: u32 };
struct Taut { x: f32, y: f32, z: f32, face: u32, margin: f32, share: f32 };
struct Range { start: u32, end: u32, p0: u32, p1: u32 };

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> pos: array<f32>;
@group(0) @binding(2) var<storage, read_write> prev: array<f32>;
@group(0) @binding(3) var<storage, read> normals: array<f32>;
@group(0) @binding(4) var<storage, read> info: array<u32>;
@group(0) @binding(5) var<storage, read> cons: array<Con>;
@group(0) @binding(6) var<storage, read> held: array<Held>;
@group(0) @binding(7) var<storage, read> tether: array<Tether>;
@group(0) @binding(8) var<storage, read> glue: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> boxs: array<f32>;
@group(0) @binding(10) var<storage, read_write> sums: array<atomic<i32>>;
@group(0) @binding(11) var<storage, read_write> taut: array<Taut>;
@group(1) @binding(0) var<uniform> color: Range;

fn get3(i: u32) -> vec3<f32> { return vec3<f32>(pos[i * 3u], pos[i * 3u + 1u], pos[i * 3u + 2u]); }
fn set3(i: u32, v: vec3<f32>) { pos[i * 3u] = v.x; pos[i * 3u + 1u] = v.y; pos[i * 3u + 2u] = v.z; }
fn getp(i: u32) -> vec3<f32> { return vec3<f32>(prev[i * 3u], prev[i * 3u + 1u], prev[i * 3u + 2u]); }
fn setp(i: u32, v: vec3<f32>) { prev[i * 3u] = v.x; prev[i * 3u + 1u] = v.y; prev[i * 3u + 2u] = v.z; }
fn fixed_pull(v: f32) -> i32 { return i32(round(clamp(v * FIX_PULL, -2.0e9, 2.0e9))); }

// ---------------------------------------------------------------- parcel (one thread)

struct Box {
    p: vec3<f32>, pp: vec3<f32>, v: vec3<f32>, q: vec4<f32>, pq: vec4<f32>, w: vec3<f32>,
    h: vec3<f32>, ix: f32, held: bool, carried: bool, anchor: vec3<f32>, len: f32,
    s: vec3<f32>, t: vec3<f32>, hv: vec3<f32>, taut: vec3<f32>, tautf: bool, touching: u32, fall: f32,
};
var<private> B: Box;

fn bv3(o: u32) -> vec3<f32> { return vec3<f32>(boxs[o], boxs[o + 1u], boxs[o + 2u]); }
fn bset3(o: u32, v: vec3<f32>) { boxs[o] = v.x; boxs[o + 1u] = v.y; boxs[o + 2u] = v.z; }

fn load_box() {
    B.p = bv3(B_X);
    B.pp = bv3(B_PX);
    B.v = bv3(B_V);
    B.q = vec4<f32>(boxs[B_Q], boxs[B_Q + 1u], boxs[B_Q + 2u], boxs[B_Q + 3u]);
    B.pq = vec4<f32>(boxs[B_PQ], boxs[B_PQ + 1u], boxs[B_PQ + 2u], boxs[B_PQ + 3u]);
    B.w = bv3(B_W);
    B.h = bv3(B_H);
    B.ix = boxs[B_IX];
    B.held = boxs[B_HELD] > 0.5;
    B.carried = boxs[B_CARRIED] > 0.5;
    B.anchor = bv3(B_ANCHOR);
    B.len = boxs[B_LEN];
    B.s = bv3(B_S);
    B.t = bv3(B_T);
    B.hv = bv3(B_HV);
    B.taut = bv3(B_TAUT);
    B.tautf = boxs[B_TAUTF] > 0.5;
    B.touching = u32(boxs[B_TOUCHING]);
    B.fall = boxs[B_FALL];
}

fn store_box() {
    bset3(B_X, B.p);
    bset3(B_PX, B.pp);
    bset3(B_V, B.v);
    boxs[B_Q] = B.q.x; boxs[B_Q + 1u] = B.q.y; boxs[B_Q + 2u] = B.q.z; boxs[B_Q + 3u] = B.q.w;
    boxs[B_PQ] = B.pq.x; boxs[B_PQ + 1u] = B.pq.y; boxs[B_PQ + 2u] = B.pq.z; boxs[B_PQ + 3u] = B.pq.w;
    bset3(B_W, B.w);
    boxs[B_HELD] = select(0.0, 1.0, B.held);
    boxs[B_CARRIED] = select(0.0, 1.0, B.carried);
    bset3(B_S, B.s);
    bset3(B_HV, B.hv);
    bset3(B_TAUT, B.taut);
    boxs[B_TAUTF] = select(0.0, 1.0, B.tautf);
    boxs[B_TOUCHING] = f32(B.touching);
    boxs[B_FALL] = B.fall;
}

// rotation of a unit quaternion (x, y, z, w), columns of the row-major matrix of parcel.rs
fn quat_mat(q: vec4<f32>) -> mat3x3<f32> {
    let x = q.x; let y = q.y; let z = q.z; let w = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        vec3<f32>(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
        vec3<f32>(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)),
    );
}

fn center() -> vec3<f32> { return B.p + vec3<f32>(0.0, B.h.y, 0.0); }

fn rotate_by(d: vec3<f32>) {
    let q = B.q;
    var n = vec4<f32>(
        q.x + 0.5 * (d.x * q.w + d.y * q.z - d.z * q.y),
        q.y + 0.5 * (d.y * q.w + d.z * q.x - d.x * q.z),
        q.z + 0.5 * (d.z * q.w + d.x * q.y - d.y * q.x),
        q.w - 0.5 * (d.x * q.x + d.y * q.y + d.z * q.z),
    );
    B.q = n / length(n);
}

// angular response I⁻¹(a × n) (world) and generalized inverse mass, mass 1, solid box
fn response(a: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    let r = quat_mat(B.q);
    let k = cross(a, n);
    let l = transpose(r) * k;
    let h2 = B.h * B.h;
    let jl = vec3<f32>(3.0 * l.x / (h2.y + h2.z), 3.0 * l.y / (h2.x + h2.z), 3.0 * l.z / (h2.x + h2.y));
    let j = r * jl;
    return vec4<f32>(j, 1.0 + dot(k, j));
}

fn push(a: vec3<f32>, n: vec3<f32>, c: f32) -> f32 {
    let jw = response(a, n);
    var lam = c / jw.w;
    let turn = length(jw.xyz) * abs(lam);
    if (turn > MAX_TURN) { lam = lam * MAX_TURN / turn; }
    B.p = B.p + n * lam;
    rotate_by(jw.xyz * lam);
    return lam;
}

// the hand link; returns the link direction in xyz and 1 in w when taut
fn hold_pass(h: f32) -> vec4<f32> {
    let a = quat_mat(B.q) * B.anchor;
    let d = B.s - (center() + a);
    let dist = length(d);
    let over = dist - B.len;
    if (over <= 1e-6) { return vec4<f32>(0.0); }
    let n = d / dist;
    _ = push(a, n, min(over, HAND_SPEED * h));
    return vec4<f32>(n, 1.0);
}

fn floor_pass() -> u32 {
    var touching = 0u;
    for (var c = 0u; c < 8u; c = c + 1u) {
        let l = vec3<f32>(
            select(-B.h.x, B.h.x, (c & 1u) != 0u),
            select(-B.h.y, B.h.y, (c & 2u) != 0u),
            select(-B.h.z, B.h.z, (c & 4u) != 0u),
        );
        var a = quat_mat(B.q) * l;
        let pen = BOX_FLOOR - (B.p.y + B.h.y + a.y);
        if (pen < -0.02) { continue; }
        touching = touching + 1u;
        if (pen <= 0.0) { continue; }
        let lam = push(a, vec3<f32>(0.0, 1.0, 0.0), pen);
        a = quat_mat(B.q) * l;
        let ap = quat_mat(B.pq) * l;
        let sx = B.p.x + a.x - (B.pp.x + ap.x);
        let sz = B.p.z + a.z - (B.pp.z + ap.z);
        let slide = sqrt(sx * sx + sz * sz);
        if (slide > 1e-7) {
            _ = push(a, vec3<f32>(-sx / slide, 0.0, -sz / slide), min(slide, FRICTION * lam));
        }
    }
    return touching;
}

fn predict(h: f32) {
    B.hv = vec3<f32>(0.0);
    if (B.held) {
        let k = min(18.0 * h, 1.0);
        var m = (B.t - B.s) * k;
        let ml = length(m);
        let cap = HAND_SPEED * h;
        if (ml > cap) { m = m * (cap / ml); }
        B.s = B.s + m;
        B.hv = m / h;
    }
    B.v.y = B.v.y - GRAVITY * h;
    let hung = B.held || B.carried;
    B.carried = false;
    let dl = select(1.0, exp(-3.0 * h), hung);
    let da = exp(-select(1.5, 4.0, hung) * h);
    B.v = B.v * dl;
    B.w = B.w * da;
    B.p = B.p + B.v * h;
    rotate_by(B.w * h);
    B.fall = B.v.y;
}

fn constrain(h: f32) {
    B.tautf = false;
    for (var it = 0; it < 2; it = it + 1) {
        if (B.held) {
            let t = hold_pass(h);
            if (t.w > 0.5) { B.taut = t.xyz; B.tautf = true; }
        }
        B.touching = floor_pass();
    }
}

fn finish(h: f32) {
    B.v = (B.p - B.pp) / h;
    let q = B.q; let p = B.pq;
    var d = vec3<f32>(
        q.x * p.w - q.w * p.x - q.y * p.z + q.z * p.y,
        q.y * p.w - q.w * p.y - q.z * p.x + q.x * p.z,
        q.z * p.w - q.w * p.z - q.x * p.y + q.y * p.x,
    );
    if (dot(q, p) < 0.0) { d = -d; }
    B.w = 2.0 * d / h;
    if (B.tautf) {
        // the link is inelastic: the anchor does not move toward the hand faster than the hand
        let a = quat_mat(B.q) * B.anchor;
        let va = B.v + cross(B.w, a);
        let n = B.taut;
        let closing = dot(va - B.hv, n);
        if (closing > 0.0) {
            let jw = response(a, n);
            let lam = closing / jw.w;
            B.v = B.v - n * lam;
            B.w = B.w - jw.xyz * lam;
        }
    }
    if (B.touching > 0u && !B.held) {
        if (B.fall < -45.0 && B.v.y > -1.0) { B.v.y = -B.fall * 0.28; }
        let f = exp(-7.0 * h);
        B.v.x = B.v.x * f;
        B.v.z = B.v.z * f;
        if (B.touching >= 4u && length(B.v) < 2.0 && length(B.w) < 0.2) {
            B.v = vec3<f32>(0.0);
            B.w = vec3<f32>(0.0);
        }
    }
    B.p.x = clamp(B.p.x, -140.0, 140.0);
    B.p.z = clamp(B.p.z, -140.0, 140.0);
}

// start of a step: the parcel moves (gravity, hand, floor), and the grip moves toward the hand
@compute @workgroup_size(1)
fn box_pre() {
    load_box();
    B.pp = B.p;
    B.pq = B.q;
    predict(P.h);
    constrain(P.h);
    store_box();
    let k = u32(boxs[B_K]);
    if (P.holding != 0u) {
        let f = f32(k + 1u) / f32(P.n);
        let fr = vec3<f32>(P.from_x, P.from_y, P.from_z);
        let to = vec3<f32>(P.to_x, P.to_y, P.to_z);
        let tg = fr + (to - fr) * f;
        let now = get3(P.grab);
        let d = tg - now;
        let l = length(d);
        var s = 0.0;
        if (l > 1e-6) { s = min(l, 650.0 * P.h) / l; }
        bset3(B_GRIP, now + d * s);
    }
    boxs[B_K] = f32(k + 1u);
}

// ---------------------------------------------------------------- film (in parallel)

@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= P.n_particles || (info[i] & INFO_PINNED) != 0u) { return; }
    let n = vec3<f32>(normals[i * 3u], normals[i * 3u + 1u], normals[i * 3u + 2u]);
    var x = get3(i);
    var v = x - getp(i);
    // air drag: the film brakes mostly when it moves against the wind
    let vn = dot(v, n) * P.drag_n;
    v = (v - n * vn) * P.keep;
    setp(i, x);
    x = x + v + vec3<f32>(0.0, P.g, 0.0);
    if (P.air > 0.0 && (info[i] & INFO_FLAP) == 0u) { x = x + n * P.air; }
    if (P.wind != 0u) {
        let gust = 0.55 + 0.3 * sin(P.t * 1.1 + x.x * 0.05) + 0.2 * sin(P.t * 2.6 + x.z * 0.08);
        let a = 420.0 * P.h * P.h * gust;
        let fnn = P.wdx * n.x + P.wdz * n.z + 0.25 * n.y;
        x = x + vec3<f32>(n.x * a * fnn + P.wdx * a * 0.12, n.y * a * fnn + a * 0.04, n.z * a * fnn + P.wdz * a * 0.12);
    }
    set3(i, x);
}

// the held patch follows the grip rigidly
@compute @workgroup_size(64)
fn patch_held(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.n_held) { return; }
    let hd = held[id.x];
    let g = vec3<f32>(boxs[B_GRIP], boxs[B_GRIP + 1u], boxs[B_GRIP + 2u]);
    setp(hd.id, get3(hd.id));
    set3(hd.id, vec3<f32>(g.x + hd.ox, max(g.y + hd.oy, 0.015), g.z + hd.oz));
}

// film constraints of one color (no two share a particle)
@compute @workgroup_size(64)
fn solve(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = color.start + id.x;
    if (c >= color.end) { return; }
    let k = cons[c];
    let wa = select(1.0, 0.0, (info[k.a] & INFO_PINNED) != 0u);
    let wb = select(1.0, 0.0, (info[k.b] & INFO_PINNED) != 0u);
    let w = wa + wb;
    if (w == 0.0) { return; }
    let pa = get3(k.a);
    let pb = get3(k.b);
    let d = pb - pa;
    let len = length(d);
    if (len < 1e-7) { return; }
    var cc = len - k.r;
    var al = 0.0;
    if (k.t == C_STRUCT) {
        let rmax = k.r * P.emax;
        if (len > rmax) { cc = len - rmax; al = 0.0; }
        else if (len > k.r) { al = P.a_el; }
        else { al = P.a_cmp; }
    } else {
        al = select(P.a_be, P.a_sh, k.t == C_SHEAR);
    }
    let s = cc / (len * (w + al));
    set3(k.a, pa + d * (s * wa));
    set3(k.b, pb - d * (s * wb));
    let ha = (info[k.a] & INFO_HELD) != 0u;
    let hb = (info[k.b] & INFO_HELD) != 0u;
    if (ha != hb) {
        // the free end moved by ±d·s; the hand feels the opposite
        let f = select(-s * wa, s * wb, ha);
        atomicAdd(&sums[0], fixed_pull(d.x * f));
        atomicAdd(&sums[1], fixed_pull(d.y * f));
        atomicAdd(&sums[2], fixed_pull(d.z * f));
    }
}

// the glued flap: each tip sticks to its anchor
@compute @workgroup_size(64)
fn glue_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.n_glue) { return; }
    let g = glue[id.x];
    let wa = select(1.0, 0.0, (info[g.x] & INFO_PINNED) != 0u);
    let wb = select(1.0, 0.0, (info[g.y] & INFO_PINNED) != 0u);
    let w = wa + wb;
    if (w == 0.0) { return; }
    let pa = get3(g.x);
    let pb = get3(g.y);
    let diff = (pb - pa) / w;
    set3(g.x, pa + diff * wa);
    set3(g.y, pb - diff * wb);
}

// long-range limits from the hand
@compute @workgroup_size(64)
fn tethers(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= P.n_particles) { return; }
    let te = tether[i];
    if (te.l < 0.0 || (info[i] & (INFO_HELD | INFO_PINNED)) != 0u) { return; }
    let x = get3(i);
    let d = x - get3(te.a);
    let dist = length(d);
    let lim = te.l * (1.0 + P.slack);
    if (dist > lim) {
        let k = (dist - lim) / dist;
        set3(i, x - d * k);
        atomicAdd(&sums[0], fixed_pull(d.x * k));
        atomicAdd(&sums[1], fixed_pull(d.y * k));
        atomicAdd(&sums[2], fixed_pull(d.z * k));
    }
}

fn face_normal(face: u32) -> vec3<f32> {
    switch face {
        case 0u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        case 1u: { return vec3<f32>(1.0, 0.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 3u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 4u: { return vec3<f32>(0.0, 0.0, -1.0); }
        default: { return vec3<f32>(0.0, 0.0, 1.0); }
    }
}

fn face_pen(face: u32, l: vec3<f32>, e: vec3<f32>) -> f32 {
    switch face {
        case 0u: { return e.x + l.x; }
        case 1u: { return e.x - l.x; }
        case 2u: { return e.y + l.y; }
        case 3u: { return e.y - l.y; }
        case 4u: { return e.z + l.z; }
        default: { return e.z - l.z; }
    }
}

fn bubble(pen: f32) -> f32 {
    if (pen <= P.soft) { return pen * P.bub_k; }
    return pen - P.soft + P.soft * P.bub_k;
}

// film against the floor and the parcel (pose from the start of the pass)
@compute @workgroup_size(64)
fn collide(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= P.n_particles) { return; }
    let inf = info[i];
    let is_held = (inf & INFO_HELD) != 0u;
    if ((inf & INFO_PINNED) != 0u && !is_held) { return; }
    load_box();
    let k = inf & 3u;
    var x = get3(i);
    var pv = getp(i);
    var gy = 0.015;
    if (k == KIND_TOP) { gy = 0.06; } else if (k == KIND_SEAM) { gy = 0.04; }
    if (x.y < gy) {
        x.y = gy;
        pv = vec3<f32>(x.x - (x.x - pv.x) * P.gf, gy, x.z - (x.z - pv.z) * P.gf);
    }
    var near_hand = is_held;
    if (P.holding != 0u) {
        let te = tether[i];
        near_hand = near_hand || (te.l >= 0.0 && te.l < GRIP_COLLAR);
    }
    if (near_hand) {
        // film pinched between the fingers, and just around them, does not touch the parcel
        set3(i, x);
        setp(i, pv);
        return;
    }
    var m = 0.34;
    if (k == KIND_BOTTOM) { m = 0.22; }
    let e = B.h + vec3<f32>(m);
    let c = center();
    let pc = B.pp + vec3<f32>(0.0, B.h.y, 0.0);
    let r = quat_mat(B.q);
    let rp = quat_mat(B.pq);
    var dl = transpose(r) * (x - c);
    if (abs(dl.x) < e.x && abs(dl.y) < e.y && abs(dl.z) < e.z) {
        // continuous collision: exit through the face the particle came from at the previous step,
        // whichever sheet it belongs to (engine.rs `collide`)
        let rl = transpose(rp) * (pv - pc);
        var face = -1;
        var best_r = 1.0;
        let ox = abs(rl.x) / e.x;
        if (ox >= best_r) { best_r = ox; face = select(1, 0, rl.x < 0.0); }
        let oy = abs(rl.y) / e.y;
        if (oy >= best_r) { best_r = oy; face = select(3, 2, rl.y < 0.0); }
        let oz = abs(rl.z) / e.z;
        if (oz >= best_r) { face = select(5, 4, rl.z < 0.0); }
        if (face < 0) {
            // already inside: the nearest face
            var best = e.x - abs(rl.x);
            face = select(1, 0, rl.x < 0.0);
            if (e.y - abs(rl.y) < best) { best = e.y - abs(rl.y); face = select(3, 2, rl.y < 0.0); }
            if (e.z - abs(rl.z) < best) { face = select(5, 4, rl.z < 0.0); }
        }
        let fc = u32(face);
        let mv = bubble(face_pen(fc, dl, e));
        let nl = face_normal(fc);
        let nw = r * nl;
        // the film taut toward the hand cannot give way away from it: the parcel takes the push
        var wp = 1.0;
        if (P.holding != 0u) {
            let te = tether[i];
            if (te.l >= 0.0) {
                let u = get3(te.a) - x;
                let du = length(u);
                if (du > 1e-6 && du >= te.l * (1.0 + P.slack) - 0.05) {
                    let nu = dot(nw, u) / du;
                    if (nu < 0.0) { wp = 1.0 - nu * nu; }
                }
            }
        }
        let arm = r * clamp(dl, -B.h, B.h);
        let wb = P.ratio * response(arm, nw).w;
        let mvp = mv * wp / (wp + wb);
        let cb = mv - mvp;
        let x0 = x;
        dl = dl + nl * mvp;
        if (wp < 1.0 && tether[i].l > FRICTION_FROM) {
            // Coulomb friction for film pressed by the load (engine.rs `collide`)
            let rel = dl - rl;
            let tg = rel - nl * dot(rel, nl);
            let tl = length(tg);
            if (tl > 1e-9) { dl = dl - tg * min(FILM_FRICTION * mv / tl, 1.0); }
        }
        if (wp < 1.0 && cb > 1e-9) {
            // the parcel's part, pushed in turn in box_post (from where the particle was)
            let slot = atomicAdd(&sums[3], 1);
            if (u32(slot) < P.taut_cap) {
                taut[slot] = Taut(x0.x, x0.y, x0.z, fc, m, cb / mv);
            }
        }
        x = c + r * dl;
        if (fc == 2u || fc == 3u) {
            // friction: the film follows the parcel along its top and bottom faces
            let u = r * vec3<f32>((dl.x - rl.x) * P.cf, dl.y - rl.y, (dl.z - rl.z) * P.cf);
            let was = rp * dl;
            let mo = x - (pc + was);
            pv = x - (mo + u);
        }
    }
    set3(i, x);
    setp(i, pv);
}

// end of a step for the parcel: the taut film pushes it, contact by contact, as far as the film
// bears; the forces on the hand, floor, velocities
@compute @workgroup_size(1)
fn box_post() {
    load_box();
    var hand = bv3(B_HAND);
    let pull = vec3<f32>(
        f32(atomicExchange(&sums[0], 0)),
        f32(atomicExchange(&sums[1], 0)),
        f32(atomicExchange(&sums[2], 0)),
    );
    hand = hand + pull / FIX_PULL * P.fk;
    let count = min(u32(max(atomicExchange(&sums[3], 0), 0)), P.taut_cap);
    var load = vec3<f32>(0.0);
    var overloaded = false;
    for (var t = 0u; t < count; t = t + 1u) {
        let tc = taut[t];
        let l = transpose(quat_mat(B.q)) * (vec3<f32>(tc.x, tc.y, tc.z) - center());
        let e = B.h + vec3<f32>(tc.margin);
        let pen = face_pen(tc.face, l, e);
        if (pen <= 0.0) { continue; }
        var cb = bubble(pen) * tc.share;
        let room = P.budget - length(load);
        if (cb > room) {
            if (cb > 2.0 * max(room, 0.0)) { overloaded = true; }
            cb = max(room, 0.0);
        }
        if (cb <= 1e-9) { continue; }
        let r = quat_mat(B.q);
        let nw = r * face_normal(tc.face);
        let arm = r * clamp(l, -B.h, B.h);
        let lam = push(arm, -nw, cb);
        B.carried = true;
        load = load + nw * lam;
    }
    if (overloaded) { boxs[B_OVER] = boxs[B_OVER] + 1.0; }
    hand = hand + load * (P.mass / (P.h * P.h));
    bset3(B_HAND, hand);
    B.touching = floor_pass();
    finish(P.h);
    store_box();
}
