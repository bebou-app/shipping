//! The simulation on the GPU (WebGPU in the browser, Metal/Vulkan natively for the tests).
//!
//! The CPU engine (`engine.rs`) keeps everything that happens once per frame (hand, packing
//! timeline, normals, metrics) and is the reference: each GPU kernel (`kernels.wgsl`) runs one of
//! its per-step functions in parallel, with the same maths and the same fixed-point sums. Per
//! frame: upload the state, run the frame's steps in one compute pass, read the state back.

use crate::engine::{Engine, FrameParams};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("kernels.wgsl");
const WG: u32 = 64;

/// Info bits per particle (kernels.wgsl `INFO_*`).
const INFO_FLAP: u32 = 4;
const INFO_HELD: u32 = 8;
const INFO_PINNED: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    n: u32,
    h: f32,
    holding: u32,
    grab: u32,
    from: [f32; 3],
    to: [f32; 3],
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
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Con {
    a: u32,
    b: u32,
    r: f32,
    t: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Held {
    id: u32,
    off: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Tether {
    l: f32,
    a: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Range {
    start: u32,
    end: u32,
    pad: [u32; 2],
}

struct Pipes {
    box_pre: wgpu::ComputePipeline,
    integrate: wgpu::ComputePipeline,
    patch: wgpu::ComputePipeline,
    solve: wgpu::ComputePipeline,
    glue: wgpu::ComputePipeline,
    tethers: wgpu::ComputePipeline,
    collide: wgpu::ComputePipeline,
    box_post: wgpu::ComputePipeline,
}

struct Groups {
    box_pre: wgpu::BindGroup,
    integrate: wgpu::BindGroup,
    patch: wgpu::BindGroup,
    solve: wgpu::BindGroup,
    glue: wgpu::BindGroup,
    tethers: wgpu::BindGroup,
    collide: wgpu::BindGroup,
    box_post: wgpu::BindGroup,
    colors: Vec<(wgpu::BindGroup, u32)>,
}

/// GPU buffers and pipelines for one engine (its mesh is fixed at creation).
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: Pipes,
    groups: Groups,
    params: wgpu::Buffer,
    pos: wgpu::Buffer,
    prev: wgpu::Buffer,
    normals: wgpu::Buffer,
    info: wgpu::Buffer,
    held: wgpu::Buffer,
    tether: wgpu::Buffer,
    glue: wgpu::Buffer,
    boxs: wgpu::Buffer,
    staging: wgpu::Buffer,
    n: usize,
    /// Adapter name, for the record.
    pub adapter: String,
}

fn storage(device: &wgpu::Device, label: &str, size: usize, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    })
}

fn group(device: &wgpu::Device, pipe: &wgpu::ComputePipeline, entries: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = entries
        .iter()
        .map(|(b, buf)| wgpu::BindGroupEntry { binding: *b, resource: buf.as_entire_binding() })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries })
}

impl Gpu {
    /// Asks for a GPU and builds the buffers for this engine's mesh. Fails without WebGPU / a GPU.
    pub async fn new(e: &Engine) -> Result<Gpu, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })
            .await
            .map_err(|err| format!("no GPU adapter: {err}"))?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor { label: Some("shipping-sim"), ..Default::default() })
            .await
            .map_err(|err| format!("no GPU device: {err}"))?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("kernels"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipes = Pipes {
            box_pre: pipe("box_pre"),
            integrate: pipe("integrate"),
            patch: pipe("patch_held"),
            solve: pipe("solve"),
            glue: pipe("glue_pass"),
            tethers: pipe("tethers"),
            collide: pipe("collide"),
            box_post: pipe("box_post"),
        };

        let n = e.n;
        let cons: Vec<Con> = (0..e.ca.len()).map(|c| Con { a: e.ca[c], b: e.cb[c], r: e.cr[c], t: e.ct[c] as u32 }).collect();
        let none = wgpu::BufferUsages::empty();
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pos = storage(&device, "pos", n * 12, wgpu::BufferUsages::COPY_SRC);
        let prev = storage(&device, "prev", n * 12, wgpu::BufferUsages::COPY_SRC);
        let normals = storage(&device, "normals", n * 12, none);
        let info_b = storage(&device, "info", n * 4, none);
        let cons_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cons"),
            contents: bytemuck::cast_slice(&cons),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let held = storage(&device, "held", n * 16, none);
        let tether = storage(&device, "tether", n * 8, none);
        let glue = storage(&device, "glue", e.flap_tip_count().max(1) * 8, none);
        let boxs = storage(&device, "box", 64 * 4, wgpu::BufferUsages::COPY_SRC);
        let sums = storage(&device, "sums", 16, none);
        let taut = storage(&device, "taut", n * 24, none);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: (n * 24 + 256) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let colors = e
            .color_ranges
            .iter()
            .map(|&(start, end)| {
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("color"),
                    contents: bytemuck::bytes_of(&Range { start, end, pad: [0; 2] }),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipes.solve.get_bind_group_layout(1),
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }],
                });
                (bg, end - start)
            })
            .collect();
        let groups = Groups {
            box_pre: group(&device, &pipes.box_pre, &[(0, &params), (1, &pos), (9, &boxs)]),
            integrate: group(&device, &pipes.integrate, &[(0, &params), (1, &pos), (2, &prev), (3, &normals), (4, &info_b)]),
            patch: group(&device, &pipes.patch, &[(0, &params), (1, &pos), (2, &prev), (6, &held), (9, &boxs)]),
            solve: group(&device, &pipes.solve, &[(0, &params), (1, &pos), (4, &info_b), (5, &cons_b), (10, &sums)]),
            glue: group(&device, &pipes.glue, &[(0, &params), (1, &pos), (4, &info_b), (8, &glue)]),
            tethers: group(&device, &pipes.tethers, &[(0, &params), (1, &pos), (4, &info_b), (7, &tether), (10, &sums)]),
            collide: group(
                &device,
                &pipes.collide,
                &[(0, &params), (1, &pos), (2, &prev), (4, &info_b), (7, &tether), (9, &boxs), (10, &sums), (11, &taut)],
            ),
            box_post: group(&device, &pipes.box_post, &[(0, &params), (9, &boxs), (10, &sums), (11, &taut)]),
            colors,
        };
        Ok(Gpu {
            device,
            queue,
            pipes,
            groups,
            params,
            pos,
            prev,
            normals,
            info: info_b,
            held,
            tether,
            glue,
            boxs,
            staging,
            n,
            adapter: if info.name.is_empty() { "WebGPU".to_string() } else { format!("{} ({:?})", info.name, info.backend) },
        })
    }

    /// Uploads the state, runs the frame's steps and starts reading the state back. The returned
    /// channel fires when the results can be read (`read_back`).
    pub fn submit(&mut self, e: &Engine, p: &FrameParams) -> futures_channel::oneshot::Receiver<Result<(), wgpu::BufferAsyncError>> {
        let n = self.n;
        let q = &self.queue;
        let info: Vec<u32> = (0..n)
            .map(|i| {
                (e.kind[i] as u32)
                    | if e.is_flap[i] != 0 { INFO_FLAP } else { 0 }
                    | if e.is_held[i] { INFO_HELD } else { 0 }
                    | if e.inv[i] == 0.0 { INFO_PINNED } else { 0 }
            })
            .collect();
        let held: Vec<Held> = e.held.iter().map(|&(id, _, off)| Held { id: id as u32, off }).collect();
        let params = Params {
            n: p.n,
            h: p.h,
            holding: p.holding as u32,
            grab: p.grab,
            from: p.from,
            to: p.to,
            slack: p.slack,
            t: p.t,
            wind: p.wind as u32,
            wdx: p.wdx,
            wdz: p.wdz,
            air: p.air,
            keep: p.keep,
            drag_n: p.drag_n,
            g: p.g,
            a_el: p.a_el,
            a_cmp: p.a_cmp,
            a_sh: p.a_sh,
            a_be: p.a_be,
            emax: p.emax,
            fk: p.fk,
            mass: p.mass,
            ratio: p.ratio,
            budget: p.budget,
            soft: p.soft,
            bub_k: p.bub_k,
            gf: p.gf,
            cf: p.cf,
            n_particles: n as u32,
            n_held: held.len() as u32,
            n_glue: e.glue.len() as u32,
            taut_cap: n as u32,
        };
        q.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        q.write_buffer(&self.pos, 0, bytemuck::cast_slice(&e.pos));
        q.write_buffer(&self.prev, 0, bytemuck::cast_slice(&e.prev));
        q.write_buffer(&self.normals, 0, bytemuck::cast_slice(&e.pn));
        q.write_buffer(&self.info, 0, bytemuck::cast_slice(&info));
        if !held.is_empty() {
            q.write_buffer(&self.held, 0, bytemuck::cast_slice(&held));
        }
        if p.holding {
            let tether: Vec<Tether> = e.tether.iter().map(|&(l, a)| Tether { l: if l.is_finite() { l } else { -1.0 }, a }).collect();
            q.write_buffer(&self.tether, 0, bytemuck::cast_slice(&tether));
        }
        if !e.glue.is_empty() {
            let glue: Vec<[u32; 2]> = e.glue.iter().map(|&(a, b)| [a as u32, b as u32]).collect();
            q.write_buffer(&self.glue, 0, bytemuck::cast_slice(&glue));
        }
        q.write_buffer(&self.boxs, 0, bytemuck::cast_slice(&e.bx.to_array()));

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let g = &self.groups;
            let per_particle = (n as u32).div_ceil(WG);
            let run = |pass: &mut wgpu::ComputePass, pipe: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, groups: u32| {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(groups.max(1), 1, 1);
            };
            for _ in 0..p.n {
                run(&mut pass, &self.pipes.box_pre, &g.box_pre, 1);
                run(&mut pass, &self.pipes.integrate, &g.integrate, per_particle);
                if p.holding {
                    run(&mut pass, &self.pipes.patch, &g.patch, (held.len() as u32).div_ceil(WG));
                }
                pass.set_pipeline(&self.pipes.solve);
                pass.set_bind_group(0, &g.solve, &[]);
                for (bg, count) in &g.colors {
                    pass.set_bind_group(1, bg, &[]);
                    pass.dispatch_workgroups(count.div_ceil(WG).max(1), 1, 1);
                }
                if !e.glue.is_empty() {
                    run(&mut pass, &self.pipes.glue, &g.glue, (e.glue.len() as u32).div_ceil(WG));
                }
                if p.holding {
                    run(&mut pass, &self.pipes.tethers, &g.tethers, per_particle);
                }
                run(&mut pass, &self.pipes.collide, &g.collide, per_particle);
                run(&mut pass, &self.pipes.box_post, &g.box_post, 1);
            }
        }
        let bytes = (n * 12) as u64;
        enc.copy_buffer_to_buffer(&self.pos, 0, &self.staging, 0, bytes);
        enc.copy_buffer_to_buffer(&self.prev, 0, &self.staging, bytes, bytes);
        enc.copy_buffer_to_buffer(&self.boxs, 0, &self.staging, 2 * bytes, 256);
        self.queue.submit([enc.finish()]);
        let (tx, rx) = futures_channel::oneshot::channel();
        self.staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        rx
    }

    /// Native only: waits for the GPU (in the browser, mapping completes on its own).
    pub fn wait(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Copies the frame's results into the engine (after the channel from `submit` fired).
    pub fn read_back(&self, e: &mut Engine) {
        {
            let view = self.staging.get_mapped_range(..).expect("staging buffer not mapped");
            let data: &[f32] = bytemuck::cast_slice(&view);
            let m = self.n * 3;
            e.pos.copy_from_slice(&data[..m]);
            e.prev.copy_from_slice(&data[m..2 * m]);
            let b = &data[2 * m..2 * m + 64];
            e.bx.from_array(b);
            e.hand_acc = [b[48], b[49], b[50]];
            e.overloaded_steps = b[51] as u32;
        }
        self.staging.unmap();
    }
}

/// The engine with its steps on the GPU.
pub struct GpuEngine {
    pub e: Engine,
    pub gpu: Gpu,
}

impl GpuEngine {
    pub async fn new(e: Engine) -> Result<GpuEngine, String> {
        let gpu = Gpu::new(&e).await?;
        Ok(GpuEngine { e, gpu })
    }

    /// Starts a frame: returns the number of steps and, when there are any, the channel to await
    /// before `end_frame`.
    pub fn begin_frame(
        &mut self,
        real_dt: f32,
        speed: f32,
        max_substeps: u32,
        wind: bool,
        air: f32,
    ) -> (u32, Option<futures_channel::oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>>) {
        let n = self.e.take_steps(real_dt, speed, max_substeps);
        if n == 0 {
            return (0, None);
        }
        let p = self.e.frame_begin(n, wind, air);
        (n, Some(self.gpu.submit(&self.e, &p)))
    }

    pub fn end_frame(&mut self, n: u32) {
        self.gpu.read_back(&mut self.e);
        self.e.frame_end(n);
    }

    /// Native: one whole frame, blocking.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn advance_blocking(&mut self, real_dt: f32, speed: f32, max_substeps: u32, wind: bool, air: f32) -> u32 {
        let (n, rx) = self.begin_frame(real_dt, speed, max_substeps, wind, air);
        if let Some(mut rx) = rx {
            self.gpu.wait();
            let r = rx.try_recv().expect("map callback did not run").expect("map cancelled");
            r.expect("map failed");
            self.end_frame(n);
        }
        n
    }
}

// the uniform and storage layouts must match kernels.wgsl
const _: () = assert!(std::mem::size_of::<Params>() == 144);
const _: () = assert!(std::mem::size_of::<Con>() == 16);
const _: () = assert!(std::mem::size_of::<Held>() == 16);
const _: () = assert!(std::mem::size_of::<Tether>() == 8);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Config, BOX_FLOOR};

    fn cfg(drop: bool) -> Config {
        Config {
            wb: 40.0,
            lb: 52.5,
            flap: 4.0,
            hx: 15.15,
            hy: 3.9,
            hz: 15.15,
            ix: 15.03,
            iy: 3.78,
            iz: 15.03,
            stretch: 0.08,
            drop,
            spacing: Config::CPU_SPACING,
            max_points: Config::CPU_MAX_POINTS,
        }
    }

    /// The GPU engine, or None (and a note) on a machine without a GPU, like CI runners.
    fn gpu(c: Config) -> Option<GpuEngine> {
        match pollster::block_on(GpuEngine::new(Engine::new(c))) {
            Ok(g) => {
                eprintln!("GPU: {}", g.gpu.adapter);
                Some(g)
            }
            Err(msg) => {
                eprintln!("GPU tests skipped: {msg}");
                None
            }
        }
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn gpu_follows_the_cpu_engine() {
        let Some(mut g) = gpu(cfg(true)) else { return };
        let mut c = Engine::new(cfg(true));
        // the same maths: the first frames agree to a few hundredths of a millimetre
        for _ in 0..3 {
            c.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
            g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
        }
        assert!(max_diff(&c.pos, &g.e.pos) < 0.01, "diverged at once: {}", max_diff(&c.pos, &g.e.pos));
        // then the drop's impact makes the wrinkles chaotic (a 1e-5 cm nudge does as much on the
        // CPU, see print_cpu_chaos): compare what is physical
        for _ in 0..357 {
            c.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
            g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
        }
        assert!((c.bx.y - g.e.bx.y).abs() < 0.01, "parcel at {} vs {}", c.bx.y, g.e.bx.y);
        let (gc, gg) = (c.metrics()[1], g.e.metrics()[1]);
        assert!((gc - gg).abs() < 0.008, "girth {gc} vs {gg}");
        assert!(g.e.frame_rms() < 0.003, "the GPU film still moves: {}", g.e.frame_rms());
    }

    /// Packs, grabs the middle of a side seam, pulls up and out for 4 s on the GPU.
    fn gpu_pull(load: f32) -> Option<GpuEngine> {
        let mut g = gpu(cfg(false))?;
        g.e.set_load(load, 60.0);
        for _ in 0..240 {
            g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
        }
        let id = g.e.top_indices()[(g.e.rows() / 2) * g.e.cols()] as usize;
        let p = g.e.positions().to_vec();
        for _ in 0..240 {
            g.e.set_grab(id, p[id * 3] - 10.0, p[id * 3 + 1] + 40.0, p[id * 3 + 2]);
            g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
        }
        Some(g)
    }

    #[test]
    fn gpu_film_carries_a_light_parcel() {
        let Some(g) = gpu_pull(1200.0) else { return };
        let m = g.e.metrics();
        assert!(m[8] > 8.0 && m[8] < 25.0, "hand force {} N", m[8]);
        assert_eq!(m[7], 0.0, "rupture warning");
        assert!(g.e.bx.y > BOX_FLOOR + 10.0, "parcel at {}", g.e.bx.y);
        assert!(g.e.bx.r[4] < 0.9, "parcel still flat");
    }

    #[test]
    fn gpu_film_gives_way_under_a_heavy_parcel() {
        let Some(g) = gpu_pull(20000.0) else { return };
        let m = g.e.metrics();
        assert!((g.e.bx.y - BOX_FLOOR).abs() < 0.5, "parcel at {}", g.e.bx.y);
        assert_eq!(m[7], 1.0, "no rupture warning");
    }

    /// As engine.rs `upside_down_the_parcel_leaves_the_film_in_place`: the film leaves the parcel
    /// through the face it came from, whichever sheet it belongs to.
    #[test]
    fn gpu_upside_down_the_parcel_leaves_the_film_in_place() {
        let Some(mut g) = gpu(cfg(false)) else { return };
        for _ in 0..240 {
            g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
        }
        g.e.bx.turn_over();
        let before = g.e.pos.clone();
        for _ in 0..30 {
            g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
        }
        assert!(max_diff(&before, &g.e.pos) < 0.5, "the film moved {} cm", max_diff(&before, &g.e.pos));
    }

    /// Compute per frame, CPU vs GPU, at finer and finer meshes:
    /// `cargo test --release bench_gpu -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_gpu() {
        for spacing in [0.95f32, 0.6, 0.45, 0.33] {
            let c = Config { spacing, max_points: 1e6, ..cfg(false) };
            let mut cpu = Engine::new(c);
            let Some(mut g) = gpu(c) else { return };
            for _ in 0..30 {
                cpu.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
                g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
            }
            let frames = 60;
            let t0 = std::time::Instant::now();
            for _ in 0..frames {
                cpu.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
            }
            let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
            let t0 = std::time::Instant::now();
            for _ in 0..frames {
                g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
            }
            let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
            println!(
                "spacing {spacing} cm: {} particles, {} constraints in {} colors: CPU {cpu_ms:.1} ms, GPU {gpu_ms:.1} ms per frame (16 steps)",
                cpu.n,
                cpu.ca.len(),
                cpu.color_ranges.len()
            );
        }
    }

    /// The physics at a finer mesh, on the GPU: `cargo test --release print_fine -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn print_fine() {
        for spacing in [0.95f32, 0.6, 0.45] {
            let fine = |drop: bool, wb: f32, lb: f32| Config { spacing, max_points: 1e6, wb, lb, ..cfg(drop) };
            // packing and settling, comfortable and tight bags
            for (wb, lb) in [(40.0f32, 52.5f32), (35.0, 45.0)] {
                let Some(mut g) = pollster::block_on(GpuEngine::new(Engine::new(fine(true, wb, lb)))).ok() else { return };
                for _ in 0..720 {
                    g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
                }
                let m = g.e.metrics();
                println!("spacing {spacing}: bag {wb}x{lb}: girth {:.4} peak {:.4} frameRms {:.5} ready {}", m[1], m[2], m[4], m[3]);
            }
            // carrying
            for load in [1200.0f32, 20000.0] {
                let Some(mut g) = pollster::block_on(GpuEngine::new(Engine::new(fine(false, 40.0, 52.5)))).ok() else { return };
                g.e.set_load(load, 60.0);
                for _ in 0..240 {
                    g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
                }
                let id = g.e.top_indices()[(g.e.rows() / 2) * g.e.cols()] as usize;
                let p = g.e.positions().to_vec();
                let (mut worst, mut sum, mut over) = (0.0f32, 0.0f32, 0);
                for f in 0..240 {
                    g.e.set_grab(id, p[id * 3] - 10.0, p[id * 3 + 1] + 40.0, p[id * 3 + 2]);
                    g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
                    let s = g.e.metrics()[6];
                    if f > 30 {
                        worst = worst.max(s);
                        sum += s;
                        over += (s > 0.5) as u32;
                    }
                }
                let m = g.e.metrics();
                println!(
                    "spacing {spacing}: carry {load} g: parcel y {:.2} up {:.2} hand {:.1} N torn {} grip worst {:.2} mean {:.2} frames>0.5 {over}",
                    g.e.bx.y, g.e.bx.r[4], m[8], m[7], worst, sum / 209.0
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn print_gpu_vs_cpu() {
        let Some(mut g) = gpu(cfg(true)) else { return };
        let mut c = Engine::new(cfg(true));
        for f in 0..360 {
            c.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
            g.advance_blocking(1.0 / 60.0, 1.0, 64, false, 0.0);
            if f % 30 == 0 || f < 3 {
                println!(
                    "f{f} pos diff {:.5} box y cpu {:.4} gpu {:.4} girth cpu {:.4} gpu {:.4}",
                    max_diff(&c.pos, &g.e.pos),
                    c.bx.y,
                    g.e.bx.y,
                    c.metrics()[1],
                    g.e.metrics()[1]
                );
            }
        }
        let _ = BOX_FLOOR;
    }

    /// How chaotic the film is: the CPU engine against itself with one particle nudged by 1e-5 cm.
    #[test]
    #[ignore]
    fn print_cpu_chaos() {
        let mut a = Engine::new(cfg(true));
        let mut b = Engine::new(cfg(true));
        b.pos[300] += 1e-5;
        for f in 0..360 {
            a.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
            b.advance(1.0 / 60.0, 1.0, 64, false, 0.0);
            if f % 30 == 0 || f < 3 {
                println!("f{f} pos diff {:.5} girth {:.4} vs {:.4}", max_diff(&a.pos, &b.pos), a.metrics()[1], b.metrics()[1]);
            }
        }
    }

    trait Run {
        fn e(&mut self) -> &mut Engine;
        fn go(&mut self, dt: f32, speed: f32) -> u32;
    }
    impl Run for Engine {
        fn e(&mut self) -> &mut Engine {
            self
        }
        fn go(&mut self, dt: f32, speed: f32) -> u32 {
            self.advance(dt, speed, 64, false, 0.0)
        }
    }
    impl Run for GpuEngine {
        fn e(&mut self) -> &mut Engine {
            &mut self.e
        }
        fn go(&mut self, dt: f32, speed: f32) -> u32 {
            self.advance_blocking(dt, speed, 64, false, 0.0)
        }
    }

    /// Carrying a 1.2 kg parcel by the seam for 5 s of simulated time: per frame, the largest film
    /// acceleration (cm per (1/60 s)², free fall is 0.27) and the largest second difference of
    /// positions (cm, what the eye sees per displayed frame), with the worst particle's details.
    fn carry_jumps(r: &mut dyn Run, hz: f32, speed: f32, dx: f32, label: &str) {
        for _ in 0..240 {
            r.go(1.0 / 60.0, 1.0);
        }
        let e = r.e();
        e.set_load(1200.0, 60.0);
        let id = e.top_indices()[(e.rows() / 2) * e.cols()] as usize;
        let p = e.positions().to_vec();
        let frames = (5.0 * hz / speed) as usize;
        let (mut hist, mut dts): (Vec<Vec<f32>>, Vec<f32>) = (vec![], vec![]);
        let mut poses = vec![];
        let (mut acc, mut sec) = (vec![], vec![]);
        let mut evs: Vec<(f32, f32, usize, String)> = vec![];
        for f in 0..frames {
            r.e().set_grab(id, p[id * 3] + dx, p[id * 3 + 1] + 40.0, p[id * 3 + 2]);
            let n = r.go(1.0 / hz, speed);
            if n == 0 {
                continue;
            }
            let e = r.e();
            hist.push(e.positions().to_vec());
            poses.push(e.bx);
            dts.push(n as f32 * e.step);
            let k = hist.len();
            if k < 3 {
                continue;
            }
            let (t1, t2) = (dts[k - 2], dts[k - 1]);
            let s = 2.0 / (t1 + t2) / 3600.0;
            let (x0, x1, x2) = (&hist[k - 3], &hist[k - 2], &hist[k - 1]);
            let (mut wa, mut ws, mut wi) = (0.0f32, 0.0f32, 0usize);
            for i in 0..e.n {
                if e.is_held[i] || e.inv[i] == 0.0 {
                    continue;
                }
                let o = i * 3;
                let (mut a2, mut s2) = (0.0f32, 0.0f32);
                for d in 0..3 {
                    let a = s * ((x2[o + d] - x1[o + d]) / t2 - (x1[o + d] - x0[o + d]) / t1);
                    let q = (x2[o + d] - x1[o + d]) - (x1[o + d] - x0[o + d]);
                    a2 += a * a;
                    s2 += q * q;
                }
                if a2 > wa {
                    wa = a2;
                    wi = i;
                }
                ws = ws.max(s2);
            }
            let (wa, ws) = (wa.sqrt(), ws.sqrt());
            acc.push(wa);
            sec.push(ws);
            let o = wi * 3;
            let d1 = [x1[o] - x0[o], x1[o + 1] - x0[o + 1], x1[o + 2] - x0[o + 2]];
            let d2 = [x2[o] - x1[o], x2[o + 1] - x1[o + 1], x2[o + 2] - x1[o + 2]];
            let l = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let cos = (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / (l(d1) * l(d2)).max(1e-9);
            let teth = e.tether.get(wi).map(|t| t.0).unwrap_or(f32::NAN);
            let lc = |b: &crate::parcel::Parcel, x: &[f32]| {
                let v = b.to_local([x[o], x[o + 1], x[o + 2]]);
                format!("[{:.1} {:.1} {:.1}]", v[0], v[1], v[2])
            };
            // the worst particle's longest link at the middle frame, as a stretch ratio
            let mut worst_link = 0.0f32;
            for c in 0..e.ca.len() {
                let (a, b) = (e.ca[c] as usize, e.cb[c] as usize);
                if a == wi || b == wi {
                    let d = l([x1[a * 3] - x1[b * 3], x1[a * 3 + 1] - x1[b * 3 + 1], x1[a * 3 + 2] - x1[b * 3 + 2]]);
                    worst_link = worst_link.max(d / e.cr[c]);
                }
            }
            evs.push((
                wa,
                ws,
                f,
                format!(
                    "i{wi} kind{} flap{} {teth:.1} cm from the hand | in the parcel frame {} -> {} -> {} | moved {:.3} then {:.3} cm (cos {cos:.2}) | longest link x{worst_link:.2} | steps {n} overloaded {} torn {}",
                    e.kind[wi],
                    e.is_flap[wi],
                    lc(&poses[k - 3], x0),
                    lc(&poses[k - 2], x1),
                    lc(&poses[k - 1], x2),
                    l(d1),
                    l(d2),
                    e.overloaded_steps,
                    e.metrics()[7]
                ),
            ));
        }
        let pct = |v: &[f32], q: f32| {
            let mut s = v.to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[((s.len() - 1) as f32 * q) as usize]
        };
        println!(
            "{label}: accel p50 {:.2} p99 {:.2} max {:.2} | second difference p50 {:.3} p99 {:.3} max {:.3} cm",
            pct(&acc, 0.5),
            pct(&acc, 0.99),
            pct(&acc, 1.0),
            pct(&sec, 0.5),
            pct(&sec, 0.99),
            pct(&sec, 1.0)
        );
        evs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (a, s, f, d) in evs.iter().take(6) {
            println!("    f{f} accel {a:.1} sec {s:.3}: {d}");
        }
    }

    /// Film jumps while carrying, at 60 and 120 Hz, at the browser's mesh:
    /// `cargo test --release diag_carry_hz -- --ignored --nocapture`. `DIAG=gpu,cpu,coarse` picks
    /// the engines (the GPU alone by default; coarse is the CPU at its own mesh).
    #[test]
    #[ignore]
    fn diag_carry_hz() {
        let fine = Config { spacing: Config::GPU_SPACING, max_points: Config::GPU_MAX_POINTS, ..cfg(false) };
        let which = std::env::var("DIAG").unwrap_or_default();
        for (hz, speed) in [(60.0f32, 1.0f32), (120.0, 1.0), (120.0, 0.4)] {
            for dx in [-10.0f32, -9.0] {
                if which.contains("gpu") || which.is_empty() {
                    let Some(mut g) = gpu(fine) else { return };
                    carry_jumps(&mut g, hz, speed, dx, &format!("GPU 0.5 cm {hz} Hz speed {speed} dx {dx}"));
                }
                if which.contains("cpu") {
                    let mut c = Engine::new(fine);
                    carry_jumps(&mut c, hz, speed, dx, &format!("CPU 0.5 cm {hz} Hz speed {speed} dx {dx}"));
                }
                if which.contains("coarse") {
                    let mut c = Engine::new(cfg(false));
                    carry_jumps(&mut c, hz, speed, dx, &format!("CPU 0.95 cm {hz} Hz speed {speed} dx {dx}"));
                }
            }
        }
    }

    /// Film through the parcel while the hand drags the bag: per scenario, the most film points
    /// inside at once (held, within the collar, free), and the most film links whose middle is
    /// inside (the drawn film cuts through the parcel there: links stretched across an edge), with
    /// the deepest, in cm. GPU by default, `DIAG=cpu` for the CPU engine:
    /// `cargo test --release diag_hand_inside -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn diag_hand_inside() {
        let fine = Config { spacing: Config::GPU_SPACING, max_points: Config::GPU_MAX_POINTS, ..cfg(false) };
        // (name, grab on top: row fraction, column fraction, hand offset per second)
        let cases: [(&str, f32, f32, [f32; 3]); 5] = [
            ("top center, drag sideways", 0.5, 0.5, [30.0, 0.0, 0.0]),
            ("top center, lift", 0.5, 0.5, [0.0, 25.0, 0.0]),
            ("top center, lift and swing", 0.5, 0.5, [20.0, 20.0, 10.0]),
            ("top near an edge, lift", 0.5, 0.2, [0.0, 25.0, 0.0]),
            ("side seam, lift", 0.5, 0.0, [-5.0, 20.0, 0.0]),
        ];
        for (name, rf, cf, v) in cases {
            let mut g: Box<dyn Run> = if std::env::var("DIAG").map_or(false, |v| v.contains("cpu")) {
                Box::new(Engine::new(fine))
            } else {
                let Some(g) = gpu(fine) else { return };
                Box::new(g)
            };
            for _ in 0..240 {
                g.go(1.0 / 60.0, 1.0);
            }
            g.e().set_load(1200.0, 60.0);
            let (rows, cols) = (g.e().rows(), g.e().cols());
            let id = g.e().top_indices()[((rows as f32 * rf) as usize) * cols + ((cols - 1) as f32 * cf) as usize] as usize;
            let p = g.e().positions().to_vec();
            let (mut most, mut deep) = ([0usize; 3], [0.0f32; 3]);
            let (mut links, mut links_deep) = ((0usize, 0usize, 0usize), 0.0f32);
            for f in 0..240 {
                let t = (f as f32 / 60.0).min(2.0);
                g.e().set_grab(id, p[id * 3] + v[0] * t, p[id * 3 + 1] + v[1] * t, p[id * 3 + 2] + v[2] * t);
                g.go(1.0 / 60.0, 1.0);
                let e = g.e();
                let mut cnt = [0usize; 3];
                for i in 0..e.n {
                    let l = e.bx.to_local([e.pos[i * 3], e.pos[i * 3 + 1], e.pos[i * 3 + 2]]);
                    let d = (e.bx.hx - l[0].abs()).min(e.bx.hy - l[1].abs()).min(e.bx.hz - l[2].abs());
                    if d > 0.05 {
                        let c = if e.is_held[i] { 0 } else if e.tether.get(i).map_or(false, |t| t.0 < crate::engine::GRIP_COLLAR) { 1 } else { 2 };
                        cnt[c] += 1;
                        deep[c] = deep[c].max(d);
                    }
                }
                for c in 0..3 {
                    most[c] = most[c].max(cnt[c]);
                }
                // links whose middle is inside the parcel: the drawn film cuts through it there
                let (mut lk, mut ld, mut held_end) = (0usize, 0.0f32, 0usize);
                for c in 0..e.ca.len() {
                    let (a, b) = (e.ca[c] as usize * 3, e.cb[c] as usize * 3);
                    let m = [(e.pos[a] + e.pos[b]) / 2.0, (e.pos[a + 1] + e.pos[b + 1]) / 2.0, (e.pos[a + 2] + e.pos[b + 2]) / 2.0];
                    let l = e.bx.to_local(m);
                    let d = (e.bx.hx - l[0].abs()).min(e.bx.hy - l[1].abs()).min(e.bx.hz - l[2].abs());
                    if d > 0.1 {
                        lk += 1;
                        ld = ld.max(d);
                        held_end += (e.is_held[a / 3] || e.is_held[b / 3]) as usize;
                    }
                }
                if lk > links.0 {
                    links = (lk, held_end, f);
                }
                links_deep = links_deep.max(ld);
            }
            println!("{name:<28} inside at once: held {} collar {} free {} | deepest held {:.2} collar {:.2} free {:.2} cm | links cutting through: {} at once ({} touch the hand, frame {}), deepest {:.2} cm | parcel y {:.1}", most[0], most[1], most[2], deep[0], deep[1], deep[2], links.0, links.1, links.2, links_deep, g.e().bx.y);
        }
    }
}


