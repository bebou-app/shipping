//! WebAssembly binding for the simulation engine (see `engine.rs`).
//! Built with `wasm-pack build --target web` (`npm run build:wasm` script).

pub mod engine;
pub mod gpu;
pub mod hand;
pub mod parcel;

use engine::{Config, Engine};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Sim {
    e: Engine,
}

#[wasm_bindgen]
impl Sim {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        wb: f32,
        lb: f32,
        flap: f32,
        hx: f32,
        hy: f32,
        hz: f32,
        ix: f32,
        iy: f32,
        iz: f32,
        stretch: f32,
        drop: bool,
    ) -> Sim {
        Sim {
            e: Engine::new(Config {
                wb,
                lb,
                flap,
                hx,
                hy,
                hz,
                ix,
                iy,
                iz,
                stretch,
                drop,
                spacing: Config::CPU_SPACING,
                max_points: Config::CPU_MAX_POINTS,
            }),
        }
    }
    #[wasm_bindgen(js_name = particleCount)]
    pub fn particle_count(&self) -> u32 {
        self.e.particle_count() as u32
    }
    pub fn cols(&self) -> u32 {
        self.e.cols() as u32
    }
    pub fn rows(&self) -> u32 {
        self.e.rows() as u32
    }
    #[wasm_bindgen(js_name = flapRows)]
    pub fn flap_rows(&self) -> u32 {
        self.e.flap_rows() as u32
    }
    #[wasm_bindgen(js_name = topIndices)]
    pub fn top_indices(&self) -> Vec<i32> {
        self.e.top_indices().to_vec()
    }
    #[wasm_bindgen(js_name = bottomIndices)]
    pub fn bottom_indices(&self) -> Vec<i32> {
        self.e.bottom_indices().to_vec()
    }
    /// Advances by `real_dt` seconds at `speed`, in fixed steps, at most `max_substeps`. Returns the steps run.
    pub fn advance(&mut self, real_dt: f32, speed: f32, max_substeps: u32, wind: bool, air: f32) -> u32 {
        self.e.advance(real_dt, speed, max_substeps, wind, air)
    }
    #[wasm_bindgen(js_name = setGrab)]
    pub fn set_grab(&mut self, id: u32, x: f32, y: f32, z: f32) {
        self.e.set_grab(id as usize, x, y, z);
    }
    #[wasm_bindgen(js_name = clearGrab)]
    pub fn clear_grab(&mut self) {
        self.e.clear_grab();
    }
    #[wasm_bindgen(js_name = setBoxHeld)]
    #[allow(clippy::too_many_arguments)]
    pub fn set_box_held(&mut self, held: bool, ax: f32, ay: f32, az: f32, x: f32, y: f32, z: f32, len: f32) {
        self.e.set_box_held(held, [ax, ay, az], [x, y, z], len);
    }
    /// Parcel weight in g and film thickness in µm.
    #[wasm_bindgen(js_name = setLoad)]
    pub fn set_load(&mut self, weight_g: f32, film_um: f32) {
        self.e.set_load(weight_g, film_um);
    }
    pub fn shake(&mut self, seed: u32) {
        self.e.shake(seed);
    }
    #[wasm_bindgen(js_name = dropFrom)]
    pub fn drop_from(&mut self, lift: f32) -> bool {
        self.e.drop_from(lift)
    }
    #[wasm_bindgen(js_name = setStretch)]
    pub fn set_stretch(&mut self, f: f32) {
        self.e.set_stretch(f);
    }
    pub fn positions(&self) -> Vec<f32> {
        self.e.positions().to_vec()
    }
    pub fn strain(&self) -> Vec<f32> {
        self.e.strain().to_vec()
    }
    #[wasm_bindgen(js_name = boxState)]
    pub fn box_state(&self) -> Vec<f32> {
        self.e.box_state().to_vec()
    }
    pub fn metrics(&self) -> Vec<f32> {
        self.e.metrics().to_vec()
    }
}

/// The same simulation with its steps on the GPU (WebGPU), at a finer mesh. `create` rejects when
/// WebGPU is not available; the worker then uses `Sim`. `advance` returns a Promise: the frame's
/// results come back from the GPU asynchronously.
#[cfg(target_arch = "wasm32")]
mod gpu_binding {
    use crate::engine::{Config, Engine};
    use crate::gpu::GpuEngine;
    use std::cell::RefCell;
    use std::rc::Rc;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct GpuSim {
        g: Rc<RefCell<GpuEngine>>,
    }

    #[wasm_bindgen]
    impl GpuSim {
        #[allow(clippy::too_many_arguments)]
        pub async fn create(
            wb: f32,
            lb: f32,
            flap: f32,
            hx: f32,
            hy: f32,
            hz: f32,
            ix: f32,
            iy: f32,
            iz: f32,
            stretch: f32,
            drop: bool,
        ) -> Result<GpuSim, JsValue> {
            let e = Engine::new(Config {
                wb,
                lb,
                flap,
                hx,
                hy,
                hz,
                ix,
                iy,
                iz,
                stretch,
                drop,
                spacing: Config::GPU_SPACING,
                max_points: Config::GPU_MAX_POINTS,
            });
            let g = GpuEngine::new(e).await.map_err(|m| JsValue::from_str(&m))?;
            Ok(GpuSim { g: Rc::new(RefCell::new(g)) })
        }
        /// The GPU in use.
        pub fn adapter(&self) -> String {
            self.g.borrow().gpu.adapter.clone()
        }
        #[wasm_bindgen(js_name = particleCount)]
        pub fn particle_count(&self) -> u32 {
            self.g.borrow().e.particle_count() as u32
        }
        pub fn cols(&self) -> u32 {
            self.g.borrow().e.cols() as u32
        }
        pub fn rows(&self) -> u32 {
            self.g.borrow().e.rows() as u32
        }
        #[wasm_bindgen(js_name = flapRows)]
        pub fn flap_rows(&self) -> u32 {
            self.g.borrow().e.flap_rows() as u32
        }
        #[wasm_bindgen(js_name = topIndices)]
        pub fn top_indices(&self) -> Vec<i32> {
            self.g.borrow().e.top_indices().to_vec()
        }
        #[wasm_bindgen(js_name = bottomIndices)]
        pub fn bottom_indices(&self) -> Vec<i32> {
            self.g.borrow().e.bottom_indices().to_vec()
        }
        /// Advances like `Sim.advance`; resolves with the number of steps run.
        pub fn advance(&self, real_dt: f32, speed: f32, max_substeps: u32, wind: bool, air: f32) -> js_sys::Promise {
            let g = self.g.clone();
            let (n, rx) = g.borrow_mut().begin_frame(real_dt, speed, max_substeps, wind, air);
            wasm_bindgen_futures::future_to_promise(async move {
                if let Some(rx) = rx {
                    match rx.await {
                        Ok(Ok(())) => g.borrow_mut().end_frame(n),
                        _ => return Err(JsValue::from_str("reading the GPU results failed")),
                    }
                }
                Ok(JsValue::from(n))
            })
        }
        #[wasm_bindgen(js_name = setGrab)]
        pub fn set_grab(&self, id: u32, x: f32, y: f32, z: f32) {
            self.g.borrow_mut().e.set_grab(id as usize, x, y, z);
        }
        #[wasm_bindgen(js_name = clearGrab)]
        pub fn clear_grab(&self) {
            self.g.borrow_mut().e.clear_grab();
        }
        #[wasm_bindgen(js_name = setBoxHeld)]
        #[allow(clippy::too_many_arguments)]
        pub fn set_box_held(&self, held: bool, ax: f32, ay: f32, az: f32, x: f32, y: f32, z: f32, len: f32) {
            self.g.borrow_mut().e.set_box_held(held, [ax, ay, az], [x, y, z], len);
        }
        #[wasm_bindgen(js_name = setLoad)]
        pub fn set_load(&self, weight_g: f32, film_um: f32) {
            self.g.borrow_mut().e.set_load(weight_g, film_um);
        }
        pub fn shake(&self, seed: u32) {
            self.g.borrow_mut().e.shake(seed);
        }
        #[wasm_bindgen(js_name = dropFrom)]
        pub fn drop_from(&self, lift: f32) -> bool {
            self.g.borrow_mut().e.drop_from(lift)
        }
        #[wasm_bindgen(js_name = setStretch)]
        pub fn set_stretch(&self, f: f32) {
            self.g.borrow_mut().e.set_stretch(f);
        }
        pub fn positions(&self) -> Vec<f32> {
            self.g.borrow().e.positions().to_vec()
        }
        pub fn strain(&self) -> Vec<f32> {
            self.g.borrow().e.strain().to_vec()
        }
        #[wasm_bindgen(js_name = boxState)]
        pub fn box_state(&self) -> Vec<f32> {
            self.g.borrow().e.box_state().to_vec()
        }
        pub fn metrics(&self) -> Vec<f32> {
            self.g.borrow().e.metrics().to_vec()
        }
    }
}
