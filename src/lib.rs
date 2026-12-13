//! Fluid Simulation - wgpuを使った流体シミュレーション

mod platform;
mod simulation;
mod state;

pub use platform::run;

#[cfg(target_arch = "wasm32")]
pub use platform::wasm_main;
