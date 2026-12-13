//! 流体シミュレーションモジュール（パーティクル更新はセミラグランジアン方式）

pub mod particles;
pub mod solver;
pub mod spectral;
mod velocity_field;

pub use particles::{ParticleVertex, Particles};
pub use solver::{FluidSolver, SolveMethod};
pub use velocity_field::VelocityField;

/// シミュレーションのグリッドサイズ（速度場）
pub const GRID_SIZE: usize = 256;

/// パーティクルのグリッドサイズ（描画用）
pub const PARTICLE_GRID_SIZE: usize = 256;
