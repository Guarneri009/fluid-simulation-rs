//! cuFFT 版の FFT 拡散＋投影（cudarc）
//!
//! 処理の流れ（vx, vy は1つのデバイスバッファに連結し、バッチ数2で FFT する）:
//!
//! ```text
//! host vx,vy ─htod─▶ vel[2·N²] ─R2C(batch 2)─▶ hat[2·N·(N/2+1)]
//!   ─diffuse_project カーネル─▶ hat ─C2R(batch 2)─▶ vel ─dtoh─▶ host vx,vy
//! ```
//!
//! cuFFT の 2D R2C 出力は行優先 `[j][m]`（j: y 波数 0..N, m: x 波数 0..=N/2）。
//! CUDA ライブラリ（libcuda / libnvrtc / libcufft）は実行時に動的ロードする。

use std::sync::Arc;

use cudarc::cufft::{CudaFft, sys as cufft_sys};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};

use super::SpectralTables;

/// 波数空間での拡散＋投影カーネル（CPU 版 `apply_mode` と同じ式）
const KERNEL_SRC: &str = r#"
extern "C" __global__ void diffuse_project(
    float2* hat, const float* wave, const float* lap,
    int n, int half, float alpha, float scale)
{
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= half || j >= n) return;

    int idx = j * half + m;
    int plane = n * half;
    float2 ux = hat[idx];
    float2 uy = hat[plane + idx];

    // 拡散: 陰的オイラー (1 + αλ) û_new = û_old
    float damp = scale / (1.0f + alpha * (lap[m] + lap[j]));
    ux.x *= damp; ux.y *= damp;
    uy.x *= damp; uy.y *= damp;

    // 投影: 波数方向（発散成分）を取り除く
    float kx = wave[m];
    float ky = wave[j];
    float k2 = kx * kx + ky * ky;
    if (k2 > 1e-12f) {
        float dot_re = (kx * ux.x + ky * uy.x) / k2;
        float dot_im = (kx * ux.y + ky * uy.y) / k2;
        ux.x -= dot_re * kx; ux.y -= dot_im * kx;
        uy.x -= dot_re * ky; uy.y -= dot_im * ky;
    }

    hat[idx] = ux;
    hat[plane + idx] = uy;
}
"#;

const BLOCK: u32 = 16;

pub(crate) struct CudaSpectral {
    size: usize,
    half: usize,
    stream: Arc<CudaStream>,
    r2c: CudaFft,
    c2r: CudaFft,
    kernel: CudaFunction,
    /// 実空間 vx | vy（2·N²）
    vel: CudaSlice<f32>,
    /// 波数空間 v̂x | v̂y（2·N·half）
    hat: CudaSlice<cufft_sys::float2>,
    wave: CudaSlice<f32>,
    lap: CudaSlice<f32>,
}

impl CudaSpectral {
    pub fn new(size: usize, tables: &SpectralTables) -> Result<Self, String> {
        // dynamic-loading はライブラリが無いと panic するので、先に存在を確認する
        // SAFETY: ライブラリのロード可否を調べるだけ
        unsafe {
            if !cudarc::driver::sys::is_culib_present() {
                return Err("libcuda が見つかりません".into());
            }
            if !cudarc::nvrtc::sys::is_culib_present() {
                return Err("libnvrtc が見つかりません（LD_LIBRARY_PATH を確認）".into());
            }
            if !cudarc::cufft::sys::is_culib_present() {
                return Err("libcufft が見つかりません（LD_LIBRARY_PATH を確認）".into());
            }
        }

        let half = size / 2 + 1;
        let n = size as i32;
        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA context: {e:?}"))?;
        let stream = ctx.default_stream();

        let ptx =
            cudarc::nvrtc::compile_ptx(KERNEL_SRC).map_err(|e| format!("NVRTC compile: {e:?}"))?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("load module: {e:?}"))?;
        let kernel = module
            .load_function("diffuse_project")
            .map_err(|e| format!("load function: {e:?}"))?;

        // inembed / onembed が None なら基本レイアウト（バッチ間は連続配置）
        let dims = [n, n];
        let real_len = n * n;
        let complex_len = n * half as i32;
        let r2c = CudaFft::plan_many(
            &dims,
            None,
            1,
            real_len,
            None,
            1,
            complex_len,
            cufft_sys::cufftType::CUFFT_R2C,
            2,
            stream.clone(),
        )
        .map_err(|e| format!("cuFFT R2C plan: {e:?}"))?;
        let c2r = CudaFft::plan_many(
            &dims,
            None,
            1,
            complex_len,
            None,
            1,
            real_len,
            cufft_sys::cufftType::CUFFT_C2R,
            2,
            stream.clone(),
        )
        .map_err(|e| format!("cuFFT C2R plan: {e:?}"))?;

        let alloc_err = |e| format!("alloc: {e:?}");
        let vel = stream
            .alloc_zeros::<f32>(2 * size * size)
            .map_err(alloc_err)?;
        let hat = stream
            .alloc_zeros::<cufft_sys::float2>(2 * size * half)
            .map_err(alloc_err)?;
        let wave = stream.clone_htod(&tables.wave).map_err(alloc_err)?;
        let lap = stream.clone_htod(&tables.lap).map_err(alloc_err)?;

        Ok(Self {
            size,
            half,
            stream,
            r2c,
            c2r,
            kernel,
            vel,
            hat,
            wave,
            lap,
        })
    }

    pub fn diffuse_and_project(
        &mut self,
        vx: &mut [f32],
        vy: &mut [f32],
        alpha: f32,
    ) -> Result<(), String> {
        let nn = self.size * self.size;
        let drv = |e| format!("CUDA: {e:?}");
        let fft = |e| format!("cuFFT: {e:?}");

        self.stream
            .memcpy_htod(vx, &mut self.vel.slice_mut(0..nn))
            .map_err(drv)?;
        self.stream
            .memcpy_htod(vy, &mut self.vel.slice_mut(nn..2 * nn))
            .map_err(drv)?;

        self.r2c.exec_r2c(&self.vel, &mut self.hat).map_err(fft)?;

        let n = self.size as i32;
        let half = self.half as i32;
        let scale = 1.0 / nn as f32;
        let cfg = LaunchConfig {
            grid_dim: (
                (self.half as u32).div_ceil(BLOCK),
                (self.size as u32).div_ceil(BLOCK),
                1,
            ),
            block_dim: (BLOCK, BLOCK, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch
            .arg(&mut self.hat)
            .arg(&self.wave)
            .arg(&self.lap)
            .arg(&n)
            .arg(&half)
            .arg(&alpha)
            .arg(&scale);
        // SAFETY: 引数の型・個数はカーネルのシグネチャと一致し、範囲外アクセスはカーネル内で弾いている
        unsafe { launch.launch(cfg) }.map_err(drv)?;

        // C2R は入力（hat）を破壊するが、毎回 R2C で上書きするので問題ない
        self.c2r
            .exec_c2r(&mut self.hat, &mut self.vel)
            .map_err(fft)?;

        self.stream
            .memcpy_dtoh(&self.vel.slice(0..nn), vx)
            .map_err(drv)?;
        self.stream
            .memcpy_dtoh(&self.vel.slice(nn..2 * nn), vy)
            .map_err(drv)?;
        self.stream.synchronize().map_err(drv)?;
        Ok(())
    }
}
