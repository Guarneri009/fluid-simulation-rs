//! FFT による拡散＋圧力投影（スペクトル法）
//!
//! 周期境界の一様グリッドでは、差分演算子はフーリエ空間で「波数ごとの掛け算」になる。
//! そのため、ヤコビ反復で近似的に解いていた
//!
//! - 拡散:     (I - α∇²) u_new = u_old
//! - 圧力投影: v_new = v - ∇p,  ∇²p = ∇·v
//!
//! を、順FFT → 波数ごとの演算 → 逆FFT で厳密に解ける（反復なし）。
//!
//! ```text
//! vx, vy ──順FFT──▶ v̂(k) ──拡散: v̂ /= (1 + α·λ(k))──▶ 投影: v̂ -= κ (κ·v̂) / |κ|² ──逆FFT──▶ vx, vy
//! ```
//!
//! 離散化はヤコビ版（5点ラプラシアン・中心差分）と揃えるため「修正波数」を使う（セル単位）:
//!
//! - 5点ラプラシアンの固有値: `-λ`、`λ(m, j) = 4 sin²(π m / N) + 4 sin²(π j / N)`
//! - 中心差分の固有値:        `i κ`、`κ(m) = sin(2π m / N)`
//!
//! 中心差分の κ で投影するので、処理後の速度場は中心差分の発散が（丸め誤差を除き）0 になる。
//!
//! バックエンド:
//! - [`cpu`]: realfft / rustfft（全プラットフォーム、WASM 含む）
//! - `cuda`: cuFFT（`cufft` feature 有効時のネイティブのみ。初期化に失敗したら CPU 版へフォールバック）

mod cpu;
#[cfg(all(feature = "cufft", not(target_arch = "wasm32")))]
mod cuda;

use realfft::num_complex::Complex;

/// 波数ごとの係数テーブル（周波数インデックス 0..N で引く。x, y 共通）
pub(crate) struct SpectralTables {
    /// 中心差分の修正波数 κ(j) = sin(2π j / N)
    pub wave: Vec<f32>,
    /// 5点ラプラシアン固有値の1軸分 4 sin²(π j / N)
    pub lap: Vec<f32>,
}

impl SpectralTables {
    pub fn new(size: usize) -> Self {
        let n = size as f64;
        let wave = (0..size)
            .map(|j| {
                // j = 0, N/2 は sin が厳密に 0（中心差分では見えないモード）
                if j == 0 || 2 * j == size {
                    0.0
                } else {
                    (2.0 * std::f64::consts::PI * j as f64 / n).sin() as f32
                }
            })
            .collect();
        let lap = (0..size)
            .map(|j| {
                let s = (std::f64::consts::PI * j as f64 / n).sin();
                (4.0 * s * s) as f32
            })
            .collect();
        Self { wave, lap }
    }
}

/// 1つの波数モードに拡散＋投影を適用する（CUDA カーネル `diffuse_project` と同じ式）
///
/// - `kx`, `ky`: 修正波数 κ
/// - `lap`: 5点ラプラシアン固有値 λ
/// - `alpha`: 拡散係数 ν·dt / h²（ヤコビ版と同じスケール）
/// - `scale`: 逆FFTの正規化 1/N²
#[inline]
pub(crate) fn apply_mode(
    ux: &mut Complex<f32>,
    uy: &mut Complex<f32>,
    kx: f32,
    ky: f32,
    lap: f32,
    alpha: f32,
    scale: f32,
) {
    // 拡散: 陰的オイラー (1 + αλ) û_new = û_old
    let damp = scale / (1.0 + alpha * lap);
    let mut hx = *ux * damp;
    let mut hy = *uy * damp;

    // 投影: 波数方向（縦波＝発散成分）を取り除く
    let k2 = kx * kx + ky * ky;
    if k2 > 1e-12 {
        let dot = (hx * kx + hy * ky) / k2;
        hx -= dot * kx;
        hy -= dot * ky;
    }

    *ux = hx;
    *uy = hy;
}

enum Backend {
    Cpu(cpu::CpuSpectral),
    #[cfg(all(feature = "cufft", not(target_arch = "wasm32")))]
    Cuda(cuda::CudaSpectral),
}

/// FFT による拡散＋圧力投影ソルバー（バックエンド自動選択）
pub struct SpectralSolver {
    size: usize,
    backend: Backend,
}

impl SpectralSolver {
    /// 利用可能なら cuFFT、なければ CPU 版で作成する
    pub fn new(size: usize) -> Self {
        #[cfg(all(feature = "cufft", not(target_arch = "wasm32")))]
        let start = std::time::Instant::now();
        #[cfg(all(feature = "cufft", not(target_arch = "wasm32")))]
        match Self::new_cuda(size) {
            Ok(solver) => {
                log::info!("Spectral solver: cuFFT (初期化 {:?})", start.elapsed());
                return solver;
            }
            Err(e) => log::warn!("cuFFT の初期化に失敗したため CPU FFT を使用します: {e}"),
        }

        log::info!("Spectral solver: CPU FFT (realfft)");
        Self::new_cpu(size)
    }

    /// CPU 版で作成する
    pub fn new_cpu(size: usize) -> Self {
        Self {
            size,
            backend: Backend::Cpu(cpu::CpuSpectral::new(size)),
        }
    }

    /// cuFFT 版で作成する（失敗したらエラー）
    #[cfg(all(feature = "cufft", not(target_arch = "wasm32")))]
    pub fn new_cuda(size: usize) -> Result<Self, String> {
        let backend = cuda::CudaSpectral::new(size, &SpectralTables::new(size))?;
        Ok(Self {
            size,
            backend: Backend::Cuda(backend),
        })
    }

    /// 使用中のバックエンド名
    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            Backend::Cpu(_) => "CPU FFT",
            #[cfg(all(feature = "cufft", not(target_arch = "wasm32")))]
            Backend::Cuda(_) => "cuFFT",
        }
    }

    /// 速度場に拡散と圧力投影を適用する
    ///
    /// `alpha` はヤコビ版と同じ ν·dt / h² スケール（0 なら拡散なし）。
    pub fn diffuse_and_project(&mut self, vx: &mut [f32], vy: &mut [f32], alpha: f32) {
        assert_eq!(vx.len(), self.size * self.size);
        assert_eq!(vy.len(), self.size * self.size);

        match &mut self.backend {
            Backend::Cpu(cpu) => cpu.diffuse_and_project(vx, vy, alpha),
            #[cfg(all(feature = "cufft", not(target_arch = "wasm32")))]
            Backend::Cuda(cuda) => {
                if let Err(e) = cuda.diffuse_and_project(vx, vy, alpha) {
                    log::error!("cuFFT の実行に失敗したため CPU FFT に切り替えます: {e}");
                    let mut cpu = cpu::CpuSpectral::new(self.size);
                    cpu.diffuse_and_project(vx, vy, alpha);
                    self.backend = Backend::Cpu(cpu);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 64;

    /// テスト用の決定的な乱数（-1..1）
    fn pseudo_random(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn idx(x: usize, y: usize) -> usize {
        (y % N) * N + (x % N)
    }

    /// 中心差分の発散（セル単位）の最大絶対値
    fn max_divergence(vx: &[f32], vy: &[f32]) -> f32 {
        let mut max = 0.0f32;
        for y in 0..N {
            for x in 0..N {
                let div = 0.5
                    * (vx[idx(x + 1, y)] - vx[idx(x + N - 1, y)] + vy[idx(x, y + 1)]
                        - vy[idx(x, y + N - 1)]);
                max = max.max(div.abs());
            }
        }
        max
    }

    fn max_abs(v: &[f32]) -> f32 {
        v.iter().fold(0.0f32, |m, &x| m.max(x.abs()))
    }

    /// 流れ関数 ψ から中心差分で発散ゼロの速度場を作る
    fn divergence_free_field(seed: u64) -> (Vec<f32>, Vec<f32>) {
        let psi = pseudo_random(N * N, seed);
        let mut vx = vec![0.0; N * N];
        let mut vy = vec![0.0; N * N];
        for y in 0..N {
            for x in 0..N {
                vx[idx(x, y)] = 0.5 * (psi[idx(x, y + 1)] - psi[idx(x, y + N - 1)]);
                vy[idx(x, y)] = -0.5 * (psi[idx(x + 1, y)] - psi[idx(x + N - 1, y)]);
            }
        }
        (vx, vy)
    }

    pub(super) fn check_projection_removes_divergence(solver: &mut SpectralSolver) {
        let mut vx = pseudo_random(N * N, 1);
        let mut vy = pseudo_random(N * N, 2);
        assert!(max_divergence(&vx, &vy) > 0.1);

        solver.diffuse_and_project(&mut vx, &mut vy, 0.0);

        let div = max_divergence(&vx, &vy);
        assert!(div < 1e-4, "divergence after projection: {div}");
    }

    #[test]
    fn projection_removes_divergence() {
        check_projection_removes_divergence(&mut SpectralSolver::new_cpu(N));
    }

    #[test]
    fn projection_keeps_divergence_free_field() {
        let (vx0, vy0) = divergence_free_field(3);
        let (mut vx, mut vy) = (vx0.clone(), vy0.clone());

        SpectralSolver::new_cpu(N).diffuse_and_project(&mut vx, &mut vy, 0.0);

        for i in 0..N * N {
            assert!((vx[i] - vx0[i]).abs() < 1e-4);
            assert!((vy[i] - vy0[i]).abs() < 1e-4);
        }
    }

    /// 発散ゼロの場では投影は何もしないので、結果は陰的拡散方程式
    /// u_new - α L5(u_new) = u_old を満たすはず（L5: 5点ラプラシアン）
    #[test]
    fn diffusion_solves_implicit_equation() {
        let alpha = 2.5;
        let (vx0, vy0) = divergence_free_field(4);
        let (mut vx, mut vy) = (vx0.clone(), vy0.clone());

        SpectralSolver::new_cpu(N).diffuse_and_project(&mut vx, &mut vy, alpha);

        for (new, old) in [(&vx, &vx0), (&vy, &vy0)] {
            for y in 0..N {
                for x in 0..N {
                    let lap = new[idx(x + 1, y)]
                        + new[idx(x + N - 1, y)]
                        + new[idx(x, y + 1)]
                        + new[idx(x, y + N - 1)]
                        - 4.0 * new[idx(x, y)];
                    let residual = new[idx(x, y)] - alpha * lap - old[idx(x, y)];
                    assert!(residual.abs() < 1e-4, "residual: {residual}");
                }
            }
        }
    }

    /// 勾配場（純粋な発散成分）は投影で消える
    #[test]
    fn projection_removes_gradient_field() {
        let phi = pseudo_random(N * N, 5);
        let mut vx = vec![0.0; N * N];
        let mut vy = vec![0.0; N * N];
        for y in 0..N {
            for x in 0..N {
                vx[idx(x, y)] = 0.5 * (phi[idx(x + 1, y)] - phi[idx(x + N - 1, y)]);
                vy[idx(x, y)] = 0.5 * (phi[idx(x, y + 1)] - phi[idx(x, y + N - 1)]);
            }
        }

        SpectralSolver::new_cpu(N).diffuse_and_project(&mut vx, &mut vy, 0.0);

        assert!(max_abs(&vx) < 1e-4);
        assert!(max_abs(&vy) < 1e-4);
    }

    #[cfg(all(feature = "cufft", not(target_arch = "wasm32")))]
    #[test]
    fn cuda_matches_cpu() {
        let mut cuda = match SpectralSolver::new_cuda(N) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("cuFFT が使えないためスキップ: {e}");
                return;
            }
        };
        check_projection_removes_divergence(&mut cuda);

        let mut cpu = SpectralSolver::new_cpu(N);
        let (mut cx, mut cy) = (pseudo_random(N * N, 6), pseudo_random(N * N, 7));
        let (mut gx, mut gy) = (cx.clone(), cy.clone());
        cpu.diffuse_and_project(&mut cx, &mut cy, 1.5);
        cuda.diffuse_and_project(&mut gx, &mut gy, 1.5);

        for i in 0..N * N {
            assert!(
                (cx[i] - gx[i]).abs() < 1e-4,
                "vx[{i}]: {} vs {}",
                cx[i],
                gx[i]
            );
            assert!(
                (cy[i] - gy[i]).abs() < 1e-4,
                "vy[{i}]: {} vs {}",
                cy[i],
                gy[i]
            );
        }
    }
}
