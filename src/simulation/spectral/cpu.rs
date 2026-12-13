//! CPU 版の FFT 拡散＋投影（realfft / rustfft）
//!
//! 2D 実数FFTは「行ごとの実数FFT → 転置 → 列ごとの複素FFT（一括）」で行う。
//! 波数空間のデータは転置済みレイアウト `[m][j]`（m: x 波数 0..=N/2, j: y 波数 0..N）で保持する。

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use super::{SpectralTables, apply_mode};

pub(crate) struct CpuSpectral {
    size: usize,
    /// N/2 + 1（実数FFTの出力長）
    half: usize,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    col_forward: Arc<dyn Fft<f32>>,
    col_inverse: Arc<dyn Fft<f32>>,
    tables: SpectralTables,
    /// 行FFTの結果 `[y][m]`（N × half）
    rows: Vec<Complex<f32>>,
    /// 波数空間 `[m][j]`（half × N）
    hat_x: Vec<Complex<f32>>,
    hat_y: Vec<Complex<f32>>,
    row_buf: Vec<f32>,
    real_scratch: Vec<Complex<f32>>,
    complex_scratch: Vec<Complex<f32>>,
}

impl CpuSpectral {
    pub fn new(size: usize) -> Self {
        let half = size / 2 + 1;
        let mut real_planner = RealFftPlanner::<f32>::new();
        let r2c = real_planner.plan_fft_forward(size);
        let c2r = real_planner.plan_fft_inverse(size);
        let mut planner = FftPlanner::<f32>::new();
        let col_forward = planner.plan_fft_forward(size);
        let col_inverse = planner.plan_fft_inverse(size);

        let real_scratch_len = r2c.get_scratch_len().max(c2r.get_scratch_len());
        let complex_scratch_len = col_forward
            .get_inplace_scratch_len()
            .max(col_inverse.get_inplace_scratch_len());
        let zero = Complex::new(0.0, 0.0);

        Self {
            size,
            half,
            r2c,
            c2r,
            col_forward,
            col_inverse,
            tables: SpectralTables::new(size),
            rows: vec![zero; size * half],
            hat_x: vec![zero; size * half],
            hat_y: vec![zero; size * half],
            row_buf: vec![0.0; size],
            real_scratch: vec![zero; real_scratch_len],
            complex_scratch: vec![zero; complex_scratch_len],
        }
    }

    pub fn diffuse_and_project(&mut self, vx: &mut [f32], vy: &mut [f32], alpha: f32) {
        let mut hat_x = std::mem::take(&mut self.hat_x);
        let mut hat_y = std::mem::take(&mut self.hat_y);

        self.forward(vx, &mut hat_x);
        self.forward(vy, &mut hat_y);

        let n = self.size;
        let scale = 1.0 / (n * n) as f32;
        let SpectralTables { wave, lap } = &self.tables;
        for m in 0..self.half {
            let row_x = &mut hat_x[m * n..(m + 1) * n];
            let row_y = &mut hat_y[m * n..(m + 1) * n];
            for (j, (ux, uy)) in row_x.iter_mut().zip(row_y.iter_mut()).enumerate() {
                apply_mode(ux, uy, wave[m], wave[j], lap[m] + lap[j], alpha, scale);
            }
        }

        self.inverse(&mut hat_x, vx);
        self.inverse(&mut hat_y, vy);

        self.hat_x = hat_x;
        self.hat_y = hat_y;
    }

    /// 実空間 `[y][x]` → 波数空間 `[m][j]`
    fn forward(&mut self, field: &[f32], hat: &mut [Complex<f32>]) {
        let (n, half) = (self.size, self.half);

        // 行ごとの実数FFT（x 方向）
        for (src, dst) in field.chunks_exact(n).zip(self.rows.chunks_exact_mut(half)) {
            self.row_buf.copy_from_slice(src);
            self.r2c
                .process_with_scratch(&mut self.row_buf, dst, &mut self.real_scratch)
                .expect("r2c: バッファ長が不正");
        }

        // 転置して列ごとの複素FFT（y 方向）を一括実行
        for y in 0..n {
            for m in 0..half {
                hat[m * n + y] = self.rows[y * half + m];
            }
        }
        self.col_forward
            .process_with_scratch(hat, &mut self.complex_scratch);
    }

    /// 波数空間 `[m][j]` → 実空間 `[y][x]`（hat は作業領域として破壊される）
    fn inverse(&mut self, hat: &mut [Complex<f32>], field: &mut [f32]) {
        let (n, half) = (self.size, self.half);

        self.col_inverse
            .process_with_scratch(hat, &mut self.complex_scratch);
        for y in 0..n {
            for m in 0..half {
                self.rows[y * half + m] = hat[m * n + y];
            }
        }

        for (src, dst) in self
            .rows
            .chunks_exact_mut(half)
            .zip(field.chunks_exact_mut(n))
        {
            // 実数信号の DC / ナイキスト成分の虚部は理論上 0。丸め誤差を落として c2r の検査を通す
            src[0].im = 0.0;
            if n.is_multiple_of(2) {
                src[half - 1].im = 0.0;
            }
            self.c2r
                .process_with_scratch(src, dst, &mut self.real_scratch)
                .expect("c2r: バッファ長が不正");
        }
    }
}
