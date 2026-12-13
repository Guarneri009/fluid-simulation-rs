//! 流体ソルバー（参考実装）
//!
//! このモジュールは速度場を更新するソルバーの参考実装です。
//! 現在は外力を自動付与せず、入力イベントで力を加えます。

use super::GRID_SIZE;
use super::spectral::SpectralSolver;
use super::velocity_field::VelocityField;

/// 拡散・圧力投影の解法
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveMethod {
    /// ヤコビ反復（参考実装。反復回数が少なく収束しきらない）
    Jacobi,
    /// FFT（スペクトル法）で厳密に解く。`cufft` feature 有効時は cuFFT を優先
    Fft,
}

/// 流体ソルバー
pub struct FluidSolver {
    /// 粘性係数
    pub viscosity: f32,
    /// 拡散・圧力投影の解法
    pub method: SolveMethod,
    spectral: SpectralSolver,
}

impl FluidSolver {
    /// 新しいソルバーを作成（FFT 法。バックエンドは自動選択）
    pub fn new() -> Self {
        Self::with_spectral(SpectralSolver::new(GRID_SIZE))
    }

    /// FFT バックエンドを指定してソルバーを作成
    pub fn with_spectral(spectral: SpectralSolver) -> Self {
        Self {
            viscosity: 0.0025,
            method: SolveMethod::Fft,
            spectral,
        }
    }

    /// 使用中の FFT バックエンド名
    pub fn spectral_backend_name(&self) -> &'static str {
        self.spectral.backend_name()
    }

    /// 速度場を1ステップ更新
    ///
    /// 流体シミュレーションの各ステップを順番に実行する:
    /// 1. 外力の適用
    /// 2. 移流（セミラグランジアン）
    /// 3. 拡散（粘性）
    /// 4. 圧力投影（非圧縮性の保証）
    ///
    /// `method` が [`SolveMethod::Fft`] の場合、3 と 4 はフーリエ空間でまとめて解く。
    pub fn step(&mut self, velocity_field: &mut VelocityField, dt: f32) {
        // Step 1: 外力の適用（重力など）
        self.apply_forces(velocity_field, dt);

        // Step 2: 移流（速度場の自己移流）
        self.advect(velocity_field, dt);

        match self.method {
            SolveMethod::Jacobi => {
                // Step 3: 拡散（粘性による速度の拡がり）
                self.diffuse(velocity_field, dt);

                // Step 4: 圧力投影（∇·v = 0 を保証）
                self.project(velocity_field);
            }
            SolveMethod::Fft => {
                // Step 3 + 4: FFT で拡散と圧力投影を一度に解く
                let alpha = self.diffusion_alpha(velocity_field.size, dt);
                self.spectral.diffuse_and_project(
                    &mut velocity_field.vx,
                    &mut velocity_field.vy,
                    alpha,
                );
            }
        }
    }

    /// 拡散係数 α = ν·dt / (h² · 4π²)（ヤコビ版・FFT 版で共通）
    fn diffusion_alpha(&self, size: usize, dt: f32) -> f32 {
        if self.viscosity <= 0.0 {
            return 0.0;
        }
        let cell_size = 1.0 / size as f32;
        self.viscosity * dt
            / (cell_size * cell_size * 4.0 * std::f32::consts::PI * std::f32::consts::PI)
    }

    /// Step 1: 外力を速度場に適用する
    ///
    /// マウスによる外力は add_mouse_force() で直接速度場に書き込んでいる。
    /// ここでは重力など毎フレームかかる力を実装する。
    fn apply_forces(&self, _velocity_field: &mut VelocityField, _dt: f32) {
        // スタブ: 将来ここに重力などの外力を実装
    }

    /// Step 2: セミラグランジアンで速度場を自己移流
    ///
    /// 1. グリッドセルの速度を直接読む（補間なし）
    /// 2. 速度（正規化座標）に size を掛けてグリッド座標の移動量に変換し、逆トレース
    /// 3. トレース先でバイリニア補間サンプル
    fn advect(&self, velocity_field: &mut VelocityField, dt: f32) {
        let size = velocity_field.size;
        let total = size * size;
        let fsize = size as f32;

        let old_vx = velocity_field.vx.clone();
        let old_vy = velocity_field.vy.clone();

        let mut new_vx = vec![0.0f32; total];
        let mut new_vy = vec![0.0f32; total];

        for y in 0..size {
            for x in 0..size {
                let idx = y * size + x;

                // グリッドセルの速度を直接読む
                let vel_x = old_vx[idx];
                let vel_y = old_vy[idx];

                // 速度（正規化座標）に size を掛けてグリッド座標の移動量に変換し、逆トレース
                let px = x as f32 - dt * vel_x * fsize;
                let py = y as f32 - dt * vel_y * fsize;

                // トレース先でバイリニア補間サンプル（周期境界）
                let (nvx, nvy) = VelocityField::sample_grid(&old_vx, &old_vy, px, py, size);
                new_vx[idx] = nvx;
                new_vy[idx] = nvy;
            }
        }

        velocity_field.vx = new_vx;
        velocity_field.vy = new_vy;
    }

    /// 前進オイラー法で速度場を自己移流（不安定になりやすい）
    #[allow(dead_code)]
    fn advect_forward_euler(&self, velocity_field: &mut VelocityField, dt: f32) {
        let size = velocity_field.size as isize;
        let total = (size * size) as usize;
        let dx = 1.0 / size as f32;

        let old_vx = velocity_field.vx.clone();
        let old_vy = velocity_field.vy.clone();
        let mut new_vx = vec![0.0f32; total];
        let mut new_vy = vec![0.0f32; total];

        let idx = |x: isize, y: isize| -> usize {
            let xi = (x.rem_euclid(size)) as usize;
            let yi = (y.rem_euclid(size)) as usize;
            yi * size as usize + xi
        };

        for y in 0..size {
            for x in 0..size {
                let center = idx(x, y);
                let vel_x = old_vx[center];
                let vel_y = old_vy[center];

                // 上流差分で勾配を近似
                let duxdx = if vel_x >= 0.0 {
                    (old_vx[center] - old_vx[idx(x - 1, y)]) / dx
                } else {
                    (old_vx[idx(x + 1, y)] - old_vx[center]) / dx
                };
                let duxdy = if vel_y >= 0.0 {
                    (old_vx[center] - old_vx[idx(x, y - 1)]) / dx
                } else {
                    (old_vx[idx(x, y + 1)] - old_vx[center]) / dx
                };
                let duydx = if vel_x >= 0.0 {
                    (old_vy[center] - old_vy[idx(x - 1, y)]) / dx
                } else {
                    (old_vy[idx(x + 1, y)] - old_vy[center]) / dx
                };
                let duydy = if vel_y >= 0.0 {
                    (old_vy[center] - old_vy[idx(x, y - 1)]) / dx
                } else {
                    (old_vy[idx(x, y + 1)] - old_vy[center]) / dx
                };

                // u_{n+1} = u_n - dt * (u · ∇)u
                new_vx[center] = vel_x - dt * (vel_x * duxdx + vel_y * duxdy);
                new_vy[center] = vel_y - dt * (vel_x * duydx + vel_y * duydy);
            }
        }

        velocity_field.vx = new_vx;
        velocity_field.vy = new_vy;
    }

    /// 速度場を拡散させる（粘性項）
    ///
    /// 拡散方程式 ∂u/∂t = ν∇²u を陰的オイラー法で離散化し、
    /// ヤコビ反復法で解く。
    ///
    /// 離散化: (I - ν·dt·∇²)u_new = u_old
    /// ヤコビ反復: u_new[c] = β * (u_old[c] + α * Σ neighbors)
    ///   α = ν·dt / (h² · 4π²)
    ///   β = 1 / (1 + 4α)
    fn diffuse(&self, velocity_field: &mut VelocityField, dt: f32) {
        if self.viscosity <= 0.0 {
            return;
        }

        let size = velocity_field.size;
        let total = size * size;

        //4π² で割る
        let alpha = self.diffusion_alpha(size, dt);
        let beta = 1.0 / (1.0 + 4.0 * alpha);

        // 元の速度場を保存（右辺ベクトル）
        let old_vx = velocity_field.vx.clone();
        let old_vy = velocity_field.vy.clone();

        const JACOBI_ITERATIONS: usize = 20;
        let mut temp_vx = vec![0.0f32; total];
        let mut temp_vy = vec![0.0f32; total];

        for _ in 0..JACOBI_ITERATIONS {
            for row in 0..size as i32 {
                for col in 0..size as i32 {
                    // 5点ラプラシアンの周期境界インデックス
                    let center = velocity_field.wrap_index(col, row);
                    let left = velocity_field.wrap_index(col - 1, row);
                    let right = velocity_field.wrap_index(col + 1, row);
                    let bottom = velocity_field.wrap_index(col, row - 1);
                    let top = velocity_field.wrap_index(col, row + 1);

                    temp_vx[center] = beta
                        * (old_vx[center]
                            + alpha
                                * (velocity_field.vx[left]
                                    + velocity_field.vx[right]
                                    + velocity_field.vx[bottom]
                                    + velocity_field.vx[top]));
                    temp_vy[center] = beta
                        * (old_vy[center]
                            + alpha
                                * (velocity_field.vy[left]
                                    + velocity_field.vy[right]
                                    + velocity_field.vy[bottom]
                                    + velocity_field.vy[top]));
                }
            }
            velocity_field.vx.copy_from_slice(&temp_vx);
            velocity_field.vy.copy_from_slice(&temp_vy);
        }
    }

    /// 圧力投影（非圧縮性の保証）
    ///
    /// 移流・拡散は速度場の各成分（vx, vy）を独立に更新するため、
    /// 処理後の速度場には「湧き出し・吸い込み」が生じる（∇·v ≠ 0）。
    /// 非圧縮性流体では体積が変わらない（∇·v = 0）ので、事後的に補正する必要がある。
    ///
    /// ```text
    /// 移流・拡散後の速度場 v（∇·v ≠ 0、壊れている）
    ///         │
    ///         ▼
    /// Step 1: 発散を測る（どこがどれだけ壊れているか）
    ///         divergence = ∇·v
    ///         │
    ///         ▼
    /// Step 2:「どんな圧力場があれば、その発散を打ち消せるか」を逆算
    ///         ∇²p = ∇·v  ← ポアソン方程式をヤコビ反復で解く
    ///         │
    ///         ▼
    /// Step 3: 圧力勾配を速度から引いて補正
    ///         v_corrected = v - ∇p  ← これで ∇·v = 0 になる
    /// ```
    fn project(&self, velocity_field: &mut VelocityField) {
        let size = velocity_field.size;
        let total = size * size;
        let cell_size = 1.0 / size as f32;

        // 周期境界の隣接インデックスを事前計算
        let prev_neighbor: Vec<usize> = (0..size).map(|i| (i + size - 1) % size).collect();
        let next_neighbor: Vec<usize> = (0..size).map(|i| (i + 1) % size).collect();

        // Step 1: 発散計算（computeDivergence）
        // divergence = -0.5 * h * (Δu + Δv) = -h² * (∇·v)
        let mut divergence = vec![0.0f32; total];
        for row in 0..size {
            let row_center = row * size;
            let row_below = prev_neighbor[row] * size;
            let row_above = next_neighbor[row] * size;

            for col in 0..size {
                let right = row_center + next_neighbor[col];
                let left = row_center + prev_neighbor[col];
                let top = row_above + col;
                let bottom = row_below + col;

                divergence[row_center + col] = -0.5
                    * cell_size
                    * (velocity_field.vx[right] - velocity_field.vx[left] + velocity_field.vy[top]
                        - velocity_field.vy[bottom]);
            }
        }

        // Step 2: 圧力ポアソン方程式をヤコビ反復で解く（solvePressure）
        // p_new[center] = (p[left] + p[right] + p[bottom] + p[top] + divergence[center]) * 0.25
        let mut pressure = vec![0.0f32; total];
        let mut pressure_new = vec![0.0f32; total];

        const JACOBI_PRESSURE_ITERATIONS: usize = 40;
        for _ in 0..JACOBI_PRESSURE_ITERATIONS {
            for row in 0..size {
                let row_center = row * size;
                let row_below = prev_neighbor[row] * size;
                let row_above = next_neighbor[row] * size;

                for col in 0..size {
                    let center = row_center + col;
                    let left = row_center + prev_neighbor[col];
                    let right = row_center + next_neighbor[col];
                    let bottom = row_below + col;
                    let top = row_above + col;

                    pressure_new[center] = (pressure[left]
                        + pressure[right]
                        + pressure[bottom]
                        + pressure[top]
                        + divergence[center])
                        * 0.25;
                }
            }
            std::mem::swap(&mut pressure, &mut pressure_new);
        }

        // Step 3: 圧力勾配を速度から引く（projectVelocity）
        // v_new = v - ∇p
        // ∂p/∂x ≈ (p[r] - p[l]) / (2h)
        // ∂p/∂y ≈ (p[t] - p[b]) / (2h)
        let half_inv_cell_size = 0.5 / cell_size;
        for row in 0..size {
            let row_center = row * size;
            let row_below = prev_neighbor[row] * size;
            let row_above = next_neighbor[row] * size;

            for col in 0..size {
                let center = row_center + col;
                let left = row_center + prev_neighbor[col];
                let right = row_center + next_neighbor[col];
                let bottom = row_below + col;
                let top = row_above + col;

                velocity_field.vx[center] -=
                    half_inv_cell_size * (pressure[right] - pressure[left]);
                velocity_field.vy[center] -=
                    half_inv_cell_size * (pressure[top] - pressure[bottom]);
            }
        }
    }

    /// 指定位置に力を加える
    ///
    /// 中心から半径内のセルに力を加える。
    /// 距離に応じて4乗減衰する。
    ///
    /// # Arguments
    /// * `velocity_field` - 速度場
    /// * `center_x` - 力を加える中心のX座標（グリッド座標）
    /// * `center_y` - 力を加える中心のY座標（グリッド座標）
    /// * `force_x` - X方向の力（FORCE * DT * マウス移動量）
    /// * `force_y` - Y方向の力（FORCE * DT * マウス移動量）
    /// * `radius` - 力の適用半径（セル数）
    pub fn add_force(
        &self,
        velocity_field: &mut VelocityField,
        center_x: i32,
        center_y: i32,
        force_x: f32,
        force_y: f32,
        radius: i32,
    ) {
        let size = velocity_field.size as i32;

        for offset_y in -radius..=radius {
            for offset_x in -radius..=radius {
                let target_x = center_x + offset_x;
                let target_y = center_y + offset_y;

                if target_x < 0 || target_x >= size || target_y < 0 || target_y >= size {
                    continue;
                }

                // 4乗減衰: 中心で1、距離1で0.5
                let dist_factor = (offset_x.pow(4) + offset_y.pow(4)) as f32;
                let attenuation = 1.0 / (1.0 + dist_factor);

                let idx = velocity_field.index(target_x as usize, target_y as usize);
                velocity_field.vx[idx] += attenuation * force_x;
                velocity_field.vy[idx] += attenuation * force_y;
            }
        }
    }

    /// 速度場をリセット（デバッグ用）
    #[allow(dead_code)]
    pub fn reset(&self, velocity_field: &mut VelocityField) {
        velocity_field.vx.fill(0.0);
        velocity_field.vy.fill(0.0);
    }
}

impl Default for FluidSolver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// 渦がいくつかある初期速度場（発散成分も含む）
    fn initial_field() -> VelocityField {
        let mut field = VelocityField::new();
        let n = field.size;
        for y in 0..n {
            for x in 0..n {
                let (fx, fy) = (x as f32 / n as f32, y as f32 / n as f32);
                let tau = std::f32::consts::TAU;
                let i = field.index(x, y);
                field.vx[i] = (tau * fy).sin() + 0.3 * (tau * 3.0 * fx).cos();
                field.vy[i] = (tau * fx).cos() + 0.3 * (tau * 5.0 * fy).sin();
            }
        }
        field
    }

    /// 中心差分の発散（セル単位）の二乗平均平方根
    fn rms_divergence(field: &VelocityField) -> f32 {
        let n = field.size as i32;
        let mut sum = 0.0f64;
        for y in 0..n {
            for x in 0..n {
                let div = 0.5
                    * (field.vx[field.wrap_index(x + 1, y)] - field.vx[field.wrap_index(x - 1, y)]
                        + field.vy[field.wrap_index(x, y + 1)]
                        - field.vy[field.wrap_index(x, y - 1)]);
                sum += (div as f64).powi(2);
            }
        }
        (sum / (n * n) as f64).sqrt() as f32
    }

    /// 拡散＋圧力投影を1回実行して（平均時間, 処理後の発散RMS）を返す
    fn measure(solver: &mut FluidSolver, iterations: u32) -> (f64, f32) {
        let dt = 1.0 / 60.0;
        let mut field = initial_field();
        // ウォームアップ（cuFFT のプラン初期化・JIT などを除外）
        solver.diffuse_and_project_for_bench(&mut field, dt);

        let mut elapsed = 0.0;
        let mut divergence = 0.0;
        for _ in 0..iterations {
            let mut field = initial_field();
            let start = Instant::now();
            solver.diffuse_and_project_for_bench(&mut field, dt);
            elapsed += start.elapsed().as_secs_f64();
            divergence = rms_divergence(&field);
        }
        (elapsed / iterations as f64 * 1000.0, divergence)
    }

    impl FluidSolver {
        fn diffuse_and_project_for_bench(&mut self, field: &mut VelocityField, dt: f32) {
            match self.method {
                SolveMethod::Jacobi => {
                    self.diffuse(field, dt);
                    self.project(field);
                }
                SolveMethod::Fft => {
                    let alpha = self.diffusion_alpha(field.size, dt);
                    self.spectral
                        .diffuse_and_project(&mut field.vx, &mut field.vy, alpha);
                }
            }
        }
    }

    #[test]
    fn fft_method_is_divergence_free() {
        let mut solver = FluidSolver::with_spectral(SpectralSolver::new_cpu(GRID_SIZE));
        let mut field = initial_field();
        assert!(rms_divergence(&field) > 1e-2);
        solver.step(&mut field, 1.0 / 60.0);
        assert!(rms_divergence(&field) < 1e-5);
    }

    /// ヤコビ / CPU FFT / cuFFT の速度と精度の比較
    ///
    /// `just bench-fft` で実行（`--release --ignored --nocapture`）
    #[test]
    #[ignore]
    fn bench_diffuse_and_project() {
        const ITERATIONS: u32 = 50;
        let before = rms_divergence(&initial_field());
        println!("\n{GRID_SIZE}x{GRID_SIZE} 拡散＋圧力投影 / 1回あたり（{ITERATIONS}回平均）");
        println!("処理前の発散RMS: {before:.3e}");

        let mut jacobi = FluidSolver::with_spectral(SpectralSolver::new_cpu(GRID_SIZE));
        jacobi.method = SolveMethod::Jacobi;
        let mut candidates = vec![("Jacobi (20+40回)", jacobi)];
        candidates.push((
            "CPU FFT",
            FluidSolver::with_spectral(SpectralSolver::new_cpu(GRID_SIZE)),
        ));
        #[cfg(all(feature = "cufft", not(target_arch = "wasm32")))]
        match SpectralSolver::new_cuda(GRID_SIZE) {
            Ok(s) => candidates.push(("cuFFT (転送込み)", FluidSolver::with_spectral(s))),
            Err(e) => println!("cuFFT: スキップ（{e}）"),
        }

        for (name, mut solver) in candidates {
            let (ms, div) = measure(&mut solver, ITERATIONS);
            println!("{name:<20} {ms:>8.3} ms   発散RMS {div:.3e}");
        }
    }
}
