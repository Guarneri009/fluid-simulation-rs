//! 速度場の定義（512x512のX,Y方向の力場）

use super::GRID_SIZE;

/// 2D速度場
pub struct VelocityField {
    /// X方向の速度成分 (512x512)
    pub vx: Vec<f32>,
    /// Y方向の速度成分 (512x512)
    pub vy: Vec<f32>,
    /// グリッドサイズ
    pub size: usize,
}

impl VelocityField {
    /// 力0の速度場を作成
    pub fn new() -> Self {
        let size = GRID_SIZE;
        let total = size * size;
        Self {
            vx: vec![0.0; total],
            vy: vec![0.0; total],
            size,
        }
    }

    /// グリッド座標から1Dインデックスに変換
    #[inline]
    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.size + x
    }

    /// 周期境界付きインデックス
    /// 負の値や size 以上の値を周期的にラップする
    #[inline]
    pub fn wrap_index(&self, x: i32, y: i32) -> usize {
        let grid_size = self.size as i32;
        let wx = x.rem_euclid(grid_size);
        let wy = y.rem_euclid(grid_size);
        (wy * grid_size + wx) as usize
    }

    /// 位置(x, y)での速度をバイリニア補間で取得（周期境界）
    /// x, y は 0.0 ~ 1.0 の正規化座標
    pub fn sample(&self, x: f32, y: f32) -> (f32, f32) {
        let fsize = self.size as f32;
        Self::sample_grid(&self.vx, &self.vy, x * fsize, y * fsize, self.size)
    }

    /// グリッド座標でバイリニア補間サンプル（周期境界）
    ///
    /// - 入力はグリッド座標 (0.0 ~ size)
    /// - 周期境界で fmod ラップアラウンド
    #[inline]
    pub(crate) fn sample_grid(vx: &[f32], vy: &[f32], x: f32, y: f32, size: usize) -> (f32, f32) {
        let fsize = size as f32;

        // 周期境界（C++: std::fmod(x + width, width)）
        let x = x.rem_euclid(fsize);
        let y = y.rem_euclid(fsize);

        // バイリニア補間で使う4つのグリッドセルの座標
        // (x0, y1) ──── (x1, y1)
        //    │    ↑        │
        //    │   (x,y)      ｜   ← 補間したい点（浮動小数点）
        //    │              │
        // (x0, y0) ──── (x1, y0)
        // x0, y0 — 補間点の左下のセル（x を切り捨てて整数化）
        // x1, y1 — その右隣・上隣のセル（% size で周期境界）
        // この4点の値を使って、浮動小数点座標 (x, y) での速度を補間計算しています。
        // 浮動小数点の丸めで rem_euclid が fsize を返す場合に備えて clamp
        let x0 = (x as usize).min(size - 1);
        let y0 = (y as usize).min(size - 1);
        let x1 = (x0 + 1) % size;
        let y1 = (y0 + 1) % size;

        //fx は左のセル(x0)と右のセル(x1)の間でどちら寄りかを表します。
        // fx = 0.0 → 完全に x0 側
        // fx = 0.5 → 中間
        // fx = 1.0 → 完全に x1 側
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;

        // 2Dグリッド座標を1D配列のインデックスに変換
        let i00 = y0 * size + x0;
        let i10 = y0 * size + x1;
        let i01 = y1 * size + x0;
        let i11 = y1 * size + x1;

        let svx = Self::bilinear(vx[i00], vx[i10], vx[i01], vx[i11], fx, fy);
        let svy = Self::bilinear(vy[i00], vy[i10], vy[i01], vy[i11], fx, fy);
        (svx, svy)
    }

    /// バイリニア補間
    #[inline]
    fn bilinear(v00: f32, v10: f32, v01: f32, v11: f32, fx: f32, fy: f32) -> f32 {
        let interp_bottom = v00 * (1.0 - fx) + v10 * fx;
        let interp_top = v01 * (1.0 - fx) + v11 * fx;
        interp_bottom * (1.0 - fy) + interp_top * fy
    }
}

impl Default for VelocityField {
    fn default() -> Self {
        Self::new()
    }
}
