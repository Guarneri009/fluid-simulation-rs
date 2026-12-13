//! パーティクルシステム（セミラグランジアン方式）

use super::{PARTICLE_GRID_SIZE, VelocityField};
use rand::Rng;

/// パーティクルの頂点データ（GPUに送る用）
/// 各パーティクルは1頂点のPointListとして描画
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ParticleVertex {
    /// 位置 (x, y) - クリップ座標 (-1.0 ~ 1.0)
    pub position: [f32; 2],
    /// 色 (r, g, b, a)
    pub color: [f32; 4],
}

impl ParticleVertex {
    /// 頂点バッファのレイアウト
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: size_of::<ParticleVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                // position: location(0)
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
                // color: location(1)
                wgpu::VertexAttribute {
                    offset: size_of::<[f32; 2]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

/// 象限に応じた色を取得
/// - 左下: 赤
/// - 右下: 緑
/// - 左上: 青
/// - 右上: 黄
fn quadrant_color(x: f32, y: f32) -> [f32; 4] {
    const ALPHA: f32 = 0.8;
    if x < 0.5 {
        if y < 0.5 {
            [1.0, 0.2, 0.2, ALPHA] // 左下: 赤
        } else {
            [0.2, 0.2, 1.0, ALPHA] // 左上: 青
        }
    } else if y < 0.5 {
        [0.2, 1.0, 0.2, ALPHA] // 右下: 緑
    } else {
        [1.0, 1.0, 0.2, ALPHA] // 右上: 黄
    }
}

/// パーティクルシステム
pub struct Particles {
    /// パーティクルの位置 (0.0 ~ 1.0 の正規化座標)
    positions: Vec<[f32; 2]>,
    /// パーティクルの色（初期位置に基づく）
    colors: Vec<[f32; 4]>,
}

impl Particles {
    /// グリッド状に配置されたパーティクルを作成（ランダムなばらつきあり）
    pub fn new() -> Self {
        let grid_size = PARTICLE_GRID_SIZE;
        let mut positions = Vec::with_capacity(grid_size * grid_size);
        let mut colors = Vec::with_capacity(grid_size * grid_size);
        let mut rng = rand::rng();

        // グリッド上にパーティクルを配置（OpenGL版と同じランダム配置）
        for y in 0..grid_size {
            for x in 0..grid_size {
                // 0.0 ~ 1.0 の正規化座標に変換
                // OpenGL版: (col + 0.5 + (rand - 0.5)) / width
                let rand_x: f32 = rng.random::<f32>() - 0.5; // -0.5 ~ 0.5
                let rand_y: f32 = rng.random::<f32>() - 0.5;
                let px = (x as f32 + 0.5 + rand_x) / grid_size as f32;
                let py = (y as f32 + 0.5 + rand_y) / grid_size as f32;
                // 位置を保存 (OpenGL版は正規化座標で保存しているため、ここでも同様に正規化座標(0.0~1.0)で保存)
                positions.push([px, py]);
                // 初期位置に基づいて色を決定（移動しても色は変わらない）
                colors.push(quadrant_color(px, py));
            }
        }

        Self { positions, colors }
    }

    /// オイラー法でパーティクルを更新
    pub fn update_euler(&mut self, velocity_field: &VelocityField, dt: f32) {
        for pos in &mut self.positions {
            // 現在位置での速度を取得（バイリニア補間）
            let (vx, vy) = velocity_field.sample(pos[0], pos[1]);

            // オイラー法: 速度に従って位置を前進
            pos[0] += vx * dt;
            pos[1] += vy * dt;

            // 境界処理: ラップアラウンド（循環）
            pos[0] = pos[0].rem_euclid(1.0);
            pos[1] = pos[1].rem_euclid(1.0);
        }
    }

    /// GPU描画用の頂点データを生成（PointList版）
    /// 各パーティクルを1頂点として生成
    pub fn vertices(&self) -> Vec<ParticleVertex> {
        let mut vertices = Vec::with_capacity(self.positions.len());

        for (pos, color) in self.positions.iter().zip(&self.colors) {
            // 正規化座標 (0.0~1.0) を クリップ座標 (-1.0~1.0) に変換
            let clip_pos = [pos[0] * 2.0 - 1.0, pos[1] * 2.0 - 1.0];

            vertices.push(ParticleVertex {
                position: clip_pos,
                color: *color,
            });
        }

        vertices
    }

    /// 頂点数（パーティクル数）
    pub fn vertex_count(&self) -> u32 {
        self.positions.len() as u32
    }
}
