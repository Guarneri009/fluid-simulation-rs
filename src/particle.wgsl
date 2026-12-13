// パーティクル描画用シェーダー（PointList版）

struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = vec4<f32>(in.position, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color;
}

// フルスクリーン三角形（頂点バッファ不要、フェード・ブリットで共用）
// vertex_index 0,1,2 → 画面全体を覆う1枚の大きな三角形
@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // 0→(-1,-1), 1→(3,-1), 2→(-1,3) のオーバーサイズ三角形
    let x = f32(i32(vi & 1u)) * 4.0 - 1.0;
    let y = f32(i32(vi >> 1u)) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_fade() -> @location(0) vec4<f32> {
    // 背景色(0.02, 0.02, 0.05) を低アルファで重ねて減衰
    return vec4<f32>(0.02, 0.02, 0.05, 0.01);
}

// 軌跡テクスチャを画面へ転写（フォーマットが異なるためコピーではなく描画で行う）
@group(0) @binding(0) var trail_tex: texture_2d<f32>;

@fragment
fn fs_blit(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(trail_tex, vec2<i32>(pos.xy), 0).rgb, 1.0);
}
