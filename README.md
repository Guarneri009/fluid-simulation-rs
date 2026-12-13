# fluid-simulation-rs

Jos Stam の **Stable Fluids** 法による 2D 流体シミュレーションです。
[wgpu](https://wgpu.rs/) + [winit](https://github.com/rust-windowing/winit) で、デスクトップ（ネイティブ）と Web ブラウザ（WASM）の両方で動作します。

- 256×256 グリッドの速度場を Stable Fluids で更新
- 拡散・圧力投影を **ヤコビ反復** と **FFT** の 2 方式で実装し、実行中に切り替え可能
- FFT は CPU 版（[realfft](https://crates.io/crates/realfft)、WASM 対応）と、NVIDIA GPU 向けの cuFFT 版（任意）
- 速度場に乗せたパーティクルで流れを可視化

## アルゴリズム

ナビエ・ストークス方程式の各項をオペレータ分割で順に解きます。

```
∂v/∂t = -(v·∇)v + ν∇²v - ∇p + f
         ───────  ──────  ───   ─
          移流      拡散    圧力  外力
```

| # | ステップ | 内容 |
|---|---------|------|
| 1 | 外力 | マウスのドラッグで速度場に力を加える |
| 2 | 移流 | 速度場が自分自身を運ぶ（セミラグランジアン法） |
| 3 | 拡散 | 粘性による速度の拡がり |
| 4 | 圧力投影 | ポアソン方程式を解き、発散をゼロにする（∇·v = 0） |
| 5 | パーティクル移動 | 速度場に従って粒子を動かす（可視化用） |

ステップ 3・4 は次のどちらかで解きます。

- **ヤコビ反復** — 格子上で線形方程式を反復的に解く
- **FFT** — 周期境界のもとでフーリエ空間に移し、拡散と圧力投影を 1 回の変換でまとめて解く

## 必要なもの

- Rust（stable、Edition 2024 対応版）
- Web 版: `wasm32-unknown-unknown` ターゲットと [wasm-pack](https://rustwasm.github.io/wasm-pack/)
- cuFFT 版（任意）: NVIDIA GPU と CUDA 12 のランタイム

## 実行方法

### デスクトップ

```sh
cargo run --release
```

### Web（WASM）

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-pack

wasm-pack build --target web --out-dir web/pkg --release
python3 -m http.server 8080 --directory web
```

ブラウザで http://localhost:8080 を開きます（WebGPU 対応ブラウザが必要です）。

### cuFFT 版（任意、デスクトップのみ）

```sh
cargo run --release --features cufft
```

CUDA ライブラリは実行時に動的ロードします。見つからない場合は CPU 版の FFT にフォールバックします。
ライブラリが標準の場所にない場合は `LD_LIBRARY_PATH` で指定してください（例: `/usr/local/cuda/lib64`）。

## 操作

| 入力 | 動作 |
|------|------|
| 左ドラッグ | 流体に力を加える |
| 右クリック | カーソル周辺の速度を表示（デスクトップ版はログ、Web 版は画面下部） |
| `F` | 拡散・圧力投影の解法を切り替え（ヤコビ反復 / FFT） |
| `T` | パーティクルの軌跡表示を ON / OFF |
| `R` | シミュレーションをリセット |

デスクトップ版でログを表示するには `RUST_LOG=info cargo run --release` のように実行します。

## テスト

```sh
cargo test
# cuFFT 版を含める場合
cargo test --features cufft
# ヤコビ反復 / CPU FFT / cuFFT のベンチマーク
cargo test --release --features cufft bench_diffuse_and_project -- --ignored --nocapture
```

## 参考文献

- Jos Stam, "Stable Fluids", SIGGRAPH 1999

## ライセンス

[MIT](LICENSE)
