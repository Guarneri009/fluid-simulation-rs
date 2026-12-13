//! 描画状態を管理するモジュール（プラットフォーム共通）

use wgpu::util::DeviceExt;
use winit::{event_loop::ActiveEventLoop, window::Window};

use crate::simulation::{FluidSolver, ParticleVertex, Particles, SolveMethod, VelocityField};

/// マウス位置周辺の3x3速度場データ
pub struct VelocityNeighborhood {
    pub grid_x: i32,
    pub grid_y: i32,
    /// 行優先（上→下、左→右）の9セル速度 (vx, vy)
    pub cells: [(f32, f32); 9],
}

/// GPU描画の状態を保持する構造体
pub struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: winit::dpi::PhysicalSize<u32>,
    render_pipeline: wgpu::RenderPipeline,
    // 軌跡描画（オフスクリーンテクスチャはサーフェスと別フォーマットのため専用パイプライン）
    trail_format: wgpu::TextureFormat,
    trail_particle_pipeline: wgpu::RenderPipeline,
    fade_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    trail_view: wgpu::TextureView,
    blit_bind_group: wgpu::BindGroup,
    vertex_buffer: wgpu::Buffer,
    num_vertices: u32,
    // シミュレーション
    velocity_field: VelocityField,
    particles: Particles,
    solver: FluidSolver,
    // マウス操作
    last_mouse_pos: Option<(f64, f64)>,
    // 軌跡表示
    trail_enabled: bool,
    /// 次フレームで軌跡テクスチャを背景色でクリアするか
    trail_needs_clear: bool,
}

/// 背景色（通常モードのクリア色。particle.wgsl の fs_fade と一致させる）
const BACKGROUND_COLOR: wgpu::Color = wgpu::Color {
    r: 0.02,
    g: 0.02,
    b: 0.05,
    a: 1.0,
};

impl State {
    /// 新しいStateを作成（非同期）
    pub async fn new(window: &'static Window) -> Self {
        let size = window.inner_size();

        // wgpuインスタンスの作成（プラットフォームで異なるバックエンド）
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            #[cfg(not(target_arch = "wasm32"))]
            backends: wgpu::Backends::PRIMARY, // ネイティブ: Metal/Vulkan/DX12
            #[cfg(target_arch = "wasm32")]
            backends: wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL, // Web: WebGPU or WebGL
            ..Default::default()
        });

        let surface = instance.create_surface(window).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .unwrap();

        // デバイスの制限値（Webは制限が厳しい）
        let limits = if cfg!(target_arch = "wasm32") {
            wgpu::Limits::downlevel_webgl2_defaults()
        } else {
            wgpu::Limits::default()
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .unwrap();

        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats[0];

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: caps.present_modes[0],
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        surface.configure(&device, &config);

        // パーティクル用シェーダー
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Particle Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("particle.wgsl").into()),
        });

        let render_pipeline = Self::create_particle_pipeline(&device, &shader, format);

        // 軌跡用: 8bitだと減衰が丸めで止まり薄い跡が残るため、可能なら16bit浮動小数点を使う
        let trail_format = Self::select_trail_format(&adapter, format);
        let trail_particle_pipeline =
            Self::create_particle_pipeline(&device, &shader, trail_format);
        // フェード: 背景色を低アルファで重ねて減衰させる
        let fade_pipeline = Self::create_fullscreen_pipeline(
            &device,
            &shader,
            "fs_fade",
            trail_format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        // ブリット: 軌跡テクスチャをサーフェスへ転写
        let blit_pipeline =
            Self::create_fullscreen_pipeline(&device, &shader, "fs_blit", format, None);

        // シミュレーション初期化
        let velocity_field = VelocityField::new();
        let particles = Particles::new();
        let solver = FluidSolver::new();

        // パーティクルの頂点バッファを作成
        let vertices = particles.vertices();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle Vertex Buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let num_vertices = particles.vertex_count();

        // 軌跡用オフスクリーンテクスチャ（フレーム間で保持）
        let (trail_view, blit_bind_group) = Self::create_trail_resources(
            &device,
            &blit_pipeline,
            trail_format,
            size.width.max(1),
            size.height.max(1),
        );

        Self {
            surface,
            device,
            queue,
            config,
            size,
            render_pipeline,
            trail_format,
            trail_particle_pipeline,
            fade_pipeline,
            blit_pipeline,
            trail_view,
            blit_bind_group,
            vertex_buffer,
            num_vertices,
            velocity_field,
            particles,
            solver,
            last_mouse_pos: None,
            trail_enabled: false,
            trail_needs_clear: true,
        }
    }

    /// パーティクル描画パイプラインを作成（PointList、1頂点 = 1粒子）
    fn create_particle_pipeline(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Particle Pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_main"),
                buffers: &[ParticleVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    // アルファブレンディング（fluidsGLと同じ）
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::PointList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    }

    /// フルスクリーン三角形を描くパイプラインを作成（頂点バッファ不要）
    fn create_fullscreen_pipeline(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        fs_entry: &str,
        format: wgpu::TextureFormat,
        blend: Option<wgpu::BlendState>,
    ) -> wgpu::RenderPipeline {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(fs_entry),
            layout: None,
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fs_entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    }

    /// 軌跡テクスチャのフォーマットを選択（Rgba16Float が描画・ブレンド・読み出し可能ならそれを使う）
    fn select_trail_format(
        adapter: &wgpu::Adapter,
        fallback: wgpu::TextureFormat,
    ) -> wgpu::TextureFormat {
        let format = wgpu::TextureFormat::Rgba16Float;
        let features = adapter.get_texture_format_features(format);
        let usable = features.allowed_usages.contains(
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        ) && features
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::BLENDABLE);
        if usable { format } else { fallback }
    }

    /// 軌跡用テクスチャと、それを読むブリット用バインドグループを作成
    fn create_trail_resources(
        device: &wgpu::Device,
        blit_pipeline: &wgpu::RenderPipeline,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> (wgpu::TextureView, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Trail Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Blit Bind Group"),
            layout: &blit_pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        (view, bind_group)
    }

    /// 軌跡表示の ON/OFF を切り替える（ON にした時は過去の軌跡を消す）
    pub fn toggle_trail(&mut self) {
        self.trail_enabled = !self.trail_enabled;
        if self.trail_enabled {
            self.trail_needs_clear = true;
        }
        log::info!("Trail: {}", if self.trail_enabled { "ON" } else { "OFF" });
    }

    /// 拡散・圧力投影の解法（ヤコビ反復 / FFT）を切り替える
    pub fn toggle_solve_method(&mut self) {
        self.solver.method = match self.solver.method {
            SolveMethod::Jacobi => SolveMethod::Fft,
            SolveMethod::Fft => SolveMethod::Jacobi,
        };
        match self.solver.method {
            SolveMethod::Jacobi => log::info!("Solver: Jacobi"),
            SolveMethod::Fft => log::info!("Solver: FFT ({})", self.solver.spectral_backend_name()),
        }
    }

    /// シミュレーションを1ステップ進める
    pub fn update(&mut self, dt: f32) {
        // 速度場を更新（外力 → 拡散 → 移流 → 圧力投影）
        self.solver.step(&mut self.velocity_field, dt);

        // Step 5: パーティクルを速度場に従って移動（可視化用）
        self.particles.update_euler(&self.velocity_field, dt);

        // 頂点バッファを更新
        let vertices = self.particles.vertices();
        self.queue
            .write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
    }

    /// マウスの前回位置を記録（ドラッグ開始時に呼ぶ）
    pub fn set_mouse_pos(&mut self, screen_x: f64, screen_y: f64) {
        self.last_mouse_pos = Some((screen_x, screen_y));
    }

    /// マウスの前回位置をクリア（ドラッグ終了時に呼ぶ）
    pub fn clear_mouse_pos(&mut self) {
        self.last_mouse_pos = None;
    }

    /// マウス位置周辺の3x3速度場データを取得
    pub fn get_velocity_around(
        &self,
        screen_x: f64,
        screen_y: f64,
    ) -> Option<VelocityNeighborhood> {
        if self.size.width == 0 || self.size.height == 0 {
            return None;
        }

        let dim = self.velocity_field.size as f32;
        let width = self.size.width as f32;
        let height = self.size.height as f32;

        // スクリーン座標→グリッド座標（Y軸反転）
        let grid_x = (screen_x as f32 / width * dim) as i32;
        let grid_y = ((1.0 - screen_y as f32 / height) * dim) as i32;

        let mut cells = [(0.0f32, 0.0f32); 9];
        for dy in -1..=1 {
            for dx in -1..=1 {
                let idx = self.velocity_field.wrap_index(grid_x + dx, grid_y + dy);
                let cell_index = ((dy + 1) * 3 + (dx + 1)) as usize;
                cells[cell_index] = (self.velocity_field.vx[idx], self.velocity_field.vy[idx]);
            }
        }
        Some(VelocityNeighborhood {
            grid_x,
            grid_y,
            cells,
        })
    }

    /// シミュレーションをリセット（速度場ゼロ + パーティクル再配置）
    pub fn reset_simulation(&mut self) {
        self.solver.reset(&mut self.velocity_field);
        self.particles = crate::simulation::Particles::new();
        let vertices = self.particles.vertices();
        self.queue
            .write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
        log::info!("Simulation reset");
    }

    /// マウス位置周辺の3x3速度場をログ出力（デバッグ用）
    pub fn log_velocity_around(&self, screen_x: f64, screen_y: f64) {
        let Some(neighborhood) = self.get_velocity_around(screen_x, screen_y) else {
            return;
        };
        log::info!(
            "Velocity field around grid ({}, {}):",
            neighborhood.grid_x,
            neighborhood.grid_y
        );
        for row in 0..3 {
            let mut line = String::new();
            for col in 0..3 {
                let (vx, vy) = neighborhood.cells[row * 3 + col];
                if !line.is_empty() {
                    line.push_str(" | ");
                }
                line.push_str(&format!("({:+.3},{:+.3})", vx, vy));
            }
            log::info!("  {}", line);
        }
    }

    /// マウスドラッグで力を加える
    ///
    /// マウスの移動方向に力を加える。前回位置との差分を使用。
    /// - FORCE: 5.8 * DIM
    /// - DT: 0.09
    /// - FR: 4セル（適用半径）
    /// - 減衰: 4乗減衰
    pub fn add_mouse_force(&mut self, screen_x: f64, screen_y: f64) {
        if self.size.width == 0 || self.size.height == 0 {
            return;
        }

        let Some((last_x, last_y)) = self.last_mouse_pos else {
            self.last_mouse_pos = Some((screen_x, screen_y));
            return;
        };

        let dim = self.velocity_field.size as f32;
        let width = self.size.width as f32;
        let height = self.size.height as f32;

        // 前回位置をグリッド座標に変換（Y軸反転: 画面Y-down → シミュレーションY-up）
        let fx = last_x as f32 / width;
        let fy = 1.0 - (last_y as f32 / height);
        let nx = (fx * dim) as i32;
        let ny = (fy * dim) as i32;

        const FR: i32 = 4;
        let dim_i = dim as i32;

        if nx >= FR && nx < dim_i - FR && ny >= FR && ny < dim_i - FR {
            // マウス移動量を正規化座標で計算（Y軸反転）
            let ddx = (screen_x - last_x) as f32 / width;
            let ddy = -(screen_y - last_y) as f32 / height;

            // FORCE = 5.8 * DIM, DT = 0.09
            const FORCE: f32 = 5.8;
            const DT: f32 = 0.09;
            let force_scale = FORCE * dim * DT;

            self.solver.add_force(
                &mut self.velocity_field,
                nx,
                ny,
                force_scale * ddx,
                force_scale * ddy,
                FR,
            );
        }

        self.last_mouse_pos = Some((screen_x, screen_y));
    }

    /// ウィンドウサイズ変更時の処理
    pub fn resize(&mut self, size: winit::dpi::PhysicalSize<u32>) {
        if size.width > 0 && size.height > 0 {
            self.size = size;
            self.config.width = size.width;
            self.config.height = size.height;
            self.surface.configure(&self.device, &self.config);
            // 軌跡テクスチャもリサイズ（作り直した直後は中身が未定義なのでクリアする）
            let (view, bind_group) = Self::create_trail_resources(
                &self.device,
                &self.blit_pipeline,
                self.trail_format,
                size.width,
                size.height,
            );
            self.trail_view = view;
            self.blit_bind_group = bind_group;
            self.trail_needs_clear = true;
        }
    }

    /// フレームを描画
    pub fn render(&mut self, event_loop: &ActiveEventLoop) {
        match self.surface.get_current_texture() {
            Ok(frame) => {
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());

                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("Render Encoder"),
                        });

                if self.trail_enabled {
                    // 軌跡モード: オフスクリーンテクスチャに蓄積描画
                    // （ON直後・リサイズ直後は過去の軌跡が残らないよう背景色でクリア）
                    let load = if std::mem::take(&mut self.trail_needs_clear) {
                        wgpu::LoadOp::Clear(BACKGROUND_COLOR)
                    } else {
                        wgpu::LoadOp::Load
                    };
                    {
                        let mut render_pass =
                            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("Trail Pass"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: &self.trail_view,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load,
                                        store: wgpu::StoreOp::Store,
                                    },
                                    depth_slice: None,
                                })],
                                depth_stencil_attachment: None,
                                occlusion_query_set: None,
                                timestamp_writes: None,
                            });

                        render_pass.set_pipeline(&self.fade_pipeline);
                        render_pass.draw(0..3, 0..1);

                        render_pass.set_pipeline(&self.trail_particle_pipeline);
                        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
                        render_pass.draw(0..self.num_vertices, 0..1);
                    }

                    // 軌跡テクスチャを画面へ転写
                    let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("Blit Pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(BACKGROUND_COLOR),
                                store: wgpu::StoreOp::Store,
                            },
                            depth_slice: None,
                        })],
                        depth_stencil_attachment: None,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                    });
                    render_pass.set_pipeline(&self.blit_pipeline);
                    render_pass.set_bind_group(0, &self.blit_bind_group, &[]);
                    render_pass.draw(0..3, 0..1);
                } else {
                    // 通常モード: 毎フレームクリア
                    let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("Render Pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(BACKGROUND_COLOR),
                                store: wgpu::StoreOp::Store,
                            },
                            depth_slice: None,
                        })],
                        depth_stencil_attachment: None,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                    });

                    render_pass.set_pipeline(&self.render_pipeline);
                    render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
                    render_pass.draw(0..self.num_vertices, 0..1);
                }

                self.queue.submit(Some(encoder.finish()));
                frame.present();
            }
            Err(wgpu::SurfaceError::Timeout) => {}
            Err(wgpu::SurfaceError::Lost) => self.resize(self.size),
            Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
            Err(e) => log::error!("{:?}", e),
        }
    }
}
