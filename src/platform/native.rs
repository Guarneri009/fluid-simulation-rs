//! ネイティブプラットフォーム (macOS/Windows/Linux) 用のコード
//!
//! 特徴:
//! - pollster::block_on() で同期的に非同期処理を実行
//! - env_logger でログ出力
//! - Stateは App 構造体内に直接保持

use winit::{
    application::ApplicationHandler,
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowAttributes},
};

use crate::state::State;

/// ネイティブ用アプリケーション構造体
struct App {
    window: Option<&'static Window>,
    state: Option<State>, // ← ネイティブ: Appに直接保持
    cursor_pos: Option<winit::dpi::PhysicalPosition<f64>>,
    mouse_down: bool,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            state: None,
            cursor_pos: None,
            mouse_down: false,
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = WindowAttributes::default()
            .with_title("fluid-simulation-rs")
            .with_inner_size(winit::dpi::LogicalSize::new(512, 512));
        let window = event_loop.create_window(attrs).unwrap();
        let window: &'static Window = Box::leak(Box::new(window));
        self.window = Some(window);

        // ネイティブ: pollster で同期的にStateを初期化
        // → block_on() はスレッドをブロックして結果を待つ
        let state = pollster::block_on(State::new(window));
        self.state = Some(state);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        // ネイティブ: self.state から直接取得
        let Some(state) = self.state.as_mut() else {
            return;
        };
        let window = self.window.unwrap();

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size),
            WindowEvent::KeyboardInput {
                event:
                    winit::event::KeyEvent {
                        physical_key:
                            winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::KeyT),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                state.toggle_trail();
            }
            WindowEvent::KeyboardInput {
                event:
                    winit::event::KeyEvent {
                        physical_key:
                            winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::KeyR),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                state.reset_simulation();
            }
            WindowEvent::KeyboardInput {
                event:
                    winit::event::KeyEvent {
                        physical_key:
                            winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::KeyF),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                state.toggle_solve_method();
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = Some(position);
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Right,
                ..
            } => {
                if let Some(pos) = self.cursor_pos {
                    state.log_velocity_around(pos.x, pos.y);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                self.mouse_down = true;
                if let Some(pos) = self.cursor_pos {
                    state.set_mouse_pos(pos.x, pos.y);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                self.mouse_down = false;
                state.clear_mouse_pos();
            }
            WindowEvent::RedrawRequested => {
                if self.mouse_down {
                    // マウスが押されている場合、力を加える
                    if let Some(pos) = self.cursor_pos {
                        state.add_mouse_force(pos.x, pos.y);
                    }
                }
                // フレーム更新と描画
                state.update(1.0 / 60.0); // 60FPS想定で更新
                state.render(event_loop);
            }
            _ => {}
        }

        window.request_redraw();
    }
}

/// ネイティブアプリケーションを起動
pub fn run() {
    // ネイティブ: 環境変数からログレベルを読み取る
    // 使用例: RUST_LOG=debug cargo run
    env_logger::init();

    let event_loop = EventLoop::new().unwrap();
    let mut app = App::new();

    // ネイティブ: run_app() はブロッキング呼び出し
    // アプリが終了するまでここで待機
    event_loop.run_app(&mut app).unwrap();
}
