//! Web (WASM) プラットフォーム用のコード
//!
//! 特徴:
//! - wasm_bindgen_futures::spawn_local() で非同期処理を実行
//! - console_log でブラウザコンソールにログ出力
//! - thread_local! でStateを保持（JSのシングルスレッド環境）
//! - EventLoop::spawn_app() でノンブロッキング実行

use std::cell::RefCell;
use wasm_bindgen::prelude::*;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    platform::web::{EventLoopExtWebSys, WindowAttributesExtWebSys},
    window::{Window, WindowAttributes},
};

use crate::state::State;

// Web: thread_local! でStateを保持
// 理由: spawn_local() 内で作成したStateをAppに渡せないため
// JSはシングルスレッドなので thread_local は安全
thread_local! {
    static WEB_STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

/// Web用アプリケーション構造体
struct App {
    window: Option<&'static Window>,
    // Web: stateはthread_localに保持するため、ここにはない
    cursor_pos: Option<winit::dpi::PhysicalPosition<f64>>,
    mouse_down: bool,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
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
            .with_canvas(get_canvas()); // Web: HTMLのcanvas要素を取得

        let window = event_loop.create_window(attrs).unwrap();
        let window: &'static Window = Box::leak(Box::new(window));
        self.window = Some(window);

        // Web: spawn_local() で非同期処理をスケジュール
        // → ブラウザのイベントループに処理を委譲
        // → block_on() は使えない（ブラウザのメインスレッドをブロックできない）
        wasm_bindgen_futures::spawn_local(async move {
            // Web: Stateの初期化は非同期（GPUリソースの準備などが必要なため）
            let mut state = State::new(window).await;

            // 初期化後に現在のウィンドウサイズで再設定
            let size = window.inner_size();
            state.resize(size);

            // thread_local に State を保存
            WEB_STATE.with(|s| {
                *s.borrow_mut() = Some(state);
            });

            window.request_redraw();
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window else {
            return;
        };

        // Web: thread_local からStateを取得
        WEB_STATE.with(|s| {
            let mut state_ref = s.borrow_mut();
            let Some(state) = state_ref.as_mut() else {
                // State初期化中は何もしない
                return;
            };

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
                        if let Some(neighborhood) = state.get_velocity_around(pos.x, pos.y) {
                            update_velocity_grid(
                                neighborhood.grid_x,
                                neighborhood.grid_y,
                                &neighborhood.cells,
                            );
                        }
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
                        if let Some(pos) = self.cursor_pos {
                            state.add_mouse_force(pos.x, pos.y);
                            log::info!("Mouse: x={}, y={}", pos.x, pos.y);
                        }
                    }
                    state.update(1.0 / 60.0); // 60FPS想定で更新
                    state.render(event_loop);
                }
                _ => {}
            }
        });

        window.request_redraw();
    }
}

/// HTMLからcanvas要素を取得
fn get_canvas() -> Option<web_sys::HtmlCanvasElement> {
    use wasm_bindgen::JsCast;
    let document = web_sys::window()?.document()?;
    let canvas = document.get_element_by_id("canvas")?;
    canvas.dyn_into::<web_sys::HtmlCanvasElement>().ok()
}

/// 速度場グリッドをHTMLテーブルとして表示
fn update_velocity_grid(gx: i32, gy: i32, cells: &[(f32, f32); 9]) {
    let Some(document) = web_sys::window().and_then(|w| w.document()) else {
        log::warn!("update_velocity_grid: document not found");
        return;
    };
    let Some(el) = document.get_element_by_id("velocity-grid") else {
        log::warn!("update_velocity_grid: #velocity-grid not found");
        return;
    };

    // "visible" クラスを付与して表示
    let _ = el.class_list().add_1("visible");

    let mut html = format!("<span class=\"label\">Grid ({}, {})</span><table>", gx, gy);
    for row in 0..3 {
        html.push_str("<tr>");
        for col in 0..3 {
            let (vx, vy) = cells[row * 3 + col];
            let class = if row == 1 && col == 1 {
                " class=\"center\""
            } else {
                ""
            };
            html.push_str(&format!("<td{}>({:+.3}, {:+.3})</td>", class, vx, vy));
        }
        html.push_str("</tr>");
    }
    html.push_str("</table>");
    el.set_inner_html(&html);
}

/// Webアプリケーションを起動
pub fn run() {
    // Web: パニック時にブラウザコンソールにスタックトレースを表示
    std::panic::set_hook(Box::new(console_error_panic_hook::hook));

    // Web: ブラウザコンソールにログ出力
    console_log::init_with_level(log::Level::Info).expect("Could not initialize logger");

    let event_loop = EventLoop::new().unwrap();
    let app = App::new();

    // Web: spawn_app() はノンブロッキング
    // → 制御をブラウザに返し、イベント発生時にコールバック
    // → run_app() は使えない（ブロッキングするとブラウザがフリーズ）
    event_loop.spawn_app(app);
}

/// WASMエントリーポイント
/// HTMLの <script type="module"> から自動的に呼ばれる
#[wasm_bindgen(start)]
pub fn wasm_main() {
    run();
}
