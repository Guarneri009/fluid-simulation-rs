//! プラットフォーム固有のコード
//!
//! このモジュールはコンパイル時に適切なプラットフォーム用コードを選択します。
//! - ネイティブ (macOS/Windows/Linux): native.rs
//! - Web (WASM): web.rs

#[cfg(not(target_arch = "wasm32"))]
mod native;

#[cfg(target_arch = "wasm32")]
mod web;

#[cfg(not(target_arch = "wasm32"))]
pub use native::run;

#[cfg(target_arch = "wasm32")]
pub use web::run;

#[cfg(target_arch = "wasm32")]
pub use web::wasm_main;
