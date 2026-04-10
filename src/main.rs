mod camera;
mod gaussian;
mod ply;
mod renderer;
mod sort;
mod state;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

use state::GpuState;

struct App {
    state: Option<GpuState>,
    ply_path: Option<PathBuf>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }

        let window_attrs = Window::default_attributes()
            .with_title("Splat Renderer")
            .with_inner_size(winit::dpi::LogicalSize::new(1280, 720));

        let window = Arc::new(
            event_loop
                .create_window(window_attrs)
                .expect("Failed to create window"),
        );

        match pollster::block_on(GpuState::new(window)) {
            Ok(mut state) => {
                if let Some(path) = &self.ply_path {
                    if let Err(e) = state.load_ply(path) {
                        log::error!("Failed to load PLY: {e}");
                    }
                }
                self.state = Some(state);
                log::info!("GPU state initialized");
            }
            Err(e) => {
                log::error!("Failed to initialize GPU state: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        if state.input(&event) {
            return;
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                state.resize(size.width, size.height);
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = state.render() {
                    log::error!("Render error: {e}");
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_ref() {
            state.window.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    env_logger::init();

    let ply_path = std::env::args().nth(1).map(PathBuf::from);
    if let Some(ref p) = ply_path {
        log::info!("Will load PLY: {}", p.display());
    } else {
        eprintln!("Usage: splat-renderer <path-to.ply>");
        eprintln!("No PLY file specified — showing empty scene.");
    }

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App {
        state: None,
        ply_path,
    };
    event_loop.run_app(&mut app)?;

    Ok(())
}
