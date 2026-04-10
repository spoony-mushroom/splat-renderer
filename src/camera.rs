use std::collections::HashSet;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CameraUniforms {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    pub _pad0: f32,
    pub viewport: [f32; 2],
    pub focal: [f32; 2],
}

#[derive(Clone, Copy, PartialEq)]
pub enum CameraMode {
    Orbit,
    Fly,
}

pub struct Camera {
    // Shared orientation
    pub yaw: f32,
    pub pitch: f32,

    // Projection
    pub fov_y: f32,
    pub aspect: f32,
    pub z_near: f32,
    pub z_far: f32,

    // Orbit state
    pub target: Vec3,
    pub distance: f32,

    // Fly state
    pub position: Vec3,
    pub move_speed: f32,

    // Mode
    pub mode: CameraMode,

    // Input state
    is_rotating: bool,
    is_panning: bool,
    is_mouse_looking: bool,
    last_mouse: Option<(f64, f64)>,
    keys_held: HashSet<KeyCode>,
}

impl Camera {
    pub fn new(aspect: f32) -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.3,
            fov_y: 60.0_f32.to_radians(),
            aspect,
            z_near: 0.1,
            z_far: 10000.0,
            target: Vec3::ZERO,
            distance: 5.0,
            position: Vec3::ZERO,
            move_speed: 5.0,
            mode: CameraMode::Orbit,
            is_rotating: false,
            is_panning: false,
            is_mouse_looking: false,
            last_mouse: None,
            keys_held: HashSet::new(),
        }
    }

    /// Forward direction from yaw/pitch (used by fly mode)
    fn forward(&self) -> Vec3 {
        Vec3::new(
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.cos(),
        )
        .normalize()
    }

    /// Right direction (perpendicular to forward on the horizontal plane)
    fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize()
    }

    /// Eye position for orbit mode
    fn orbit_eye(&self) -> Vec3 {
        self.target + self.forward() * self.distance
    }

    pub fn eye(&self) -> Vec3 {
        match self.mode {
            CameraMode::Orbit => self.orbit_eye(),
            CameraMode::Fly => self.position,
        }
    }

    fn model_matrix() -> Mat4 {
        Mat4::from_rotation_x(std::f32::consts::PI)
    }

    pub fn view_matrix(&self) -> Mat4 {
        let model = Self::model_matrix();
        match self.mode {
            CameraMode::Orbit => {
                Mat4::look_at_rh(self.orbit_eye(), self.target, Vec3::Y) * model
            }
            CameraMode::Fly => {
                // forward() points from target toward eye (offset direction),
                // so look in -forward to face the scene
                let look_target = self.position - self.forward();
                Mat4::look_at_rh(self.position, look_target, Vec3::Y) * model
            }
        }
    }

    pub fn proj_matrix(&self) -> Mat4 {
        Mat4::perspective_rh(self.fov_y, self.aspect, self.z_near, self.z_far)
    }

    pub fn uniforms(&self, width: f32, height: f32) -> CameraUniforms {
        let view = self.view_matrix();
        let proj = self.proj_matrix();
        let view_proj = proj * view;

        let fy = height / (2.0 * (self.fov_y / 2.0).tan());
        let fx = width / (2.0 * (self.fov_y * self.aspect / 2.0).tan());

        // Camera position in the rotated world frame (model matrix flips Y and Z)
        let eye = self.eye();
        let rotated_eye = Self::model_matrix().transform_point3(eye);

        CameraUniforms {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: rotated_eye.into(),
            _pad0: 0.0,
            viewport: [width, height],
            focal: [fx, fy],
        }
    }

    /// Apply fly-mode movement from held keys. Call once per frame.
    pub fn update(&mut self, dt: f32) {
        if self.mode != CameraMode::Fly {
            return;
        }

        let forward = self.forward();
        let right = self.right();
        let speed = self.move_speed * dt;

        let mut movement = Vec3::ZERO;
        if self.keys_held.contains(&KeyCode::KeyW) {
            movement -= forward * speed; // forward is away from view target, so negate
        }
        if self.keys_held.contains(&KeyCode::KeyS) {
            movement += forward * speed;
        }
        if self.keys_held.contains(&KeyCode::KeyA) {
            movement += right * speed;
        }
        if self.keys_held.contains(&KeyCode::KeyD) {
            movement -= right * speed;
        }
        if self.keys_held.contains(&KeyCode::KeyE) {
            movement += Vec3::Y * speed;
        }
        if self.keys_held.contains(&KeyCode::KeyQ) {
            movement -= Vec3::Y * speed;
        }

        self.position += movement;
    }

    pub fn process_event(&mut self, event: &WindowEvent) -> bool {
        match event {
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    let pressed = event.state == ElementState::Pressed;

                    // Tab toggles mode
                    if key == KeyCode::Tab && pressed && !event.repeat {
                        match self.mode {
                            CameraMode::Orbit => {
                                self.position = self.orbit_eye();
                                self.mode = CameraMode::Fly;
                                log::info!("Switched to Fly camera (move_speed={:.1})", self.move_speed);
                            }
                            CameraMode::Fly => {
                                self.target = self.position - self.forward() * self.distance;
                                self.mode = CameraMode::Orbit;
                                log::info!("Switched to Orbit camera");
                            }
                        }
                        return true;
                    }

                    // Track WASD/QE
                    if matches!(
                        key,
                        KeyCode::KeyW
                            | KeyCode::KeyA
                            | KeyCode::KeyS
                            | KeyCode::KeyD
                            | KeyCode::KeyQ
                            | KeyCode::KeyE
                    ) {
                        if pressed {
                            self.keys_held.insert(key);
                        } else {
                            self.keys_held.remove(&key);
                        }
                        return self.mode == CameraMode::Fly;
                    }
                }
                false
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = *state == ElementState::Pressed;
                match button {
                    MouseButton::Left => {
                        self.is_rotating = pressed;
                        if !pressed {
                            self.last_mouse = None;
                        }
                        true
                    }
                    MouseButton::Middle => {
                        self.is_panning = pressed;
                        if !pressed {
                            self.last_mouse = None;
                        }
                        true
                    }
                    MouseButton::Right => {
                        self.is_mouse_looking = pressed;
                        if !pressed {
                            self.last_mouse = None;
                        }
                        true
                    }
                    _ => false,
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x, position.y);
                if let Some((lx, ly)) = self.last_mouse {
                    let dx = (x - lx) as f32;
                    let dy = (y - ly) as f32;

                    // Orbit rotation (left drag in orbit mode)
                    if self.is_rotating && self.mode == CameraMode::Orbit {
                        self.yaw -= dx * 0.005;
                        self.pitch += dy * 0.005;
                        self.pitch = self.pitch.clamp(
                            -std::f32::consts::FRAC_PI_2 + 0.01,
                            std::f32::consts::FRAC_PI_2 - 0.01,
                        );
                    }

                    // Orbit pan (middle drag in orbit mode)
                    if self.is_panning && self.mode == CameraMode::Orbit {
                        let view = self.view_matrix();
                        let right = Vec3::new(view.col(0).x, view.col(1).x, view.col(2).x);
                        let up = Vec3::new(view.col(0).y, view.col(1).y, view.col(2).y);
                        let pan_speed = self.distance * 0.002;
                        self.target -= right * dx * pan_speed;
                        self.target += up * dy * pan_speed;
                    }

                    // Fly mouse look (right drag in fly mode)
                    if self.is_mouse_looking && self.mode == CameraMode::Fly {
                        self.yaw -= dx * 0.003;
                        self.pitch -= dy * 0.003;
                        self.pitch = self.pitch.clamp(
                            -std::f32::consts::FRAC_PI_2 + 0.01,
                            std::f32::consts::FRAC_PI_2 - 0.01,
                        );
                    }
                }
                self.last_mouse = Some((x, y));
                self.is_rotating || self.is_panning || self.is_mouse_looking
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.01,
                };
                match self.mode {
                    CameraMode::Orbit => {
                        self.distance *= (-scroll * 0.1).exp();
                        self.distance = self.distance.clamp(0.01, 100000.0);
                    }
                    CameraMode::Fly => {
                        self.move_speed *= (scroll * 0.1).exp();
                        self.move_speed = self.move_speed.clamp(0.1, 10000.0);
                    }
                }
                true
            }
            _ => false,
        }
    }
}
