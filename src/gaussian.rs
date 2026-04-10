use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::ply::RawGaussian;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuGaussian {
    pub center: [f32; 3],
    pub opacity: f32,
    pub scale: [f32; 3],
    pub _pad: f32,
    pub rotation: [f32; 4],
    pub sh_coeffs: [f32; 48],
}

pub struct GaussianScene {
    pub splat_count: u32,
    pub splat_buffer: wgpu::Buffer,
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl GaussianScene {
    pub fn from_raw(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        raw: &[RawGaussian],
    ) -> Result<Self> {
        let mut bbox_min = Vec3::splat(f32::INFINITY);
        let mut bbox_max = Vec3::splat(f32::NEG_INFINITY);

        let gpu_gaussians: Vec<GpuGaussian> = raw
            .iter()
            .map(|g| {
                // Keep data in native COLMAP coordinates (X-right, Y-down, Z-forward).
                // The camera adapts to this convention instead.
                let pos = Vec3::from(g.position);
                bbox_min = bbox_min.min(pos);
                bbox_max = bbox_max.max(pos);

                let q = glam::Vec4::from(g.rotation).normalize();

                // SH coefficients: DC first (3), then rest (45)
                let mut sh_coeffs = [0.0f32; 48];
                sh_coeffs[0] = g.sh_dc[0];
                sh_coeffs[1] = g.sh_dc[1];
                sh_coeffs[2] = g.sh_dc[2];
                sh_coeffs[3..48].copy_from_slice(&g.sh_rest);

                GpuGaussian {
                    center: pos.into(),
                    opacity: sigmoid(g.opacity),
                    scale: [g.scale[0].exp(), g.scale[1].exp(), g.scale[2].exp()],
                    _pad: 0.0,
                    rotation: q.into(),
                    sh_coeffs,
                }
            })
            .collect();

        let splat_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian splat buffer"),
            size: (gpu_gaussians.len() * std::mem::size_of::<GpuGaussian>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        queue.write_buffer(&splat_buffer, 0, bytemuck::cast_slice(&gpu_gaussians));

        log::info!(
            "Scene: {} splats, bbox [{:.2}, {:.2}, {:.2}] to [{:.2}, {:.2}, {:.2}]",
            gpu_gaussians.len(),
            bbox_min.x, bbox_min.y, bbox_min.z,
            bbox_max.x, bbox_max.y, bbox_max.z,
        );

        Ok(Self {
            splat_count: gpu_gaussians.len() as u32,
            splat_buffer,
            bbox_min,
            bbox_max,
        })
    }

    pub fn center(&self) -> Vec3 {
        (self.bbox_min + self.bbox_max) * 0.5
    }

    pub fn radius(&self) -> f32 {
        (self.bbox_max - self.bbox_min).length() * 0.5
    }
}
