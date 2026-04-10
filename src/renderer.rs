use bytemuck::{Pod, Zeroable};

use crate::gaussian::GaussianScene;
use crate::sort::GpuSorter;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawIndirect {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

pub struct SplatRenderer {
    preprocess_pipeline: wgpu::ComputePipeline,
    preprocess_bind_group_layout: wgpu::BindGroupLayout,
    render_pipeline: wgpu::RenderPipeline,
    render_bind_group_layout: wgpu::BindGroupLayout,
    sorter: GpuSorter,
}

pub struct SceneGpuResources {
    pub entry_buffer: wgpu::Buffer,
    pub draw_indirect_buffer: wgpu::Buffer,
    pub entry_count_buffer: wgpu::Buffer,
    pub preprocess_bind_group: wgpu::BindGroup,
    pub render_bind_group: wgpu::BindGroup,
    pub splat_count: u32,
}

impl SplatRenderer {
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let sorter = GpuSorter::new(device);

        // Preprocess bind group layout (group 0 = camera, so this is separate group)
        let preprocess_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("preprocess bind group layout"),
                entries: &[
                    // binding 0: camera uniforms (in group 0, handled by camera_bind_group_layout)
                    // Here we define group 1 bindings:
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        // Preprocess compute pipeline
        // The shader uses: @group(0) camera, @group(0) @binding(1..4) for gaussians, entries, draw_indirect, entry_count
        // Let's reorganize: group 0 = all preprocess bindings (camera + scene data)
        let preprocess_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("preprocess shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/preprocess.wgsl").into()),
        });

        let preprocess_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("preprocess pipeline layout"),
                bind_group_layouts: &[
                    Some(camera_bind_group_layout),
                    Some(&preprocess_bind_group_layout),
                ],
                immediate_size: 0,
            });

        let preprocess_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("preprocess pipeline"),
                layout: Some(&preprocess_pipeline_layout),
                module: &preprocess_shader,
                entry_point: Some("preprocess"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Render pipeline
        let render_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("render bind group layout"),
                entries: &[
                    // sorted entries
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // gaussians
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat render shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/splat_render_sorted.wgsl").into(),
            ),
        });

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("splat render pipeline layout"),
                bind_group_layouts: &[
                    Some(camera_bind_group_layout),
                    Some(&render_bind_group_layout),
                ],
                immediate_size: 0,
            });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splat render pipeline (sorted)"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::DstAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: Some(wgpu::IndexFormat::Uint32),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            preprocess_pipeline,
            preprocess_bind_group_layout,
            render_pipeline,
            render_bind_group_layout,
            sorter,
        }
    }

    pub fn create_scene_resources(
        &self,
        device: &wgpu::Device,
        scene: &GaussianScene,
    ) -> SceneGpuResources {
        let max_entries = scene.splat_count as u64;

        let entry_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("entry buffer"),
            size: max_entries * 8, // 2x u32 per entry
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let draw_indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("draw indirect buffer"),
            size: 16, // DrawIndirect: 4x u32
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let entry_count_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("entry count buffer"),
            size: 4, // single atomic u32
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let preprocess_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("preprocess bind group"),
            layout: &self.preprocess_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene.splat_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: entry_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: draw_indirect_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: entry_count_buffer.as_entire_binding(),
                },
            ],
        });

        let render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render bind group (sorted)"),
            layout: &self.render_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: entry_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.splat_buffer.as_entire_binding(),
                },
            ],
        });

        SceneGpuResources {
            entry_buffer,
            draw_indirect_buffer,
            entry_count_buffer,
            preprocess_bind_group,
            render_bind_group,
            splat_count: scene.splat_count,
        }
    }

    pub fn render_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
        camera_bind_group: &wgpu::BindGroup,
        resources: &SceneGpuResources,
    ) {
        // Reset counters and zero entry buffer so unused slots sort to the end
        queue.write_buffer(
            &resources.draw_indirect_buffer,
            0,
            bytemuck::cast_slice(&[DrawIndirect {
                vertex_count: 4,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }]),
        );
        queue.write_buffer(&resources.entry_count_buffer, 0, &[0u8; 4]);
        // Initialize entries with key=0xFFFFFFFF so unused entries sort to the end
        // Each entry is 8 bytes: key (u32) + value (u32)
        let mut init_buf = vec![0u8; resources.splat_count as usize * 8];
        for i in 0..resources.splat_count as usize {
            let offset = i * 8;
            init_buf[offset..offset + 4].copy_from_slice(&0xFFFFFFFFu32.to_le_bytes());
        }
        queue.write_buffer(&resources.entry_buffer, 0, &init_buf);

        // Pass 1: Preprocess — project Gaussians, frustum cull, generate sort keys
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("preprocess"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.preprocess_pipeline);
            pass.set_bind_group(0, camera_bind_group, &[]);
            pass.set_bind_group(1, &resources.preprocess_bind_group, &[]);
            let workgroups = (resources.splat_count + 255) / 256;
            pass.dispatch_workgroups(workgroups, 1, 1);
        }

        // Pass 2: Sort entries by depth
        // Note: We use splat_count as upper bound since we can't read back the actual count
        // The sort handles entries beyond actual count gracefully (they stay as zeros at the end)
        self.sorter
            .sort(encoder, device, queue, &resources.entry_buffer, resources.splat_count);

        // Pass 3: Render sorted splats
        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splat render pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });

            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, camera_bind_group, &[]);
            render_pass.set_bind_group(1, &resources.render_bind_group, &[]);
            render_pass.draw_indirect(&resources.draw_indirect_buffer, 0);
        }
    }
}
