use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SortUniforms {
    block_size: u32,
    sub_block: u32,
    count: u32,
    _pad: u32,
}

const UNIFORM_ALIGN: u64 = 256; // min_uniform_buffer_offset_alignment

pub struct GpuSorter {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

struct SortPlan {
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    steps: Vec<u32>, // dynamic offsets into uniform buffer
    workgroups: u32,
}

impl GpuSorter {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sort shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sort.wgsl").into()),
        });

        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("sort bind group layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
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
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sort pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sort pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("sort_step"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
        }
    }

    fn build_plan(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entry_buffer: &wgpu::Buffer,
        count: u32,
    ) -> SortPlan {
        // Pre-compute all sort steps
        let mut uniforms_data: Vec<u8> = Vec::new();
        let mut offsets: Vec<u32> = Vec::new();

        let uniform_size = std::mem::size_of::<SortUniforms>() as u64;
        let padded_size = ((uniform_size + UNIFORM_ALIGN - 1) / UNIFORM_ALIGN) * UNIFORM_ALIGN;

        let mut block_size = 2u32;
        while block_size <= count.next_power_of_two() {
            let mut sub_block = block_size;
            while sub_block >= 2 {
                let offset = uniforms_data.len() as u32;
                offsets.push(offset);

                let uniform = SortUniforms {
                    block_size,
                    sub_block,
                    count,
                    _pad: 0,
                };

                uniforms_data.extend_from_slice(bytemuck::bytes_of(&uniform));
                // Pad to alignment
                let padding = padded_size as usize - uniform_size as usize;
                uniforms_data.extend(std::iter::repeat(0u8).take(padding));

                sub_block >>= 1;
            }
            block_size <<= 1;
        }

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sort uniforms (all steps)"),
            size: uniforms_data.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buffer, 0, &uniforms_data);

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sort bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buffer,
                        offset: 0,
                        size: Some(std::num::NonZeroU64::new(uniform_size).unwrap()),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: entry_buffer.as_entire_binding(),
                },
            ],
        });

        SortPlan {
            uniform_buffer,
            bind_group,
            steps: offsets,
            workgroups: (count + 255) / 256,
        }
    }

    pub fn sort(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entry_buffer: &wgpu::Buffer,
        count: u32,
    ) {
        if count <= 1 {
            return;
        }

        let plan = self.build_plan(device, queue, entry_buffer, count);

        // All steps in a single compute pass
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("bitonic sort"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);

        for &offset in &plan.steps {
            pass.set_bind_group(0, &plan.bind_group, &[offset]);
            pass.dispatch_workgroups(plan.workgroups, 1, 1);
        }

        // Keep the buffer alive until pass is done
        drop(pass);
        let _ = plan.uniform_buffer;
    }
}
