struct CameraUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    _pad0: f32,
    viewport: vec2<f32>,
    focal: vec2<f32>,
}

struct Gaussian {
    center: vec3<f32>,
    opacity: f32,
    scale: vec3<f32>,
    _pad: f32,
    rotation: vec4<f32>,
    sh_coeffs: array<f32, 48>,
}

struct Entry {
    key: u32,
    value: u32,
}

struct DrawIndirect {
    vertex_count: atomic<u32>,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> camera: CameraUniforms;
@group(1) @binding(0) var<storage, read> gaussians: array<Gaussian>;
@group(1) @binding(1) var<storage, read_write> entries: array<Entry>;
@group(1) @binding(2) var<storage, read_write> draw_indirect: DrawIndirect;
@group(1) @binding(3) var<storage, read_write> entry_count: array<atomic<u32>, 1>;

fn depth_to_sort_key(depth: f32) -> u32 {
    // Convert float to uint that sorts correctly via unsigned comparison.
    let bits = bitcast<u32>(depth);
    var key: u32;
    if (bits & 0x80000000u) != 0u {
        key = bits ^ 0xFFFFFFFFu;
    } else {
        key = bits ^ 0x80000000u;
    }
    // Ascending sort = front-to-back (closest first).
    // The "under" blend operator (src=DstAlpha, dst=One) composites front-to-back.
    // Unused entries are initialized with key=0xFFFFFFFF, which sorts to the end.
    return key;
}

@compute @workgroup_size(256)
fn preprocess(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = arrayLength(&gaussians);
    if idx >= total {
        return;
    }

    let g = gaussians[idx];

    // Project to view space
    let center_view = (camera.view * vec4<f32>(g.center, 1.0)).xyz;

    // Behind camera (right-handed: Z < 0 is in front)
    if center_view.z > -0.1 {
        return;
    }

    // Clip space frustum cull
    let clip = camera.view_proj * vec4<f32>(g.center, 1.0);
    let ndc = clip.xyz / clip.w;
    let margin = 1.5;
    if ndc.x < -margin || ndc.x > margin || ndc.y < -margin || ndc.y > margin {
        return;
    }

    // Allocate entry slot
    let slot = atomicAdd(&entry_count[0], 1u);

    entries[slot].key = depth_to_sort_key(-center_view.z);
    entries[slot].value = idx;

    // Update indirect draw count
    atomicMax(&draw_indirect.instance_count, slot + 1u);
}
