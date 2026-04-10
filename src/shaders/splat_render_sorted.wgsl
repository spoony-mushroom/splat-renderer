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

@group(0) @binding(0) var<uniform> camera: CameraUniforms;
@group(1) @binding(0) var<storage, read> sorted_entries: array<Entry>;
@group(1) @binding(1) var<storage, read> gaussians: array<Gaussian>;

struct VsOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) conic_and_opacity: vec4<f32>,
    @location(2) center_screen: vec2<f32>,
}

// Spherical harmonics constants
const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_1: f32 = 1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_3: f32 = 1.0925484305920792;
const SH_C2_4: f32 = 0.5462742152960396;
const SH_C3_0: f32 = 0.5900435899266435;
const SH_C3_1: f32 = 2.890611442640554;
const SH_C3_2: f32 = 0.4570457994644658;
const SH_C3_3: f32 = 0.3731763325901154;
const SH_C3_4: f32 = 0.4570457994644658;
const SH_C3_5: f32 = 1.4453057213202769;
const SH_C3_6: f32 = 0.5900435899266435;

// Evaluate spherical harmonics up to degree 3
// sh_coeffs layout: [R0,G0,B0, R1,G1,B1, ..., R15,G15,B15]
// But in the 3DGS convention, DC is first 3 (indices 0,1,2), then rest is interleaved differently:
// sh[0..3] = DC (degree 0)
// sh[3..48] = higher order, stored as: for each of the 15 higher basis functions,
//             3 coefficients (R, G, B) but in the 3DGS format they are stored as:
//             all R coeffs for rest, then all G coeffs, then all B coeffs
// i.e., sh[3..18] = 15 R coefficients, sh[18..33] = 15 G coefficients, sh[33..48] = 15 B coefficients
fn eval_sh(dir: vec3<f32>, sh: array<f32, 48>) -> vec3<f32> {
    // Degree 0
    var color = vec3<f32>(
        SH_C0 * sh[0],
        SH_C0 * sh[1],
        SH_C0 * sh[2],
    );

    let x = dir.x;
    let y = dir.y;
    let z = dir.z;

    // Degree 1 (3 basis functions, coefficients at indices 3..18 for R, 18..33 for G, 33..48 for B)
    // Basis: -y, z, -x
    let sh1_r = -SH_C1 * y * sh[3]  + SH_C1 * z * sh[4]  - SH_C1 * x * sh[5];
    let sh1_g = -SH_C1 * y * sh[18] + SH_C1 * z * sh[19] - SH_C1 * x * sh[20];
    let sh1_b = -SH_C1 * y * sh[33] + SH_C1 * z * sh[34] - SH_C1 * x * sh[35];
    color += vec3<f32>(sh1_r, sh1_g, sh1_b);

    // Degree 2 (5 basis functions)
    let xx = x * x; let yy = y * y; let zz = z * z;
    let xy = x * y; let xz = x * z; let yz = y * z;

    let sh2_r = SH_C2_0 * xy * sh[6] +
                SH_C2_1 * yz * sh[7] +
                SH_C2_2 * (2.0 * zz - xx - yy) * sh[8] +
                SH_C2_3 * xz * sh[9] +
                SH_C2_4 * (xx - yy) * sh[10];
    let sh2_g = SH_C2_0 * xy * sh[21] +
                SH_C2_1 * yz * sh[22] +
                SH_C2_2 * (2.0 * zz - xx - yy) * sh[23] +
                SH_C2_3 * xz * sh[24] +
                SH_C2_4 * (xx - yy) * sh[25];
    let sh2_b = SH_C2_0 * xy * sh[36] +
                SH_C2_1 * yz * sh[37] +
                SH_C2_2 * (2.0 * zz - xx - yy) * sh[38] +
                SH_C2_3 * xz * sh[39] +
                SH_C2_4 * (xx - yy) * sh[40];
    color += vec3<f32>(sh2_r, sh2_g, sh2_b);

    // Degree 3 (7 basis functions)
    let sh3_r = SH_C3_0 * y * (3.0 * xx - yy) * sh[11] +
                SH_C3_1 * xy * z * sh[12] +
                SH_C3_2 * y * (4.0 * zz - xx - yy) * sh[13] +
                SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[14] +
                SH_C3_4 * x * (4.0 * zz - xx - yy) * sh[15] +
                SH_C3_5 * z * (xx - yy) * sh[16] +
                SH_C3_6 * x * (xx - 3.0 * yy) * sh[17];
    let sh3_g = SH_C3_0 * y * (3.0 * xx - yy) * sh[26] +
                SH_C3_1 * xy * z * sh[27] +
                SH_C3_2 * y * (4.0 * zz - xx - yy) * sh[28] +
                SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[29] +
                SH_C3_4 * x * (4.0 * zz - xx - yy) * sh[30] +
                SH_C3_5 * z * (xx - yy) * sh[31] +
                SH_C3_6 * x * (xx - 3.0 * yy) * sh[32];
    let sh3_b = SH_C3_0 * y * (3.0 * xx - yy) * sh[41] +
                SH_C3_1 * xy * z * sh[42] +
                SH_C3_2 * y * (4.0 * zz - xx - yy) * sh[43] +
                SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[44] +
                SH_C3_4 * x * (4.0 * zz - xx - yy) * sh[45] +
                SH_C3_5 * z * (xx - yy) * sh[46] +
                SH_C3_6 * x * (xx - 3.0 * yy) * sh[47];
    color += vec3<f32>(sh3_r, sh3_g, sh3_b);

    return color + 0.5;
}

fn quat_to_mat3(q: vec4<f32>) -> mat3x3<f32> {
    let w = q.x; let x = q.y; let y = q.z; let z = q.w;

    let x2 = x * x; let y2 = y * y; let z2 = z * z;
    let xy = x * y; let xz = x * z; let yz = y * z;
    let wx = w * x; let wy = w * y; let wz = w * z;

    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y2 + z2), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (x2 + y2)),
    );
}

fn compute_cov3d(scale: vec3<f32>, rotation: vec4<f32>) -> mat3x3<f32> {
    let R = quat_to_mat3(rotation);
    let S = mat3x3<f32>(
        vec3<f32>(scale.x, 0.0, 0.0),
        vec3<f32>(0.0, scale.y, 0.0),
        vec3<f32>(0.0, 0.0, scale.z),
    );
    let M = R * S;
    return M * transpose(M);
}

fn compute_cov2d(
    center_view: vec3<f32>,
    cov3d: mat3x3<f32>,
    focal: vec2<f32>,
    view: mat4x4<f32>,
) -> vec3<f32> {
    // In RH view space, z is negative for objects in front.
    // The projection is: u = fx * x / (-z), v = fy * y / (-z)
    // Use positive depth for correct Jacobian signs.
    let tz = -center_view.z;  // positive
    let tz2 = tz * tz;

    // Jacobian of projection from view space to PIXEL coordinates:
    //   px = fx * x / tz + cx        → dpx/dx = fx/tz,   dpx/dz = fx*x/tz²
    //   py = H/2 - fy * y / tz       → dpy/dy = -fy/tz,  dpy/dz = -fy*y/tz²
    // The Y negation accounts for pixel-Y-down vs view-Y-up (RH with up=Y).
    let J = mat3x3<f32>(
        vec3<f32>(focal.x / tz, 0.0, 0.0),
        vec3<f32>(0.0, -focal.y / tz, 0.0),
        vec3<f32>(focal.x * center_view.x / tz2, -focal.y * center_view.y / tz2, 0.0),
    );

    let W = mat3x3<f32>(
        view[0].xyz,
        view[1].xyz,
        view[2].xyz,
    );

    let T = J * W;
    let cov2d = T * cov3d * transpose(T);

    return vec3<f32>(cov2d[0][0] + 0.3, cov2d[0][1], cov2d[1][1] + 0.3);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOutput {
    let entry = sorted_entries[iid];
    let g = gaussians[entry.value];

    // Skip unused entries (key=0xFFFFFFFF means uninitialized, sorted to end)
    if entry.key == 0xFFFFFFFFu {
        var out: VsOutput;
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec3<f32>(0.0);
        out.conic_and_opacity = vec4<f32>(0.0);
        out.center_screen = vec2<f32>(0.0);
        return out;
    }

    let center_view = (camera.view * vec4<f32>(g.center, 1.0)).xyz;
    let clip_pos = camera.view_proj * vec4<f32>(g.center, 1.0);

    // Behind camera (RH: clip_w should be positive for visible)
    if clip_pos.w < 0.1 {
        var out: VsOutput;
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec3<f32>(0.0);
        out.conic_and_opacity = vec4<f32>(0.0);
        out.center_screen = vec2<f32>(0.0);
        return out;
    }

    // 3D covariance from scale and rotation
    let cov3d = compute_cov3d(g.scale, g.rotation);

    // Project to 2D covariance (returns [a, b, c] for [[a,b],[b,c]])
    let cov2d = compute_cov2d(center_view, cov3d, camera.focal, camera.view);
    let a = cov2d.x;
    let b = cov2d.y;
    let c = cov2d.z;

    // Determinant — skip degenerate splats
    let det = a * c - b * b;
    if det <= 0.0 {
        var out: VsOutput;
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.color = vec3<f32>(0.0);
        out.conic_and_opacity = vec4<f32>(0.0);
        out.center_screen = vec2<f32>(0.0);
        return out;
    }

    // Conic = inverse of 2D covariance (for fragment Gaussian evaluation)
    let conic = vec3<f32>(c / det, -b / det, a / det);

    // Eigenvalues for bounding quad radius (3-sigma)
    let mid = 0.5 * (a + c);
    let diff = 0.5 * sqrt(max((a - c) * (a - c) + 4.0 * b * b, 0.0));
    let lambda_max = mid + diff;
    let radius = ceil(3.0 * sqrt(lambda_max));

    // Quad vertex offset
    let quad_x = f32(vid & 1u) * 2.0 - 1.0;
    let quad_y = f32((vid >> 1u) & 1u) * 2.0 - 1.0;

    // Offset in clip space by radius pixels
    var pos = clip_pos;
    pos.x += quad_x * radius * 2.0 / camera.viewport.x * clip_pos.w;
    pos.y += quad_y * radius * 2.0 / camera.viewport.y * clip_pos.w;

    // View-dependent color from spherical harmonics
    let view_dir = normalize(g.center - camera.camera_pos);
    let color = eval_sh(view_dir, g.sh_coeffs);

    // Screen-space center (pixel coords, Y=0 at top to match @builtin(position))
    let ndc = clip_pos.xy / clip_pos.w;
    let screen_center = (ndc * 0.5 + 0.5) * camera.viewport;
    let center_px = vec2<f32>(screen_center.x, camera.viewport.y - screen_center.y);

    var out: VsOutput;
    out.position = pos;
    out.color = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    out.conic_and_opacity = vec4<f32>(conic.x, conic.y, conic.z, g.opacity);
    out.center_screen = center_px;
    return out;
}

@fragment
fn fs_main(in: VsOutput) -> @location(0) vec4<f32> {
    let d = in.position.xy - in.center_screen;
    let power = -0.5 * (in.conic_and_opacity.x * d.x * d.x
                       + 2.0 * in.conic_and_opacity.y * d.x * d.y
                       + in.conic_and_opacity.z * d.y * d.y);

    if power > 0.0 {
        discard;
    }

    let alpha = min(exp(power) * in.conic_and_opacity.w, 0.99);
    if alpha < 1.0 / 255.0 {
        discard;
    }

    return vec4<f32>(in.color * alpha, alpha);
}
