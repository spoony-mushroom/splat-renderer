use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use anyhow::{bail, Context, Result};

pub struct RawGaussian {
    pub position: [f32; 3],
    pub sh_dc: [f32; 3],
    pub sh_rest: [f32; 45],
    pub opacity: f32,
    pub scale: [f32; 3],
    pub rotation: [f32; 4],
}

struct PlyHeader {
    vertex_count: usize,
    properties: Vec<String>,
    stride: usize,
}

fn parse_header(reader: &mut BufReader<File>) -> Result<PlyHeader> {
    let mut line = String::new();

    // First line must be "ply"
    reader.read_line(&mut line)?;
    if line.trim() != "ply" {
        bail!("Not a PLY file");
    }

    // Second line: format
    line.clear();
    reader.read_line(&mut line)?;
    if !line.trim().starts_with("format binary_little_endian") {
        bail!("Only binary_little_endian PLY files are supported, got: {}", line.trim());
    }

    let mut vertex_count = 0usize;
    let mut properties = Vec::new();
    let mut in_vertex_element = false;

    loop {
        line.clear();
        reader.read_line(&mut line)?;
        let trimmed = line.trim();

        if trimmed == "end_header" {
            break;
        }

        if trimmed.starts_with("element vertex") {
            vertex_count = trimmed
                .split_whitespace()
                .nth(2)
                .context("Missing vertex count")?
                .parse()
                .context("Invalid vertex count")?;
            in_vertex_element = true;
        } else if trimmed.starts_with("element ") {
            in_vertex_element = false;
        } else if trimmed.starts_with("property") && in_vertex_element {
            // "property float x" or "property float32 x"
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() >= 3 {
                properties.push(parts[2].to_string());
            }
        }
    }

    // All properties are float (4 bytes) in 3DGS PLY files
    let stride = properties.len() * 4;

    Ok(PlyHeader {
        vertex_count,
        properties,
        stride,
    })
}

pub fn load_ply(path: &Path) -> Result<Vec<RawGaussian>> {
    let file = File::open(path).context("Failed to open PLY file")?;
    let mut reader = BufReader::new(file);

    let header = parse_header(&mut reader)?;
    log::info!(
        "PLY: {} vertices, {} properties per vertex, {} bytes stride",
        header.vertex_count,
        header.properties.len(),
        header.stride,
    );

    // Build property name -> index map
    let prop_map: HashMap<&str, usize> = header
        .properties
        .iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), i))
        .collect();

    let get_idx = |name: &str| -> Result<usize> {
        prop_map
            .get(name)
            .copied()
            .with_context(|| format!("Missing property: {name}"))
    };

    // Resolve required property indices
    let idx_x = get_idx("x")?;
    let idx_y = get_idx("y")?;
    let idx_z = get_idx("z")?;
    let idx_opacity = get_idx("opacity")?;
    let idx_scale: [usize; 3] = [get_idx("scale_0")?, get_idx("scale_1")?, get_idx("scale_2")?];
    let idx_rot: [usize; 4] = [
        get_idx("rot_0")?,
        get_idx("rot_1")?,
        get_idx("rot_2")?,
        get_idx("rot_3")?,
    ];
    let idx_dc: [usize; 3] = [
        get_idx("f_dc_0")?,
        get_idx("f_dc_1")?,
        get_idx("f_dc_2")?,
    ];

    // SH rest coefficients (optional — might not all be present)
    let mut idx_rest = [None; 45];
    for i in 0..45 {
        let name = format!("f_rest_{i}");
        idx_rest[i] = prop_map.get(name.as_str()).copied();
    }

    // Read all binary data
    let total_bytes = header.vertex_count * header.stride;
    let mut data = vec![0u8; total_bytes];
    reader.read_exact(&mut data)?;

    let mut gaussians = Vec::with_capacity(header.vertex_count);

    for i in 0..header.vertex_count {
        let offset = i * header.stride;
        let floats: &[f32] = bytemuck::cast_slice(&data[offset..offset + header.stride]);

        let mut sh_rest = [0.0f32; 45];
        for (j, idx) in idx_rest.iter().enumerate() {
            if let Some(idx) = idx {
                sh_rest[j] = floats[*idx];
            }
        }

        gaussians.push(RawGaussian {
            position: [floats[idx_x], floats[idx_y], floats[idx_z]],
            sh_dc: [floats[idx_dc[0]], floats[idx_dc[1]], floats[idx_dc[2]]],
            sh_rest,
            opacity: floats[idx_opacity],
            scale: [
                floats[idx_scale[0]],
                floats[idx_scale[1]],
                floats[idx_scale[2]],
            ],
            rotation: [
                floats[idx_rot[0]],
                floats[idx_rot[1]],
                floats[idx_rot[2]],
                floats[idx_rot[3]],
            ],
        });
    }

    log::info!("Loaded {} Gaussians from {}", gaussians.len(), path.display());
    Ok(gaussians)
}
