// GPU Bitonic Sort for (key, value) pairs
// Dispatched multiple times with different parameters to perform the full sort

struct SortUniforms {
    block_size: u32,    // current block size (powers of 2)
    sub_block: u32,     // current sub-block within merge step
    count: u32,         // total number of entries
    _pad: u32,
}

struct Entry {
    key: u32,
    value: u32,
}

@group(0) @binding(0) var<uniform> params: SortUniforms;
@group(0) @binding(1) var<storage, read_write> entries: array<Entry>;

@compute @workgroup_size(256)
fn sort_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.count {
        return;
    }

    let block = params.block_size;
    let sub = params.sub_block;

    // Compute partner index for this comparison
    let half = sub >> 1u;
    let partner = i ^ half;

    // Only the lower-indexed thread in each pair does the swap
    if partner <= i || partner >= params.count {
        return;
    }

    // Determine sort direction: ascending within each block
    let ascending = ((i / block) & 1u) == 0u;

    let a = entries[i];
    let b = entries[partner];

    let should_swap = (ascending && a.key > b.key) || (!ascending && a.key < b.key);

    if should_swap {
        entries[i] = b;
        entries[partner] = a;
    }
}
