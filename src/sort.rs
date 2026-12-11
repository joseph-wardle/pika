//! A stable radix sort on the GPU of 64-bit keys carrying 32-bit values, `shaders/sort.slang`.

use ash::vk;

use crate::gpu;

/// Items a group sorts. Must match `shaders/sort.slang`.
const TILE: u32 = 4096;
const DIGITS: u32 = 256;
const LANES: u32 = 64;

/// Must match `Push` in `shaders/sort.slang`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    count: u32,
    tiles: u32,
    shift: u32,
    unused: u32,
    keys: vk::DeviceAddress,
    values: vk::DeviceAddress,
    sorted_keys: vk::DeviceAddress,
    sorted_values: vk::DeviceAddress,
    table: vk::DeviceAddress,
}

/// Keys and values, each in two buffers of the same size: the first holds the input, the second
/// the passes between.
pub struct Pairs {
    pub keys: [vk::DeviceAddress; 2],
    pub values: [vk::DeviceAddress; 2],
    /// `table_bytes` of them.
    pub table: vk::DeviceAddress,
}

/// The bytes of the table sorting `count` items needs.
pub fn table_bytes(count: u32) -> u64 {
    u64::from(DIGITS * (count.div_ceil(TILE) + 1)) * 4
}

pub struct Sort {
    // The owner's device table. The owner's device outlives this, by field order.
    device: ash::Device,
    histogram: gpu::Compute,
    offsets: gpu::Compute,
    scatter: gpu::Compute,
}

impl Sort {
    pub fn new(device: &gpu::Device, spirv: &[u32]) -> Result<Self, String> {
        let compute = |name| gpu::Compute::new(device, spirv, name, size_of::<Push>());
        Ok(Self {
            device: device.raw.clone(),
            histogram: compute(c"histogram")?,
            offsets: compute(c"offsets")?,
            scatter: compute(c"scatter")?,
        })
    }

    /// Records the first `count` pairs sorted by their keys' low `bits`, outside a render pass,
    /// and returns which of the pairs' buffers holds them. The caller orders the writes before.
    pub fn record(&self, cb: vk::CommandBuffer, pairs: &Pairs, count: u32, bits: u32) -> usize {
        let tiles = count.div_ceil(TILE);
        let passes = bits.div_ceil(8);
        for pass in 0..passes {
            let (from, to) = ((pass % 2) as usize, (1 - pass % 2) as usize);
            let push = Push {
                count,
                tiles,
                shift: pass * 8,
                unused: 0,
                keys: pairs.keys[from],
                values: pairs.values[from],
                sorted_keys: pairs.keys[to],
                sorted_values: pairs.values[to],
                table: pairs.table,
            };
            let push = |_, _, _| push;
            // A group a tile, or a digit.
            let tiled = 0..tiles * LANES;
            let digits = 0..DIGITS * LANES;
            self.histogram
                .record(cb, std::slice::from_ref(&tiled), push);
            self.barrier(cb);
            self.offsets.record(cb, std::slice::from_ref(&digits), push);
            self.barrier(cb);
            self.scatter.record(cb, std::slice::from_ref(&tiled), push);
            self.barrier(cb);
        }
        (passes % 2) as usize
    }

    fn barrier(&self, cb: vk::CommandBuffer) {
        let written = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )];
        let info = vk::DependencyInfo::default().memory_barriers(&written);
        // SAFETY: the command buffer is recording outside a render pass.
        unsafe { self.device.cmd_pipeline_barrier2(cb, &info) };
    }
}
