//! The occlusion pass. It scans the depth copy around each pixel for what blocks the dome's
//! light, leaving each pixel's slices in the target for shading.

use ash::vk;

use crate::gpu;
use crate::target::Target;
use crate::view::View;

/// Must match `Occlusion` in `shaders/view.slang`.
pub const BYTES_PER_PIXEL: u64 = 52;

pub struct Occlusion {
    // The owner's device table. The owner's device outlives this, by field order.
    device: ash::Device,
    compute: gpu::Compute,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    view: vk::DeviceAddress,
    first: u32,
    count: u32,
    stride: u32,
    unused: u32,
}

impl Occlusion {
    pub fn new(device: &gpu::Device, spirv: &[u32]) -> Result<Self, String> {
        let compute = gpu::Compute::new(device, spirv, c"cs", size_of::<Push>())?;
        Ok(Self {
            device: device.raw.clone(),
            compute,
        })
    }

    /// Call after the depth copy, before shading.
    pub fn record(&self, cb: vk::CommandBuffer, target: &Target, view: &View) {
        let pixels = 0..target.width * target.height;
        (self.compute).record(cb, &[pixels], |first, count, stride| Push {
            view: view.constants(),
            first,
            count,
            stride,
            unused: 0,
        });
        let scanned = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ);
        // SAFETY: the command buffer is recording outside a render pass.
        unsafe {
            self.device.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().memory_barriers(&[scanned]),
            )
        };
    }
}
