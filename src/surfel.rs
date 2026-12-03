//! The surfels: points on the static meshes, captured for the bake into a reserve held for the
//! session, as the shadow pool is, so textures never see the bake come and go. Lists along a
//! direction link each to its neighbours along it.

use std::collections::BTreeSet;

use ash::vk;

use crate::geometry::{Addresses, Geometry};
use crate::gpu::{self, Buffer};
use crate::grid::Grid;

/// Must match `Surfel` in `shaders/surfel.slang`.
const BYTES: u64 = 24;
/// 96 MB.
pub const RESERVE: u32 = 1 << 22;
/// Surfels across a probe cell, a hypothesis to measure on ALab.
const PER_CELL: f32 = 4.0;
/// Vulkan's least `maxFramebufferWidth`, which a capture's side must fit.
const SIDE: u32 = 4096;
/// A coarsened capture's room for rasterising a little unevenly.
const MARGIN: f32 = 1.05;

/// Must match `Push` in `shaders/surfel.slang`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    low: [f32; 3],
    spacing: f32,
    high: [f32; 3],
    axis: u32,
    extent: [u32; 2],
    reserve: u32,
    unused: u32,
    points: vk::DeviceAddress,
    normals: vk::DeviceAddress,
    smooth: vk::DeviceAddress,
    vertices: vk::DeviceAddress,
    instances: vk::DeviceAddress,
    surfels: vk::DeviceAddress,
    count: vk::DeviceAddress,
}

#[derive(PartialEq)]
enum State {
    Due,
    /// Recorded, with the count still to read.
    Counting,
    Held,
}

pub struct Surfels {
    // A copy of the owner's device table. The owner's device outlives this, by field order.
    device: ash::Device,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// Allocated by the first capture.
    reserve: Option<Buffer>,
    /// The static meshes' draws, written by the host.
    records: Option<Buffer>,
    count: Buffer,
    grid: Option<Grid>,
    meshes: BTreeSet<u64>,
    spacing: f32,
    state: State,
    /// How many the reserve holds.
    pub held: u32,
    warned: bool,
}

impl Surfels {
    pub fn new(device: &gpu::Device, spirv: &[u32]) -> Result<Self, String> {
        let d = &device.raw;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let count =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .size(size_of::<Push>() as u32)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
        let mut s = Self {
            device: d.clone(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            reserve: None,
            records: None,
            count: Buffer::host(device, 4, count, host)?,
            grid: None,
            meshes: BTreeSet::new(),
            spacing: 0.0,
            state: State::Held,
            held: 0,
            warned: false,
        };
        // SAFETY: the device is alive and `layout_info` outlives the call.
        s.layout = unsafe { d.create_pipeline_layout(&layout_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout failed: {e}"))?;
        let module_info = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: the device is alive and `module_info` outlives the call.
        let module = unsafe { d.create_shader_module(&module_info, None) }
            .map_err(|e| format!("vkCreateShaderModule failed: {e}"))?;
        let depth = vk::PipelineDepthStencilStateCreateInfo::default();
        let built = gpu::graphics(
            d,
            s.layout,
            module,
            [c"vs", c"fs"],
            &[],
            vk::Format::UNDEFINED,
            depth,
        );
        // SAFETY: the pipeline is built, so nothing uses the shader module any more.
        unsafe { d.destroy_shader_module(module, None) };
        s.pipeline = built?;
        Ok(s)
    }

    /// Captures `meshes` over `grid` and a cell past it next, at `PER_CELL` across a cell unless a
    /// side would pass `SIDE`.
    pub fn restart(&mut self, grid: Option<Grid>, meshes: BTreeSet<u64>) {
        let most = grid.map_or(0, |g| g.cells.into_iter().max().unwrap_or(0) + 2);
        self.spacing = grid.map_or(0.0, |g| {
            g.cell * f32::max(1.0 / PER_CELL, most as f32 / SIDE as f32)
        });
        self.grid = grid;
        self.meshes = meshes;
        self.held = 0;
        self.state = match grid {
            Some(_) => State::Due,
            None => State::Held,
        };
    }

    /// Whether the surfels held are the static scene's.
    pub fn settled(&self) -> bool {
        self.state == State::Held
    }

    /// Records a capture if one is due, after the geometry update and outside a render pass. No
    /// GPU work may be pending.
    pub fn capture(
        &mut self,
        device: &gpu::Device,
        cb: vk::CommandBuffer,
        geometry: &Geometry,
        addresses: Option<&Addresses>,
    ) -> Result<(), String> {
        let (State::Due, Some(grid)) = (&self.state, self.grid) else {
            return Ok(());
        };
        let records = geometry.records_of(&self.meshes);
        let (Some(g), false) = (addresses, records.is_empty()) else {
            self.state = State::Held;
            return Ok(());
        };
        let bytes = gpu::bytes(&records);
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let records_buffer = match &mut self.records {
            Some(b) if b.size >= bytes.len() as u64 => b,
            slot => {
                *slot = None;
                let usage = vk::BufferUsageFlags::INDIRECT_BUFFER;
                slot.insert(Buffer::host(device, bytes.len() as u64, usage, host)?)
            }
        };
        records_buffer.bytes()[..bytes.len()].copy_from_slice(bytes);
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let reserve = match &mut self.reserve {
            Some(b) => b,
            slot => slot.insert(Buffer::device_local(
                device,
                RESERVE as u64 * BYTES,
                storage,
            )?),
        };
        self.count.bytes().fill(0);
        // A surface on the grid's face would clip, and probes at its edge see past it.
        let low = grid.origin.map(|o| o - grid.cell);
        let high: [f32; 3] =
            std::array::from_fn(|a| grid.origin[a] + (grid.cells[a] + 1) as f32 * grid.cell);
        // Each axis appends after the last.
        let appended = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
        let d = &self.device;
        for axis in 0..3 {
            // Across the image, then up it, as `turned` in the shader orders them.
            let side = |k: usize| {
                let a = (axis + 1 + k) % 3;
                let length = high[a] - low[a];
                ((length / self.spacing).ceil() as u32).clamp(1, SIDE)
            };
            let extent = [side(0), side(1)];
            let push = Push {
                low,
                spacing: self.spacing,
                high,
                axis: axis as u32,
                extent,
                reserve: RESERVE,
                unused: 0,
                points: g.points,
                normals: g.normals,
                smooth: g.smooth,
                vertices: g.vertices,
                instances: g.instances,
                surfels: reserve.address,
                count: self.count.address,
            };
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: extent[0],
                    height: extent[1],
                },
            };
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent[0] as f32,
                height: extent[1] as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let rendering = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1);
            let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
            let stride = size_of::<vk::DrawIndexedIndirectCommand>() as u32;
            // SAFETY: recording outside a render pass, with handles from this device. Each side is
            // within Vulkan's least framebuffer size, and the records index the geometry's buffers.
            unsafe {
                d.cmd_begin_rendering(cb, &rendering);
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
                d.cmd_set_viewport(cb, 0, &[viewport]);
                d.cmd_set_scissor(cb, 0, &[area]);
                let push = gpu::bytes(std::slice::from_ref(&push));
                d.cmd_push_constants(cb, self.layout, stages, 0, push);
                d.cmd_bind_index_buffer(cb, g.indices, 0, vk::IndexType::UINT32);
                d.cmd_draw_indexed_indirect(
                    cb,
                    records_buffer.raw,
                    0,
                    records.len() as u32,
                    stride,
                );
                d.cmd_end_rendering(cb);
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&[appended]),
                );
            }
        }
        self.state = State::Counting;
        Ok(())
    }

    /// Reads a capture's count after the frame's wait. One past the reserve is captured again
    /// coarser, which leaves the surfels unsettled.
    pub fn read(&mut self) {
        if self.state != State::Counting {
            return;
        }
        let count = u32::from_ne_bytes(self.count.bytes()[..4].try_into().unwrap());
        if count <= RESERVE {
            self.held = count;
            self.state = State::Held;
            return;
        }
        // The count falls with the square of the spacing.
        let coarser = self.spacing * (count as f32 / RESERVE as f32).sqrt() * MARGIN;
        if !self.warned {
            eprintln!(
                "pika: warning: the static scene takes {count} surfels {} apart, and the reserve \
                 holds {RESERVE}; they are spaced {coarser} apart (warned once)",
                self.spacing
            );
            self.warned = true;
        }
        self.spacing = coarser;
        self.state = State::Due;
    }

    pub fn memory(&self) -> gpu::Memory {
        let mut memory = self.count.memory();
        for b in self.reserve.iter().chain(&self.records) {
            memory += b.memory();
        }
        memory
    }
}

impl Drop for Surfels {
    fn drop(&mut self) {
        // SAFETY: every handle was created on this device or is null, and the owner's target waited
        // for the device to go idle before this drops, by field order.
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Lists across the square at most, so the starts take 16 MB.
const ACROSS: u32 = 2048;
/// A link with no neighbour that way.
pub const NONE: u32 = u32::MAX;

/// Must match `Push` in `shaders/lists.slang`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ListPush {
    direction: [f32; 3],
    pixel: f32,
    across: [f32; 3],
    side: u32,
    up: [f32; 3],
    first: u32,
    low: [f32; 2],
    count: u32,
    stride: u32,
    surfels: vk::DeviceAddress,
    counts: vk::DeviceAddress,
    starts: vk::DeviceAddress,
    slots: vk::DeviceAddress,
    members: vk::DeviceAddress,
    links: vk::DeviceAddress,
}

/// A direction to list surfels along, over the box they lie in.
pub struct Along {
    /// Unit length.
    pub direction: [f32; 3],
    pub low: [f32; 3],
    pub high: [f32; 3],
    pub spacing: f32,
}

/// The surfels sorted into lists along a direction, each linked to its neighbours along it.
pub struct Lists {
    // A copy of the owner's device table. The owner's device outlives this, by field order.
    device: ash::Device,
    count: gpu::Compute,
    scan: gpu::Compute,
    fill: gpu::Compute,
    link: gpu::Compute,
    starts: Buffer,
    slots: Buffer,
    members: Buffer,
    /// Each surfel's neighbours before and after it, or `NONE`.
    pub links: Buffer,
}

impl Lists {
    pub fn new(device: &gpu::Device, spirv: &[u32]) -> Result<Self, String> {
        let compute = |name| gpu::Compute::new(device, spirv, name, size_of::<ListPush>());
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let per_surfel = |bytes: u64| Buffer::device_local(device, RESERVE as u64 * bytes, storage);
        let starts = (ACROSS * ACROSS + 1) as u64 * 4;
        let copied = storage | vk::BufferUsageFlags::TRANSFER_SRC;
        Ok(Self {
            device: device.raw.clone(),
            count: compute(c"count")?,
            scan: compute(c"scan")?,
            fill: compute(c"fill")?,
            link: compute(c"link")?,
            starts: Buffer::device_local(
                device,
                starts,
                storage | vk::BufferUsageFlags::TRANSFER_DST,
            )?,
            slots: per_surfel(4)?,
            members: per_surfel(4)?,
            links: Buffer::device_local(device, RESERVE as u64 * 8, copied)?,
        })
    }

    /// Records the lists of the first `held` surfels at `surfels`, at most `RESERVE`, outside a
    /// render pass. The caller orders reads of `links` after.
    pub fn record(
        &self,
        cb: vk::CommandBuffer,
        surfels: vk::DeviceAddress,
        held: u32,
        along: &Along,
    ) {
        let d = along.direction;
        // Any axis far from the direction.
        let axis = match d.map(f32::abs) {
            [x, y, z] if x <= y && x <= z => [1.0, 0.0, 0.0],
            [_, y, z] if y <= z => [0.0, 1.0, 0.0],
            _ => [0.0, 0.0, 1.0],
        };
        let across = normalize(cross(d, axis));
        let up = cross(d, across);
        let centre: [f32; 3] = std::array::from_fn(|a| (along.low[a] + along.high[a]) / 2.0);
        let half: [f32; 3] = std::array::from_fn(|a| (along.high[a] - along.low[a]) / 2.0);
        let radius = dot(half, half).sqrt();
        // Neighbours on a slope through three corners of a cube are a face diagonal apart, so a
        // list this wide holds one of every surface it crosses.
        let pixel = f32::max(along.spacing * 1.415, 2.0 * radius / ACROSS as f32);
        let side = ((2.0 * radius / pixel).ceil() as u32).clamp(1, ACROSS);
        let push = |first, count, stride| ListPush {
            direction: d,
            pixel,
            across,
            side,
            up,
            first,
            low: [dot(centre, across) - radius, dot(centre, up) - radius],
            count,
            stride,
            surfels,
            counts: self.starts.address,
            starts: self.starts.address,
            slots: self.slots.address,
            members: self.members.address,
            links: self.links.address,
        };
        let surfels = 0..held;
        // One group.
        let lanes = 0..64;
        let written = [vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            )
            .src_access_mask(
                vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )];
        let barrier = || {
            let info = vk::DependencyInfo::default().memory_barriers(&written);
            // SAFETY: the command buffer is recording outside a render pass.
            unsafe { self.device.cmd_pipeline_barrier2(cb, &info) };
        };
        let starts = (side * side + 1) as u64 * 4;
        // SAFETY: recording outside a render pass, into this device's buffer, which holds `starts`.
        unsafe { (self.device).cmd_fill_buffer(cb, self.starts.raw, 0, starts, 0) };
        barrier();
        self.count.record(cb, std::slice::from_ref(&surfels), push);
        barrier();
        self.scan.record(cb, &[lanes], push);
        barrier();
        self.fill.record(cb, std::slice::from_ref(&surfels), push);
        barrier();
        self.link.record(cb, &[surfels], push);
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(a: [f32; 3]) -> [f32; 3] {
    let length = dot(a, a).sqrt();
    a.map(|v| v / length)
}
