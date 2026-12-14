//! The surfels: points on the static meshes, captured for the bake into a reserve held for the
//! session, as the shadow pool is, so textures never see the bake come and go. Lists along a
//! direction link each to its neighbours along it, and their light steps along the links.

use std::collections::{BTreeMap, BTreeSet};

use ash::vk;

use crate::dome;
use crate::geometry::{self, Addresses, Geometry};
use crate::gpu::{self, Buffer};
use crate::grid::Grid;
use crate::light::{self, Caster, Light};
use crate::link::Links;
use crate::need::Footprint;
use crate::shade::Shade;
use crate::shadow::{Eye, Shadows};
use crate::sort::{self, Sort};
use crate::store::Store;

/// Must match `Surfel` in `shaders/square.slang`.
pub const BYTES: u64 = 44;
/// `Irradiance` and `Unbounced` in `shaders/square.slang`.
const LIGHT: u64 = 16;
/// 176 MB, and three times 64 MB of light.
pub const RESERVE: u32 = 1 << 22;
/// Surfels across a probe cell, a hypothesis to measure on ALab.
const PER_CELL: f32 = 4.0;
/// Vulkan's least `maxFramebufferWidth`, which a capture's side must fit.
const SIDE: u32 = 4096;
/// A coarsened capture's room for rasterising a little unevenly.
const MARGIN: f32 = 1.05;
/// The lamps' shadow pool in MB, a hypothesis to measure on ALab.
const SHADOW_POOL: u32 = 32;

/// Must match `Capture` in `shaders/furnace.slang`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Capture {
    geometry: geometry::Constants,
    low: [f32; 3],
    spacing: f32,
    high: [f32; 3],
    axis: u32,
    extent: [u32; 2],
    reserve: u32,
    unused: u32,
    surfels: vk::DeviceAddress,
    count: vk::DeviceAddress,
    meshes: vk::DeviceAddress,
}

/// Must match `Push` in `shaders/bounce.slang`.
#[repr(C)]
#[derive(Clone, Copy)]
struct BouncePush {
    direction: [f32; 3],
    sample: u32,
    first: u32,
    count: u32,
    stride: u32,
    spacing: f32,
    dome: vk::DeviceAddress,
    surfels: vk::DeviceAddress,
    links: vk::DeviceAddress,
    from: vk::DeviceAddress,
    into: vk::DeviceAddress,
    unbounced: vk::DeviceAddress,
    lamp: vk::DeviceAddress,
    shadows: vk::DeviceAddress,
    masks: vk::DeviceAddress,
}

/// The lamps a bake lights the surfels with, a lamp a step, and what casts their shadows.
pub struct Lamps<'a> {
    pub lights: &'a [Light],
    pub casters: &'a [Caster],
    /// Each light's id in the store, the lifted sun's its dome's.
    pub ids: &'a [u64],
    pub geometry: &'a Geometry,
    pub addresses: Option<&'a Addresses>,
    pub store: &'a Store,
}

/// The surfels' light after a step, for the probes.
#[derive(Clone, Copy, Default)]
pub struct Lit {
    pub gathered: vk::DeviceAddress,
    pub unbounced: vk::DeviceAddress,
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
    /// Allocated by the first capture.
    reserve: Option<Buffer>,
    /// Two copies, each step reading one and writing the other, allocated with the reserve.
    light: Option<[Buffer; 2]>,
    /// Allocated with the reserve.
    unbounced: Option<Buffer>,
    /// The dome a step's light reads past the last surfel, written by the host.
    dome: Buffer,
    /// The lamp a step lights with, written by the host.
    lamp: Buffer,
    /// Fitted to the grid, not the camera, a lamp at a time.
    shadows: Shadows,
    /// The static meshes' draws, written by the host.
    records: Option<Buffer>,
    /// Each drawn instance's place in `meshes`, written by the host.
    places: Option<Buffer>,
    /// Each of `meshes`' light-link mask, written by the host at a lamp step.
    masks: Option<Buffer>,
    /// One `Capture` an axis, written by the host.
    captures: Buffer,
    count: Buffer,
    grid: Option<Grid>,
    meshes: BTreeSet<u64>,
    spacing: f32,
    state: State,
    /// How many the reserve holds.
    pub held: u32,
    /// Captures recorded this session.
    pub captured: u32,
    warned: bool,
    lists: Lists,
    unlit: gpu::Compute,
    lit: gpu::Compute,
    propagate: gpu::Compute,
}

impl Surfels {
    pub fn new(
        device: &gpu::Device,
        lists: &[u32],
        sort: &[u32],
        bounce: &[u32],
        shadow: &[u32],
    ) -> Result<Self, String> {
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let storage =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let captures = 3 * size_of::<Capture>() as u64;
        Ok(Self {
            device: device.raw.clone(),
            reserve: None,
            light: None,
            unbounced: None,
            dome: Buffer::host(device, size_of::<dome::Constants>() as u64, storage, host)?,
            lamp: Buffer::host(device, size_of::<Light>() as u64, storage, host)?,
            shadows: Shadows::new(device, shadow, "the surfels' shadow pool")?,
            records: None,
            places: None,
            masks: None,
            captures: Buffer::host(device, captures, storage, host)?,
            count: Buffer::host(device, 4, storage, host)?,
            grid: None,
            meshes: BTreeSet::new(),
            spacing: 0.0,
            state: State::Held,
            held: 0,
            captured: 0,
            warned: false,
            lists: Lists::new(device, lists, sort)?,
            unlit: gpu::Compute::new(device, bounce, c"unlit", size_of::<BouncePush>())?,
            lit: gpu::Compute::new(device, bounce, c"lit", size_of::<BouncePush>())?,
            propagate: gpu::Compute::new(device, bounce, c"propagate", size_of::<BouncePush>())?,
        })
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

    /// Records a capture if one is due, after the geometry and materials update and outside a
    /// render pass. It waits for the materials' builds and for their textures to land at its
    /// `footprints`, so what it captures doesn't depend on what the camera saw. No GPU work may be
    /// pending.
    pub fn capture(
        &mut self,
        device: &gpu::Device,
        cb: vk::CommandBuffer,
        geometry: &Geometry,
        addresses: Option<&Addresses>,
        shade: &Shade,
    ) -> Result<(), String> {
        let (State::Due, Some(grid), true) = (&self.state, self.grid, shade.settled()) else {
            return Ok(());
        };
        let (records, groups) = geometry.records_of(&self.meshes);
        let (Some(g), false) = (addresses, records.is_empty()) else {
            self.state = State::Held;
            return Ok(());
        };
        let indirect = vk::BufferUsageFlags::INDIRECT_BUFFER;
        let records_buffer = written(&mut self.records, device, gpu::bytes(&records), indirect)?;
        let places = geometry.places_of(&self.meshes);
        let places = written(&mut self.places, device, gpu::bytes(&places), ADDRESSED)?.address;
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let reserve = match &mut self.reserve {
            Some(b) => b,
            slot => {
                let light = || Buffer::device_local(device, RESERVE as u64 * LIGHT, storage);
                self.light = Some([light()?, light()?]);
                self.unbounced = Some(light()?);
                slot.insert(Buffer::device_local(
                    device,
                    RESERVE as u64 * BYTES,
                    storage,
                )?)
            }
        };
        self.count.bytes().fill(0);
        let [low, high] = reach(grid);
        // Each axis appends after the last, and `read` after the frame.
        let appended = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::HOST,
            )
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::HOST_READ,
            );
        let d = &self.device;
        for axis in 0..3 {
            let extent = extent(axis, low, high, self.spacing);
            let capture = Capture {
                geometry: g.constants(),
                low,
                spacing: self.spacing,
                high,
                axis: axis as u32,
                extent,
                reserve: RESERVE,
                unused: 0,
                surfels: reserve.address,
                count: self.count.address,
                meshes: places,
            };
            let at = axis * size_of::<Capture>();
            let bytes = gpu::bytes(std::slice::from_ref(&capture));
            self.captures.bytes()[at..at + bytes.len()].copy_from_slice(bytes);
            let address = self.captures.address + at as u64;
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: extent[0],
                    height: extent[1],
                },
            };
            let rendering = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1);
            // SAFETY: recording outside a render pass, with handles from this device. Each side is
            // within Vulkan's least framebuffer size.
            unsafe { d.cmd_begin_rendering(cb, &rendering) };
            shade.capture(cb, area, g.indices, &groups, records_buffer.raw, address);
            // SAFETY: ends the rendering begun above, with handles from this device.
            unsafe {
                d.cmd_end_rendering(cb);
                d.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&[appended]),
                );
            }
        }
        self.captured += 1;
        self.state = State::Counting;
        Ok(())
    }

    /// While a capture is due, its need of each material's textures. Each axis sees a surface at a
    /// pixel a spacing, so one axis stands for all three. Moving meshes in the box add theirs too.
    pub fn footprints(&self, geometry: &Geometry) -> BTreeMap<u64, Footprint> {
        let (State::Due, Some(grid)) = (&self.state, self.grid) else {
            return BTreeMap::new();
        };
        let [low, high] = reach(grid);
        let extent = extent(2, low, high, self.spacing);
        geometry.footprints(&along_z(low, high, extent, self.spacing), extent)
    }

    /// Reads a capture's count after the frame's wait. One past the reserve is captured again
    /// coarser, which leaves the surfels unsettled.
    pub fn read(&mut self) {
        self.shadows.counts();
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

    /// Records the lists of the surfels held along `direction`, a unit vector, once settled.
    pub fn list(
        &mut self,
        device: &gpu::Device,
        cb: vk::CommandBuffer,
        direction: [f32; 3],
    ) -> Result<Listed, String> {
        let grid = self.grid.ok_or("lists of surfels captured over no grid")?;
        let [low, high] = reach(grid);
        let along = Along {
            direction,
            low,
            high,
            spacing: self.spacing,
        };
        // Without a reserve none are held, so no list reads the address.
        let surfels = self.reserve.as_ref().map_or(0, |r| r.address);
        self.lists.record(device, cb, surfels, self.held, &along)
    }

    /// Records the light the first step reads cleared, and the unbounced light set to the
    /// emission, before a bake. The caller orders reads after.
    pub fn unlit(&self, cb: vk::CommandBuffer) {
        let (Some(reserve), Some([gathered, _]), Some(unbounced)) =
            (&self.reserve, &self.light, &self.unbounced)
        else {
            return;
        };
        let push = |first, count, stride| BouncePush {
            direction: [0.0; 3],
            sample: 0,
            first,
            count,
            stride,
            spacing: self.spacing,
            dome: 0,
            surfels: reserve.address,
            links: 0,
            from: 0,
            into: gathered.address,
            unbounced: unbounced.address,
            lamp: 0,
            shadows: 0,
            masks: 0,
        };
        let surfels = 0..self.held;
        self.unlit.record(cb, &[surfels], push);
    }

    /// Records lamp `k`'s light added to the unbounced light, after `unlit`, outside a render
    /// pass: its shadows drawn for the surfels it reaches, then each side facing it lit. The
    /// caller orders `unlit` before and reads after. No GPU work may be pending.
    pub fn light(
        &mut self,
        device: &gpu::Device,
        cb: vk::CommandBuffer,
        lamps: &Lamps,
        k: usize,
    ) -> Result<(), String> {
        let (Some(reserve), Some(unbounced), Some(addresses), Some(grid), true) = (
            &self.reserve,
            &self.unbounced,
            lamps.addresses,
            self.grid,
            self.held > 0,
        ) else {
            return Ok(());
        };
        // The mesh's collections, not its instancers', since a surfel keeps its mesh.
        let links = Links::new(lamps.store);
        let masks: Vec<u32> = (self.meshes.iter())
            .map(|id| {
                lamps
                    .store
                    .meshes()
                    .get(id)
                    .map_or(0, |m| links.mesh(m).light)
            })
            .collect();
        let masks = written(&mut self.masks, device, gpu::bytes(&masks), ADDRESSED)?.address;
        let mut lamp = [Light {
            shadow: light::NO_SHADOW,
            ..lamps.lights[k]
        }];
        let casters: Vec<_> = (lamps.casters.iter())
            .filter(|c| c.light == k)
            .map(|c| Caster {
                id: c.id,
                light: 0,
                link: c.link,
            })
            .collect();
        let [low, high] = reach(grid);
        let eye = Eye {
            centre: std::array::from_fn(|a| f64::from(low[a] + high[a]) / 2.0),
            pixel: f64::from(self.spacing),
            near: 1.0,
        };
        self.shadows.reserve(device, SHADOW_POOL)?;
        (self.shadows).fit_to(device, lamps.geometry, addresses, &eye, &mut lamp, &casters)?;
        let held = self.held;
        let drawn = (self.shadows).record_surfels(
            cb,
            addresses,
            reserve.address,
            held,
            self.lamp.address,
        )?;
        if !drawn {
            lamp[0].shadow = light::NO_SHADOW;
        }
        let bytes = gpu::bytes(&lamp);
        self.lamp.bytes()[..bytes.len()].copy_from_slice(bytes);
        barrier(&self.device, cb);
        let push = |first, count, stride| BouncePush {
            direction: [0.0; 3],
            sample: 0,
            first,
            count,
            stride,
            spacing: self.spacing,
            dome: 0,
            surfels: reserve.address,
            links: 0,
            from: 0,
            into: 0,
            unbounced: unbounced.address,
            lamp: self.lamp.address,
            shadows: self.shadows.table(),
            masks,
        };
        let surfels = 0..held;
        self.lit.record(cb, &[surfels], push);
        Ok(())
    }

    /// Links `listed`, then records the light's `sample`th step along it, from 1 after `unlit`,
    /// outside a render pass. Returns the light written. The caller orders the lists' writes
    /// before, and reads of the light after.
    pub fn propagate(
        &mut self,
        cb: vk::CommandBuffer,
        listed: &Listed,
        sample: u32,
        dome: &dome::Constants,
    ) -> Lit {
        let (Some(light), Some(unbounced), Some(links)) =
            (&self.light, &self.unbounced, self.lists.links())
        else {
            return Lit::default();
        };
        let bytes = gpu::bytes(std::slice::from_ref(dome));
        self.dome.bytes()[..bytes.len()].copy_from_slice(bytes);
        let step = sample as usize - 1;
        let (from, into) = (&light[step % 2], &light[(step + 1) % 2]);
        let push = |first, count, stride| BouncePush {
            direction: listed.square.direction,
            sample,
            first,
            count,
            stride,
            spacing: self.spacing,
            dome: self.dome.address,
            surfels: listed.surfels,
            links: links.address,
            from: from.address,
            into: into.address,
            unbounced: unbounced.address,
            lamp: 0,
            shadows: 0,
            masks: 0,
        };
        self.lists.link(cb, listed);
        barrier(&self.device, cb);
        let surfels = 0..listed.held;
        self.propagate.record(cb, &[surfels], push);
        Lit {
            gathered: into.address,
            unbounced: unbounced.address,
        }
    }

    pub fn memory(&self) -> gpu::Memory {
        let mut memory = self.count.memory();
        memory += self.dome.memory();
        memory += self.lamp.memory();
        memory += self.shadows.memory();
        memory += self.lists.memory();
        let light = self.light.iter().flatten().chain(&self.unbounced);
        let host = [&self.records, &self.places, &self.masks];
        for b in self
            .reserve
            .iter()
            .chain(host.into_iter().flatten())
            .chain(light)
        {
            memory += b.memory();
        }
        memory
    }
}

/// Host buffers the shaders read by address.
const ADDRESSED: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

/// `slot` holding `bytes`, grown to fit. No GPU work reading it may be pending.
fn written<'a>(
    slot: &'a mut Option<Buffer>,
    device: &gpu::Device,
    bytes: &[u8],
    usage: vk::BufferUsageFlags,
) -> Result<&'a Buffer, String> {
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let buffer = match slot.take().filter(|b| b.size >= bytes.len() as u64) {
        Some(b) => slot.insert(b),
        None => slot.insert(Buffer::host(device, bytes.len() as u64, usage, host)?),
    };
    buffer.bytes()[..bytes.len()].copy_from_slice(bytes);
    Ok(buffer)
}

/// The capture's pixels looking along `axis`: across the image, then up it, as `turned` in
/// `shaders/furnace.slang` orders them.
fn extent(axis: usize, low: [f32; 3], high: [f32; 3], spacing: f32) -> [u32; 2] {
    let side = |k: usize| {
        let a = (axis + 1 + k) % 3;
        ((high[a] - low[a]) / spacing)
            .ceil()
            .clamp(1.0, SIDE as f32) as u32
    };
    [side(0), side(1)]
}

/// The capture's view down z as a view-projection, as `captured` in `shaders/furnace.slang`
/// projects.
fn along_z(low: [f32; 3], high: [f32; 3], extent: [u32; 2], spacing: f32) -> [[f32; 4]; 4] {
    let [x, y] = extent.map(|n| n as f32 * spacing);
    let z = high[2] - low[2];
    [
        [2.0 / x, 0.0, 0.0, -2.0 * low[0] / x - 1.0],
        [0.0, 2.0 / y, 0.0, -2.0 * low[1] / y - 1.0],
        [0.0, 0.0, 1.0 / z, -low[2] / z],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// The capture's box, a cell past `grid`, since a surface on the grid's face would clip, and
/// probes at its edge see past it.
fn reach(grid: Grid) -> [[f32; 3]; 2] {
    let low = grid.origin.map(|o| o - grid.cell);
    let high = std::array::from_fn(|a| grid.origin[a] + (grid.cells[a] + 1) as f32 * grid.cell);
    [low, high]
}

/// Lists across the square at most, so the starts take 16 MB.
const ACROSS: u32 = 2048;
/// A link with no neighbour that way.
pub const NONE: u32 = u32::MAX;

/// The square of lists across a direction. Must match `Square` in `shaders/square.slang`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Square {
    direction: [f32; 3],
    pixel: f32,
    across: [f32; 3],
    side: u32,
    up: [f32; 3],
    unused: u32,
    low: [f32; 2],
    padding: [u32; 2],
}

/// Must match `Push` in `shaders/lists.slang`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ListPush {
    square: Square,
    first: u32,
    count: u32,
    stride: u32,
    unused: u32,
    surfels: vk::DeviceAddress,
    counts: vk::DeviceAddress,
    starts: vk::DeviceAddress,
    keys: vk::DeviceAddress,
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

/// Lists recorded along a direction, for the passes after them.
#[derive(Clone, Copy, Default)]
pub struct Listed {
    pub square: Square,
    pub surfels: vk::DeviceAddress,
    pub held: u32,
    /// Each list's first member, with the total after the last list.
    pub starts: vk::DeviceAddress,
    /// Each member's list then distance along the direction, as `shaders/lists.slang` orders them.
    pub keys: vk::DeviceAddress,
    pub members: vk::DeviceAddress,
}

struct ListBuffers {
    held: u32,
    starts: Buffer,
    /// The keys and members as counted, then as sorted.
    keys: [Buffer; 2],
    members: [Buffer; 2],
    table: Buffer,
    links: Buffer,
}

/// The surfels sorted into lists along a direction, each linkable to its neighbours along it.
pub struct Lists {
    // A copy of the owner's device table. The owner's device outlives this, by field order.
    device: ash::Device,
    count: gpu::Compute,
    scan: gpu::Compute,
    sort: Sort,
    link: gpu::Compute,
    /// Sized to the surfels held, and grown when a capture holds more.
    buffers: Option<ListBuffers>,
}

impl Lists {
    pub fn new(device: &gpu::Device, spirv: &[u32], sort: &[u32]) -> Result<Self, String> {
        let compute = |name| gpu::Compute::new(device, spirv, name, size_of::<ListPush>());
        Ok(Self {
            device: device.raw.clone(),
            count: compute(c"count")?,
            scan: compute(c"scan")?,
            sort: Sort::new(device, sort)?,
            link: compute(c"link")?,
            buffers: None,
        })
    }

    /// Records the lists of the first `held` surfels at `surfels`, at most `RESERVE`, outside a
    /// render pass, with no GPU work pending on a larger `held` than the last. The caller orders
    /// reads after.
    pub fn record(
        &mut self,
        device: &gpu::Device,
        cb: vk::CommandBuffer,
        surfels: vk::DeviceAddress,
        held: u32,
        along: &Along,
    ) -> Result<Listed, String> {
        let b = match &mut self.buffers {
            Some(b) if b.held >= held => b,
            slot => {
                // Freed first, so the old and new never take memory together.
                *slot = None;
                let size = held.max(1);
                let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
                let per_surfel =
                    |bytes: u64| Buffer::device_local(device, size as u64 * bytes, storage);
                let starts = (ACROSS * ACROSS + 1) as u64 * 4;
                let filled = storage | vk::BufferUsageFlags::TRANSFER_DST;
                let copied = storage | vk::BufferUsageFlags::TRANSFER_SRC;
                let table = sort::table_bytes(size);
                slot.insert(ListBuffers {
                    held: size,
                    starts: Buffer::device_local(device, starts, filled)?,
                    keys: [per_surfel(8)?, per_surfel(8)?],
                    members: [per_surfel(4)?, per_surfel(4)?],
                    table: Buffer::device_local(device, table, storage)?,
                    links: Buffer::device_local(device, size as u64 * 8, copied)?,
                })
            }
        };
        let square = square(along);
        let mut listed = Listed {
            square,
            surfels,
            held,
            starts: b.starts.address,
            keys: b.keys[0].address,
            members: b.members[0].address,
        };
        let push = |first, count, stride| push(b, &listed, first, count, stride);
        let surfels = 0..held;
        // One group.
        let lanes = 0..64;
        let starts = (square.side * square.side + 1) as u64 * 4;
        // The last lists' clear and readers finish first.
        let read = [vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            )
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        let read = vk::DependencyInfo::default().memory_barriers(&read);
        // SAFETY: recording outside a render pass, into this device's buffer, which holds `starts`.
        unsafe {
            self.device.cmd_pipeline_barrier2(cb, &read);
            (self.device).cmd_fill_buffer(cb, b.starts.raw, 0, starts, 0);
        }
        barrier(&self.device, cb);
        self.count.record(cb, std::slice::from_ref(&surfels), push);
        barrier(&self.device, cb);
        self.scan.record(cb, &[lanes], push);
        let pairs = sort::Pairs {
            keys: b.keys.each_ref().map(|k| k.address),
            values: b.members.each_ref().map(|m| m.address),
            table: b.table.address,
        };
        let lists = square.side * square.side;
        let bits = 32 + (u32::BITS - (lists - 1).leading_zeros());
        let sorted = self.sort.record(cb, &pairs, held, bits);
        listed.keys = pairs.keys[sorted];
        listed.members = pairs.values[sorted];
        Ok(listed)
    }

    /// Links each surfel of `listed` to its neighbours, into `links()`. The caller orders the
    /// lists' writes before, and reads of the links after.
    pub fn link(&self, cb: vk::CommandBuffer, listed: &Listed) {
        let Some(b) = &self.buffers else {
            return;
        };
        let push = |first, count, stride| push(b, listed, first, count, stride);
        let surfels = 0..listed.held;
        self.link.record(cb, &[surfels], push);
    }

    /// Each surfel's neighbours before and after it, or `NONE`, once linked.
    pub fn links(&self) -> Option<&Buffer> {
        self.buffers.as_ref().map(|b| &b.links)
    }

    pub fn memory(&self) -> gpu::Memory {
        let mut memory = gpu::Memory::default();
        for b in self.buffers.iter() {
            let pairs = b.keys.iter().chain(&b.members);
            for buffer in [&b.starts, &b.table, &b.links].into_iter().chain(pairs) {
                memory += buffer.memory();
            }
        }
        memory
    }
}

fn push(b: &ListBuffers, listed: &Listed, first: u32, count: u32, stride: u32) -> ListPush {
    ListPush {
        square: listed.square,
        first,
        count,
        stride,
        unused: 0,
        surfels: listed.surfels,
        counts: b.starts.address,
        starts: b.starts.address,
        keys: listed.keys,
        members: listed.members,
        links: b.links.address,
    }
}

fn square(along: &Along) -> Square {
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
    // Neighbours on a slope through three corners of a cube are a face diagonal apart, so a list
    // this wide holds one of every surface it crosses.
    let pixel = f32::max(along.spacing * 1.415, 2.0 * radius / ACROSS as f32);
    Square {
        direction: d,
        pixel,
        across,
        side: ((2.0 * radius / pixel).ceil() as u32).clamp(1, ACROSS),
        up,
        unused: 0,
        low: [dot(centre, across) - radius, dot(centre, up) - radius],
        padding: [0; 2],
    }
}

/// Orders compute, fragment and transfer writes before compute reads and writes, outside a
/// render pass.
pub fn barrier(device: &ash::Device, cb: vk::CommandBuffer) {
    let written = [vk::MemoryBarrier2::default()
        .src_stage_mask(
            vk::PipelineStageFlags2::ALL_TRANSFER
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
        )
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        )];
    let info = vk::DependencyInfo::default().memory_barriers(&written);
    // SAFETY: the command buffer is recording outside a render pass.
    unsafe { device.cmd_pipeline_barrier2(cb, &info) };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::need;

    const LOW: [f32; 3] = [-2.0, 1.0, 3.0];
    const HIGH: [f32; 3] = [8.0, 6.0, 7.0];
    const SPACING: f32 = 0.5;
    const EXTENT: [u32; 2] = [20, 10];

    fn scaled(s: f32) -> [[f32; 4]; 3] {
        [[s, 0.0, 0.0, 0.0], [0.0, s, 0.0, 0.0], [0.0, 0.0, s, 0.0]]
    }

    #[test]
    fn the_capture_needs_a_texel_a_spacing_inside_its_box_and_nothing_past_it() {
        let projection = along_z(LOW, HIGH, EXTENT, SPACING);
        let inside = [0.0, 2.0, 4.0, 1.0, 3.0, 5.0];
        let need = |world: [[f32; 4]; 3], bounds: [f32; 6]| {
            need::uv_per_pixel(&projection, EXTENT, &world, &bounds, 3.0)
        };
        let at = need(scaled(1.0), inside).unwrap();
        assert!((at - 3.0 * SPACING).abs() < 1e-5, "{at}");
        let twice = need(scaled(2.0), [0.0, 1.0, 2.0, 0.5, 1.5, 2.5]).unwrap();
        assert!((twice - 3.0 / 2.0 * SPACING).abs() < 1e-5, "{twice}");
        // The control: past the box's far side.
        assert_eq!(need(scaled(1.0), [0.0, 2.0, 8.0, 1.0, 3.0, 9.0]), None);
    }
}
