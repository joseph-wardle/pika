//! The probe grid over the static scene, and its probes' sky visibility and validity baked from
//! the surfels.

use std::collections::{BTreeMap, HashMap};

use ash::vk;

use crate::draw;
use crate::gpu::{self, Buffer};
use crate::link::Links;
use crate::store::{Instancer, Instancing, Store};
use crate::surfel::{self, Listed, Square, Surfels};

/// At 32 bytes each, 2 MB.
const PROBES: u64 = 1 << 16;
/// Directions a bake lists the surfels along, each sampled both ways, a hypothesis to measure.
const DIRECTIONS: u32 = 64;

/// Cubic cells, with a probe at each centre.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Grid {
    /// The corner of the first cell.
    pub origin: [f32; 3],
    pub cell: f32,
    pub cells: [u32; 3],
}

/// Fits the most cells that `PROBES` allows over the 1st to 99th percentile of the points on each
/// axis, so a lone mesh far off, such as a backdrop kilometres wide, falls outside and reads as
/// sky. A cell more each side gives every surface probes outside it, and a flat scene two layers,
/// neither in its plane. `None` when the points span nothing.
pub fn place(points: &[[f32; 3]]) -> Option<Grid> {
    let last = points.len().checked_sub(1)?;
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for axis in 0..3 {
        let mut values: Vec<f32> = points.iter().map(|p| p[axis]).collect();
        lo[axis] = *values.select_nth_unstable_by(last / 100, f32::total_cmp).1;
        hi[axis] = *values
            .select_nth_unstable_by(last - last / 100, f32::total_cmp)
            .1;
    }
    let extent: [f32; 3] = std::array::from_fn(|a| hi[a] - lo[a]);
    let longest = extent.into_iter().fold(0.0, f32::max);
    if longest.is_nan() || longest <= 0.0 {
        return None;
    }
    let cells = |cell: f32| extent.map(|e| (e / cell).ceil() as u32 + 2);
    let fits = |cell| cells(cell).iter().map(|&n| u64::from(n)).product::<u64>() <= PROBES;
    // The smallest cell that fits, between one that may not and one that does.
    let (mut small, mut large) = (longest / PROBES as f32, longest);
    for _ in 0..32 {
        let mid = (small + large) / 2.0;
        if fits(mid) {
            large = mid;
        } else {
            small = mid;
        }
    }
    let cells = cells(large);
    let origin = std::array::from_fn(|a| (lo[a] + hi[a] - cells[a] as f32 * large) / 2.0);
    Some(Grid {
        origin,
        cell: large,
        cells,
    })
}

/// The meshes the bake sees, with their placements: each mesh that has not moved, under no
/// instancer that has.
pub fn statics(store: &Store, tags: &[String]) -> BTreeMap<u64, Vec<[f64; 16]>> {
    let instancers = draw::by_path(store);
    let links = Links::new(store);
    let mut statics = BTreeMap::new();
    for (&id, mesh) in store.meshes() {
        if mesh.moving {
            continue;
        }
        // Drawing warns of a broken instancer.
        let Ok(placements) = draw::placements(&instancers, &links, mesh, tags) else {
            continue;
        };
        if carried(
            &instancers,
            mesh.instancing.as_ref().and_then(Option::as_ref),
        ) {
            continue;
        }
        statics.insert(id, placements.into_iter().map(|(m, _)| m).collect());
    }
    statics
}

/// The world points of `statics`.
pub fn points(store: &Store, statics: &BTreeMap<u64, Vec<[f64; 16]>>) -> Vec<[f32; 3]> {
    let mut world = Vec::new();
    for (id, placements) in statics {
        let Some(points) = &store.meshes()[id].points else {
            continue;
        };
        for m in placements {
            // Row vectors, with the translation in the last row.
            let moved = |p: &[f32; 3]| {
                std::array::from_fn(|j| {
                    let dot = (0..3).map(|i| f64::from(p[i]) * m[i * 4 + j]).sum::<f64>();
                    (dot + m[12 + j]) as f32
                })
            };
            world.extend(points.iter().map(moved));
        }
    }
    world
}

/// Must match `Push` in `shaders/probe.slang`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    square: Square,
    first: u32,
    count: u32,
    stride: u32,
    cell: f32,
    surfels: vk::DeviceAddress,
    starts: vk::DeviceAddress,
    members: vk::DeviceAddress,
    points: vk::DeviceAddress,
    sums: vk::DeviceAddress,
    probes: vk::DeviceAddress,
}

/// Must match `Probes` in `shaders/view.slang`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Constants {
    origin: [f32; 3],
    cell: f32,
    cells: [u32; 3],
    padding: u32,
    points: vk::DeviceAddress,
    probes: vk::DeviceAddress,
}

/// `Sums` in `shaders/probe.slang`.
const SUMS: u64 = 48;

/// The steps a cell that `shaders/probe.slang` counts a probe's pushes in.
const MOVE_STEPS: f32 = 65536.0;

/// A probe's sums as `move` and `store` in `shaders/probe.slang` take them.
struct Summed {
    l1: [f32; 4],
    moved: [f32; 3],
    valid: bool,
}

fn summed(read: &[u8], grid: Grid) -> impl Iterator<Item = Summed> + '_ {
    let count = grid.cells.iter().product::<u32>() as usize;
    let sums = read[..count * SUMS as usize]
        .as_chunks::<{ SUMS as usize }>()
        .0;
    sums.iter().map(move |sums| {
        let words = sums.as_chunks::<4>().0;
        let float = |i: usize| f32::from_ne_bytes(words[i]);
        let int = |i: usize| i32::from_ne_bytes(words[i]) as f32;
        let mean = |i: usize| float(i) / (2 * DIRECTIONS) as f32;
        Summed {
            // Directions over the sphere average to a third of the identity.
            l1: [mean(0), 3.0 * mean(1), 3.0 * mean(2), 3.0 * mean(3)],
            moved: std::array::from_fn(|a| int(4 + a) / MOVE_STEPS * grid.cell / int(7).max(1.0)),
            valid: u32::from_ne_bytes(words[8]) <= DIRECTIONS,
        }
    })
}

#[derive(PartialEq)]
enum State {
    Due,
    /// Recorded, with the sums still to read.
    Reading,
    Baked,
}

/// The probes' sky visibility, baked whole on the frame the surfels settle. A probe near a surface
/// moves out from it first, and is invalid if it still lies enclosed.
pub struct Probes {
    // A copy of the owner's device table. The owner's device outlives this, by field order.
    device: ash::Device,
    offset: gpu::Compute,
    moves: gpu::Compute,
    sky: gpu::Compute,
    store: gpu::Compute,
    /// The grid's points, written by the host.
    placed: Buffer,
    /// Each probe's position, moved out, and 1 if valid.
    points: Buffer,
    sums: Buffer,
    /// L1 sky visibility at half precision.
    probes: Buffer,
    /// The sums, read back for the stats.
    read: Buffer,
    grid: Option<Grid>,
    /// The grid the probes hold, which shading reads until the next bake overwrites them.
    baked: Option<Grid>,
    state: State,
    /// The probes' mean sky visibility.
    pub visibility: f32,
    pub invalid: u32,
    /// The valid probes' moves summed, in cells.
    pub moved: f32,
}

impl Probes {
    pub fn new(device: &gpu::Device, spirv: &[u32]) -> Result<Self, String> {
        let compute = |name| gpu::Compute::new(device, spirv, name, size_of::<Push>());
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let copied =
            usage | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let source = vk::BufferUsageFlags::TRANSFER_SRC;
        Ok(Self {
            device: device.raw.clone(),
            offset: compute(c"offset")?,
            moves: compute(c"move")?,
            sky: compute(c"sky")?,
            store: compute(c"store")?,
            placed: Buffer::host(device, PROBES * 16, source, host)?,
            points: Buffer::device_local(device, PROBES * 16, copied)?,
            sums: Buffer::device_local(device, PROBES * SUMS, copied)?,
            probes: Buffer::device_local(device, PROBES * 8, usage)?,
            read: Buffer::host(
                device,
                PROBES * SUMS,
                vk::BufferUsageFlags::TRANSFER_DST,
                host,
            )?,
            grid: None,
            baked: None,
            state: State::Baked,
            visibility: 0.0,
            invalid: 0,
            moved: 0.0,
        })
    }

    /// Bakes `grid` once the surfels settle.
    pub fn restart(&mut self, grid: Option<Grid>) {
        self.grid = grid;
        if grid.is_none() {
            self.baked = None;
        }
        self.visibility = 0.0;
        self.invalid = 0;
        self.moved = 0.0;
        self.state = match grid {
            Some(_) => State::Due,
            None => State::Baked,
        };
    }

    /// Whether the probes hold the static scene's visibility.
    pub fn settled(&self) -> bool {
        self.state == State::Baked
    }

    /// Records the bake if one is due and the surfels have settled, outside a render pass.
    pub fn bake(
        &mut self,
        device: &gpu::Device,
        cb: vk::CommandBuffer,
        surfels: &mut Surfels,
    ) -> Result<(), String> {
        let (State::Due, Some(grid), true) = (&self.state, self.grid, surfels.settled()) else {
            return Ok(());
        };
        let count = grid.cells.iter().product::<u32>();
        let [nx, ny, _] = grid.cells.map(|n| n as usize);
        let placed = self.placed.bytes();
        for p in 0..count as usize {
            let index = [p % nx, p / nx % ny, p / nx / ny];
            let point: [f32; 4] = std::array::from_fn(|a| match a {
                3 => 1.0,
                a => grid.origin[a] + (index[a] as f32 + 0.5) * grid.cell,
            });
            placed[p * 16..p * 16 + 16].copy_from_slice(gpu::bytes(&point));
        }
        let d = &self.device;
        let region = vk::BufferCopy::default().size(count as u64 * 16);
        // Shading in the frames before may still read the probes.
        let read = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_stage_mask(
                vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::COMPUTE_SHADER,
            )];
        // SAFETY: recording outside a render pass, into this device's buffers, which hold `count`.
        unsafe {
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&read));
            d.cmd_copy_buffer(cb, self.placed.raw, self.points.raw, &[region]);
            d.cmd_fill_buffer(cb, self.sums.raw, 0, count as u64 * SUMS, 0);
        }
        let probes = 0..count;
        let listed = self.sweep(device, cb, surfels, &self.offset, &probes)?;
        surfel::barrier(d, cb);
        let push = |first, count, stride| self.push(&listed, first, count, stride);
        self.moves.record(cb, std::slice::from_ref(&probes), push);
        let listed = self.sweep(device, cb, surfels, &self.sky, &probes)?;
        surfel::barrier(d, cb);
        let push = |first, count, stride| self.push(&listed, first, count, stride);
        self.store.record(cb, &[probes], push);
        let summed = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            )
            .dst_access_mask(
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::SHADER_STORAGE_READ,
            )];
        let region = vk::BufferCopy::default().size(count as u64 * SUMS);
        // SAFETY: recording outside a render pass, between buffers of this device that fit `region`
        unsafe {
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&summed));
            d.cmd_copy_buffer(cb, self.sums.raw, self.read.raw, &[region]);
        }
        self.baked = Some(grid);
        self.state = State::Reading;
        Ok(())
    }

    /// Reads a bake's sums after the frame's wait, returning whether there was one.
    pub fn read(&mut self) -> bool {
        let (State::Reading, Some(grid)) = (&self.state, self.grid) else {
            return false;
        };
        let (mut seen, mut moved) = (0.0f64, 0.0f64);
        self.invalid = 0;
        for probe in summed(self.read.bytes(), grid) {
            seen += f64::from(probe.l1[0]);
            // The lookup skips an invalid probe, so where it moved doesn't matter.
            if !probe.valid {
                self.invalid += 1;
                continue;
            }
            moved += probe
                .moved
                .map(|m| f64::from(m).powi(2))
                .iter()
                .sum::<f64>()
                .sqrt();
        }
        let count = grid.cells.iter().product::<u32>();
        self.visibility = (seen / f64::from(count)) as f32;
        self.moved = (moved / f64::from(grid.cell)) as f32;
        self.state = State::Baked;
        true
    }

    /// The bake just read: its grid, then each probe's position, 1 if valid, and L1 before
    /// rounding to half precision, for hydra/image.py.
    pub fn text(&mut self) -> String {
        let Some(grid) = self.baked else {
            return String::new();
        };
        let ([x, y, z], [nx, ny, nz]) = (grid.origin, grid.cells);
        let mut text = format!("bake {x} {y} {z} {} {nx} {ny} {nz}\n", grid.cell);
        let placed = self.placed.bytes().as_chunks::<16>().0;
        for (probe, at) in summed(self.read.bytes(), grid).zip(placed) {
            let at = at.as_chunks::<4>().0;
            let [x, y, z] = std::array::from_fn(|a| f32::from_ne_bytes(at[a]) + probe.moved[a]);
            let [c0, c1, c2, c3] = probe.l1;
            let valid = u8::from(probe.valid);
            text += &format!("{x} {y} {z} {valid} {c0} {c1} {c2} {c3}\n");
        }
        text
    }

    /// For shading, with no cells before a bake.
    pub fn constants(&self) -> Constants {
        let Some(grid) = self.baked else {
            return Constants::default();
        };
        Constants {
            origin: grid.origin,
            cell: grid.cell,
            cells: grid.cells,
            padding: 0,
            points: self.points.address,
            probes: self.probes.address,
        }
    }

    pub fn memory(&self) -> gpu::Memory {
        let mut memory = self.placed.memory();
        for b in [&self.points, &self.sums, &self.probes, &self.read] {
            memory += b.memory();
        }
        memory
    }

    /// Records `pass` along each direction, returning the last lists for the pass after.
    fn sweep(
        &self,
        device: &gpu::Device,
        cb: vk::CommandBuffer,
        surfels: &mut Surfels,
        pass: &gpu::Compute,
        probes: &std::ops::Range<u32>,
    ) -> Result<Listed, String> {
        let mut last = None;
        for i in 0..DIRECTIONS {
            let listed = surfels.list(device, cb, direction(i))?;
            surfel::barrier(&self.device, cb);
            let push = |first, count, stride| self.push(&listed, first, count, stride);
            pass.record(cb, std::slice::from_ref(probes), push);
            last = Some(listed);
        }
        last.ok_or_else(|| "a bake along no directions".into())
    }

    fn push(&self, listed: &Listed, first: u32, count: u32, stride: u32) -> Push {
        Push {
            square: listed.square,
            first,
            count,
            stride,
            cell: self.grid.map_or(0.0, |g| g.cell),
            surfels: listed.surfels,
            starts: listed.starts,
            members: listed.members,
            points: self.points.address,
            sums: self.sums.address,
            probes: self.probes.address,
        }
    }
}

/// The `i`th of `DIRECTIONS` spread evenly over a hemisphere: even in height, which is even in
/// area, and turned by the golden angle.
fn direction(i: u32) -> [f32; 3] {
    let z = (i as f32 + 0.5) / DIRECTIONS as f32;
    let r = (1.0 - z * z).sqrt();
    let turn = i as f32 * std::f32::consts::PI * (3.0 - 5f32.sqrt());
    [r * turn.cos(), r * turn.sin(), z]
}

/// Whether an instancer above has moved. Placement has refused a chain that loops.
fn carried<'a>(instancers: &HashMap<&str, &'a Instancer>, mut at: Option<&'a Instancing>) -> bool {
    while let Some(instancing) = at {
        let Some(instancer) = instancers.get(instancing.instancer.as_str()) else {
            return false;
        };
        if instancer.moving {
            return true;
        }
        at = instancer.parent.as_ref().and_then(Option::as_ref);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{InstanceCategories, InstancePrimvars};

    /// A room of points, 10 units a side, with `far` points split between two corners 1 km out.
    fn room(far: usize) -> Vec<[f32; 3]> {
        let side = 20;
        let mut points: Vec<[f32; 3]> = (0..side * side * side)
            .map(|i| [i % side, i / side % side, i / side / side].map(|v| v as f32 / 2.0 + 0.25))
            .collect();
        points.extend((0..far).map(|i| [if i % 2 == 0 { -1e5 } else { 1e5 }; 3]));
        points
    }

    #[test]
    fn a_lone_far_mesh_falls_outside_the_grid() {
        // 40 far points are 0.25% each side, below the percentile.
        let grid = place(&room(40)).unwrap();
        assert_eq!(grid.cells, [40; 3]);
        assert!((grid.cell * 38.0 - 9.5).abs() < 1e-3, "{grid:?}");
        assert!(
            (grid.origin[0] - (0.25 - grid.cell)).abs() < 1e-3,
            "{grid:?}"
        );
        // Control: at 2.5% each side, the far points are inside the percentile and the box.
        let grid = place(&room(400)).unwrap();
        assert!(grid.cell * 40.0 > 1e5, "{grid:?}");
    }

    fn shifted(x: f64) -> [f64; 16] {
        let mut m = [0.0; 16];
        for i in [0, 5, 10, 15] {
            m[i] = 1.0;
        }
        m[12] = x;
        m
    }

    #[test]
    fn only_meshes_that_never_moved_give_points() {
        let mut store = Store::new();
        let i = store.insert_instancer("/i".into());
        store.set_instancer_parent(i, None).unwrap();
        store.set_instancer_transform(i, shifted(0.0)).unwrap();
        let spread = |y| InstancePrimvars {
            translations: Some(vec![[0.0; 3], [0.0, y, 0.0]]),
            ..InstancePrimvars::default()
        };
        store.set_instance_primvars(i, spread(100.0)).unwrap();
        let categories = InstanceCategories::default();
        store.set_instance_categories(i, categories).unwrap();
        let mut mesh = |path: &str, instancing| {
            let id = store.insert_mesh(path.into());
            store.set_points(id, vec![[1.0, 2.0, 3.0]]).unwrap();
            store.set_transform(id, shifted(10.0)).unwrap();
            store.set_visible(id, true).unwrap();
            store.set_instancing(id, instancing).unwrap();
            id
        };
        let lone = mesh("/lone", None);
        let instancing = Instancing {
            instancer: "/i".into(),
            indices: vec![0, 1],
        };
        mesh("/instanced", Some(instancing));
        let mut world = points(&store, &statics(&store, &[]));
        world.sort_by(|a, b| a[1].total_cmp(&b[1]));
        let expected = [[11.0, 2.0, 3.0], [11.0, 2.0, 3.0], [11.0, 102.0, 3.0]];
        assert_eq!(world, expected);

        // Control: once each has moved, neither gives any.
        store.set_transform(lone, shifted(20.0)).unwrap();
        store.set_instance_primvars(i, spread(200.0)).unwrap();
        assert!(points(&store, &statics(&store, &[])).is_empty());
    }

    #[test]
    fn directions_both_ways_average_to_a_third_of_the_identity() {
        // The store's L1 divides by it.
        let spread = |direction: &dyn Fn(u32) -> [f32; 3]| {
            let mut m = [[0.0f32; 3]; 3];
            for d in (0..DIRECTIONS).map(direction) {
                for (row, a) in m.iter_mut().zip(d) {
                    for (v, b) in row.iter_mut().zip(d) {
                        *v += a * b / DIRECTIONS as f32;
                    }
                }
            }
            m
        };
        let m = spread(&direction);
        for (i, row) in m.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let expected = if i == j { 1.0 / 3.0 } else { 0.0 };
                assert!((v - expected).abs() < 0.01, "{m:?}");
            }
        }
        // Control: even in angle from the pole, the directions crowd it.
        let crowded = |i: u32| {
            let a = (i as f32 + 0.5) / DIRECTIONS as f32 * std::f32::consts::FRAC_PI_2;
            let [x, y, _] = direction(i);
            let r = (x * x + y * y).sqrt();
            [x / r * a.sin(), y / r * a.sin(), a.cos()]
        };
        assert!(spread(&crowded)[2][2] > 0.4);
    }

    #[test]
    fn a_flat_scene_spends_its_probes_in_two_axes_above_and_below_it() {
        let floor: Vec<[f32; 3]> = room(0).into_iter().map(|[x, y, _]| [x, y, 0.0]).collect();
        let grid = place(&floor).unwrap();
        assert_eq!(grid.cells, [181, 181, 2]);
        assert!((grid.origin[2] + grid.cell).abs() < 1e-6, "{grid:?}");
        // Control: a single point spans nothing.
        assert_eq!(place(&[[1.0; 3]; 8]), None);
    }
}
