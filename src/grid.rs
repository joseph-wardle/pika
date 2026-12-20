//! The probe grid over the static scene, and its probes' sky visibility, validity and bounced
//! light baked from the surfels.

use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

use ash::vk;

use crate::dome;
use crate::draw;
use crate::gpu::{self, Buffer};
use crate::light::{self, Caster, Light};
use crate::link::Links;
use crate::store::{Instancer, Instancing, Store};
use crate::surfel::{self, Lamps, Listed, Lit, Square, Surfels};

/// At 152 bytes each, 10 MB.
const PROBES: u64 = 1 << 16;
/// Directions a bake lists the surfels along, each sampled both ways, a hypothesis to measure.
const DIRECTIONS: u32 = 64;
/// A bake's steps: the offset pass along each direction, then the sky pass along each.
const STEPS: u32 = 2 * DIRECTIONS;
/// A bake's GPU time a frame while anything changes. ALab's takes 65 ms in all.
pub const MOVING: Duration = Duration::from_millis(4);
/// While the view and scene hold still.
pub const PAUSED: Duration = Duration::from_millis(30);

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

/// A lamp as the bake last saw it: its light, its shadow link if it casts, and whether the bake
/// lights it.
struct Seen {
    light: Light,
    shadow: Option<u32>,
    lit: bool,
}

/// Updates `seen` from the lamps now. A lamp seen changing leaves the bake, and rejoins once it is
/// unchanged while the bake is `idle`, so one animated or dragged doesn't restart it each frame.
/// A new lamp joins at once. Returns whether the lamps the bake lights changed.
fn judge(
    seen: &mut BTreeMap<u64, Seen>,
    lights: &[Light],
    casters: &[Caster],
    ids: &[u64],
    idle: bool,
) -> bool {
    let mut changed = false;
    let mut now = BTreeMap::new();
    for (k, &id) in ids.iter().enumerate() {
        let shadow = casters.iter().find(|c| c.light == k).map(|c| c.link);
        let light = Light {
            shadow: light::NO_SHADOW,
            ..lights[k]
        };
        let last = seen.remove(&id);
        let was = last.as_ref().is_some_and(|s| s.lit);
        let lit = match last {
            None => true,
            Some(s) if (s.light, s.shadow) != (light, shadow) => false,
            Some(s) => s.lit || idle,
        };
        changed |= lit != was;
        now.insert(id, Seen { light, shadow, lit });
    }
    changed |= seen.values().any(|s| s.lit);
    *seen = now;
    changed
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
    gathered: vk::DeviceAddress,
    unbounced: vk::DeviceAddress,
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
const SUMS: u64 = 64 + 12 * TEXELS as u64;
/// `Probe` in `shaders/view.slang`.
const PROBE: u64 = 8 + 4 * TEXELS as u64;
/// `BOUNCE_SIDE` squared in `shaders/view.slang`.
const TEXELS: usize = 36;

/// The steps a cell that `shaders/probe.slang` counts a probe's pushes in.
const MOVE_STEPS: f32 = 65536.0;

/// A probe's sums as `move` and `store` in `shaders/probe.slang` take them.
struct Summed {
    l1: [f32; 4],
    moved: [f32; 3],
    valid: bool,
    /// The bounce's mean, red, green and blue.
    bounce: [f32; 3],
    /// Its irradiance over π facing each texel's direction, before rounding.
    facing: [[f32; 3]; TEXELS],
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
        // Directions over the sphere average to a third of the identity.
        let l1 = |i: usize| {
            [
                mean(i),
                3.0 * mean(i + 1),
                3.0 * mean(i + 2),
                3.0 * mean(i + 3),
            ]
        };
        Summed {
            l1: l1(0),
            moved: std::array::from_fn(|a| int(4 + a) / MOVE_STEPS * grid.cell / int(7).max(1.0)),
            valid: u32::from_ne_bytes(words[8]) <= DIRECTIONS,
            bounce: [mean(12), mean(13), mean(14)],
            facing: std::array::from_fn(|t| {
                std::array::from_fn(|c| float(16 + 3 * t + c) * 2.0 / DIRECTIONS as f32)
            }),
        }
    })
}

#[derive(PartialEq)]
enum State {
    Due,
    /// Lighting the surfels with the nth lamp the bake lights next.
    Lighting(usize),
    /// Recorded up to this step, in frames so far.
    Baking(u32),
    /// Recorded, with the sums still to read.
    Reading,
    Baked,
}

/// What shading reads.
struct Set {
    /// Each probe's position, moved out, and 1 if valid.
    points: Buffer,
    /// `Probe` in `shaders/view.slang`.
    probes: Buffer,
}

/// The probes' sky visibility, baked in slices over frames once the surfels settle, while the
/// last whole bake shades. A probe near a surface moves out from it first, and is invalid if it
/// still lies enclosed.
pub struct Probes {
    // A copy of the owner's device table. The owner's device outlives this, by field order.
    device: ash::Device,
    offset: gpu::Compute,
    moves: gpu::Compute,
    sky: gpu::Compute,
    store: gpu::Compute,
    /// The grid's points, written by the host.
    placed: Buffer,
    sums: Buffer,
    /// The sums, read back for the stats.
    read: Buffer,
    /// The last whole bake's, of `baked`.
    shown: Set,
    /// The bake in progress writes these, then swaps them with `shown`.
    next: Set,
    grid: Option<Grid>,
    baked: Option<Grid>,
    state: State,
    /// By id, each lamp as last seen.
    lamps: BTreeMap<u64, Seen>,
    /// The steps the last frame recorded, and the GPU time a step took when last measured.
    pub recorded: u32,
    per_step: Option<Duration>,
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
        let set = || -> Result<Set, String> {
            Ok(Set {
                points: Buffer::device_local(device, PROBES * 16, copied)?,
                probes: Buffer::device_local(device, PROBES * PROBE, usage)?,
            })
        };
        Ok(Self {
            device: device.raw.clone(),
            offset: compute(c"offset")?,
            moves: compute(c"move")?,
            sky: compute(c"sky")?,
            store: compute(c"store")?,
            placed: Buffer::host(device, PROBES * 16, source, host)?,
            sums: Buffer::device_local(device, PROBES * SUMS, copied)?,
            read: Buffer::host(
                device,
                PROBES * SUMS,
                vk::BufferUsageFlags::TRANSFER_DST,
                host,
            )?,
            shown: set()?,
            next: set()?,
            grid: None,
            baked: None,
            state: State::Baked,
            lamps: BTreeMap::new(),
            recorded: 0,
            per_step: None,
            visibility: 0.0,
            invalid: 0,
            moved: 0.0,
        })
    }

    /// Bakes `grid` once the surfels settle, dropping a bake in progress.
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

    /// Whether the probes hold the static scene's visibility and every lamp's bounce.
    pub fn settled(&self) -> bool {
        self.state == State::Baked && self.lamps.values().all(|l| l.lit)
    }

    /// Records the next slice of the bake under `dome`, outside a render pass: a lamp lighting
    /// the surfels, alone in its frame, or steps of about `budget` in all, at the last time
    /// measured, and at least one. No GPU work may be pending.
    pub fn bake(
        &mut self,
        device: &gpu::Device,
        cb: vk::CommandBuffer,
        surfels: &mut Surfels,
        lamps: &Lamps,
        dome: &dome::Constants,
        budget: Duration,
    ) -> Result<(), String> {
        self.recorded = 0;
        let idle = self.state == State::Baked;
        if judge(
            &mut self.lamps,
            lamps.lights,
            lamps.casters,
            lamps.ids,
            idle,
        ) {
            self.restart(self.grid);
        }
        let Some(grid) = self.grid else {
            return Ok(());
        };
        if self.state == State::Due && surfels.settled() {
            self.start(cb, grid);
            surfels.unlit(cb);
            self.state = State::Lighting(0);
        }
        if let State::Lighting(n) = self.state {
            let mut lit = (lamps.ids.iter().enumerate()).filter(|(_, id)| self.lamps[*id].lit);
            if let Some((k, _)) = lit.nth(n) {
                surfel::barrier(&self.device, cb);
                surfels.light(device, cb, lamps, k)?;
                self.state = State::Lighting(n + 1);
                return Ok(());
            }
            self.state = State::Baking(0);
        }
        let State::Baking(first) = self.state else {
            return Ok(());
        };
        let steps = self
            .per_step
            .map_or(1, |t| (budget.div_duration_f64(t) as u32).min(STEPS));
        let last = STEPS.min(first + steps.max(1));
        let d = &self.device;
        let count = grid.cells.iter().product::<u32>();
        let probes = 0..count;
        // The slices before, in frames before, and the dome's passes.
        surfel::barrier(d, cb);
        for step in first..last {
            if step == DIRECTIONS {
                let push =
                    |first, count, stride| self.push(None, Lit::default(), first, count, stride);
                self.moves.record(cb, std::slice::from_ref(&probes), push);
                surfel::barrier(d, cb);
            }
            let pass = if step < DIRECTIONS {
                &self.offset
            } else {
                &self.sky
            };
            let listed = surfels.list(device, cb, direction(step % DIRECTIONS))?;
            surfel::barrier(d, cb);
            let light = surfels.propagate(cb, &listed, step + 1, dome);
            surfel::barrier(d, cb);
            let push = |first, count, stride| self.push(Some(&listed), light, first, count, stride);
            pass.record(cb, std::slice::from_ref(&probes), push);
            surfel::barrier(d, cb);
        }
        self.recorded = last - first;
        if last < STEPS {
            self.state = State::Baking(last);
            return Ok(());
        }
        let push = |first, count, stride| self.push(None, Lit::default(), first, count, stride);
        self.store.record(cb, &[probes], push);
        let summed = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let copied = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let region = vk::BufferCopy::default().size(u64::from(count) * SUMS);
        // SAFETY: recording outside a render pass, between buffers of this device that fit `region`
        unsafe {
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&summed));
            d.cmd_copy_buffer(cb, self.sums.raw, self.read.raw, &[region]);
            d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&copied));
        }
        self.state = State::Reading;
        Ok(())
    }

    /// Records the grid's points into `next` and clears the sums.
    fn start(&mut self, cb: vk::CommandBuffer, grid: Grid) {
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
        let region = vk::BufferCopy::default().size(u64::from(count) * 16);
        // SAFETY: recording outside a render pass, into this device's buffers, which hold `count`.
        unsafe {
            d.cmd_copy_buffer(cb, self.placed.raw, self.next.points.raw, &[region]);
            d.cmd_fill_buffer(cb, self.sums.raw, 0, u64::from(count) * SUMS, 0);
        }
    }

    /// Takes the GPU time `spent` on the frame's slice after its wait, then reads a whole bake's
    /// sums and shows it, returning whether there was one.
    pub fn read(&mut self, spent: Duration) -> bool {
        if self.recorded > 0 {
            self.per_step = Some(spent / self.recorded);
        }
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
        std::mem::swap(&mut self.shown, &mut self.next);
        self.baked = Some(grid);
        self.state = State::Baked;
        true
    }

    /// The bake just read: its grid, then each probe's position, 1 if valid, L1 visibility, the
    /// bounce's mean, and its irradiance facing each texel, before rounding, for hydra/image.py.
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
            let valid = u8::from(probe.valid);
            text += &format!("{x} {y} {z} {valid}");
            let facing = probe.facing.as_flattened();
            for c in probe.l1.iter().chain(&probe.bounce).chain(facing) {
                text += &format!(" {c}");
            }
            text += "\n";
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
            points: self.shown.points.address,
            probes: self.shown.probes.address,
        }
    }

    pub fn memory(&self) -> gpu::Memory {
        let mut memory = self.placed.memory();
        let sets = [&self.shown, &self.next].map(|s| [&s.points, &s.probes]);
        for b in sets.into_iter().flatten().chain([&self.sums, &self.read]) {
            memory += b.memory();
        }
        memory
    }

    /// `listed` and the surfels' `light` for a pass along a direction.
    fn push(
        &self,
        listed: Option<&Listed>,
        light: Lit,
        first: u32,
        count: u32,
        stride: u32,
    ) -> Push {
        let listed = listed.copied().unwrap_or_default();
        Push {
            square: listed.square,
            first,
            count,
            stride,
            cell: self.grid.map_or(0.0, |g| g.cell),
            surfels: listed.surfels,
            starts: listed.starts,
            members: listed.members,
            points: self.next.points.address,
            sums: self.sums.address,
            probes: self.next.probes.address,
            gathered: light.gathered,
            unbounced: light.unbounced,
        }
    }
}

/// The `i`th of `DIRECTIONS` spread evenly over a hemisphere: even in height, which is even in
/// area, and turned by the golden angle. In bit-reversed order of height, so any 8 in a row span
/// it, as the surfels' mean over their latest samples needs.
fn direction(i: u32) -> [f32; 3] {
    let band = i.reverse_bits() >> (32 - DIRECTIONS.trailing_zeros());
    let z = (band as f32 + 0.5) / DIRECTIONS as f32;
    let r = (1.0 - z * z).sqrt();
    let turn = band as f32 * std::f32::consts::PI * (3.0 - 5f32.sqrt());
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

    fn lamp(lux: f32) -> Light {
        Light::distant([0.0, 0.0, 1.0], [lux; 3])
    }

    /// Whether the lamps the bake lights changed, and which it lights after.
    fn judged(
        seen: &mut BTreeMap<u64, Seen>,
        lights: &[Light],
        casters: &[Caster],
        idle: bool,
    ) -> (bool, Vec<bool>) {
        let ids: Vec<u64> = (0..lights.len() as u64).collect();
        let changed = judge(seen, lights, casters, &ids, idle);
        (changed, seen.values().map(|s| s.lit).collect())
    }

    #[test]
    fn a_changing_lamp_leaves_the_bake_until_still_with_none_in_progress() {
        let mut seen = BTreeMap::new();
        assert_eq!(
            judged(&mut seen, &[lamp(1.0)], &[], false),
            (true, vec![true])
        );
        assert_eq!(
            judged(&mut seen, &[lamp(1.0)], &[], false),
            (false, vec![true])
        );
        assert_eq!(
            judged(&mut seen, &[lamp(2.0)], &[], false),
            (true, vec![false])
        );
        assert_eq!(
            judged(&mut seen, &[lamp(3.0)], &[], true),
            (false, vec![false])
        );
        assert_eq!(
            judged(&mut seen, &[lamp(3.0)], &[], false),
            (false, vec![false])
        );
        assert_eq!(
            judged(&mut seen, &[lamp(3.0)], &[], true),
            (true, vec![true])
        );
        // Control: a lamp that is out leaves nothing to restart when removed, a lit one does.
        judged(&mut seen, &[lamp(3.0), lamp(1.0)], &[], false);
        judged(&mut seen, &[lamp(3.0), lamp(4.0)], &[], false);
        assert_eq!(
            judged(&mut seen, &[lamp(3.0)], &[], false),
            (false, vec![true])
        );
        assert_eq!(judged(&mut seen, &[], &[], false), (true, vec![]));
    }

    #[test]
    fn a_lamp_changes_with_its_shadow_link_but_not_its_map() {
        let caster = |link| Caster {
            id: 0,
            light: 0,
            link,
        };
        let mut seen = BTreeMap::new();
        judged(&mut seen, &[lamp(1.0)], &[caster(0)], false);
        let mapped = Light {
            shadow: 7,
            ..lamp(1.0)
        };
        assert_eq!(
            judged(&mut seen, &[mapped], &[caster(0)], false),
            (false, vec![true])
        );
        assert_eq!(
            judged(&mut seen, &[mapped], &[caster(2)], false),
            (true, vec![false])
        );
        assert_eq!(
            judged(&mut seen, &[mapped], &[], false),
            (false, vec![false])
        );
    }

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
    fn any_8_directions_in_a_row_span_the_heights() {
        let spread = |direction: &dyn Fn(u32) -> [f32; 3]| {
            let worst = (0..DIRECTIONS - 8).map(|first| {
                let mean = (first..first + 8).map(|i| direction(i)[2]).sum::<f32>() / 8.0;
                (mean - 0.5).abs()
            });
            worst.fold(0.0, f32::max)
        };
        // Within an eighth's band.
        assert!(spread(&direction) < 1.0 / 16.0);
        // Control: in order of height, 8 in a row crowd one band.
        let ordered = |i: u32| direction((i << 26).reverse_bits());
        assert!(spread(&ordered) > 0.3);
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
