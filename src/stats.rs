//! One record per Hydra sync and per rendered frame, written as `key value` pairs. A key ending
//! in `_ms` is in milliseconds, `grid_cell` is in scene units, `sky_visibility` a fraction and
//! `probe_moves` in cells, all with three decimals, and every other value is a whole count.

use std::fs::File;
use std::io::Write;
use std::time::{Duration, Instant};

use crate::commands::Times;
use crate::geometry::Update;
use crate::gpu;
use crate::grid::Grid;
use crate::shade;
use crate::shadow;
use crate::store::{Census, Stats as Pulled};

pub struct Stats {
    file: Option<(String, File)>,
    sync_start: Option<Instant>,
    last_sync: Option<Instant>,
    last_render: Option<Instant>,
    pub syncs: Vec<Sync>,
    pub frames: Vec<Frame>,
    /// Built-in shaders slangc compiled for this session. The cache answered for the rest.
    pub compiled_shaders: usize,
    /// The host's render calls so far.
    pub calls: u64,
}

/// From the delegate's `Update` to its `CommitResources`, including Hydra's own pulls.
pub struct Sync {
    pub time: Duration,
    /// `None` for the first sync.
    pub period: Option<Duration>,
    pub pulled: Pulled,
    pub census: Census,
}

pub struct Recorded {
    /// `None` for the first frame.
    pub period: Option<Duration>,
    /// CPU work before the submit, which is updating the geometry and recording.
    pub record: Duration,
    pub update: Update,
    pub shading: shade::Update,
    pub laps: Vec<(&'static str, Duration)>,
    /// Its index among the frames drawn while nothing changed, or 0 while anything did.
    pub sample: u32,
    pub lights: usize,
    /// Meshes whose points moved.
    pub moved: usize,
    /// Meshes whose transform moved.
    pub transforms: usize,
    pub grid: Option<Grid>,
    /// Placed one call later than it was drawn.
    pub late: bool,
    /// The host's render call it was drawn in, counted from 1.
    pub call: u64,
    /// The probe bake's steps it recorded.
    pub probe_steps: u32,
}

/// `record`'s time in named parts, with the CPU time from each lap to the next.
pub struct Laps {
    last: Instant,
    pub laps: Vec<(&'static str, Duration)>,
}

impl Laps {
    pub fn start() -> Self {
        Self {
            last: Instant::now(),
            laps: Vec::new(),
        }
    }

    pub fn lap(&mut self, label: &'static str) {
        let now = Instant::now();
        self.laps.push((label, now - self.last));
        self.last = now;
    }
}

pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub recorded: Recorded,
    pub times: Times,
    pub place: Duration,
    pub read_bytes: u64,
    /// Instances, then triangles.
    pub drawn: [u32; 2],
    pub shadow: shadow::Counts,
    /// Those the reserve holds.
    pub surfels: u32,
    /// The session's surfel captures.
    pub captured: u32,
    /// The probes' mean.
    pub sky_visibility: f32,
    pub invalid_probes: u32,
    /// The valid probes', summed in cells.
    pub probe_moves: f32,
    pub memory: Memory,
}

#[derive(Clone, Copy, Default)]
pub struct Memory {
    pub geometry: gpu::Memory,
    pub views: gpu::Memory,
    pub targets: gpu::Memory,
    pub materials: gpu::Memory,
    pub shadows: gpu::Memory,
    pub surfels: gpu::Memory,
    pub probes: gpu::Memory,
    pub vram_used: u64,
    pub vram_budget: u64,
}

/// The frame period at 24 fps, which the gate measures against.
pub const BUDGET_MS: f64 = 41.67;

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1e3
}

impl Stats {
    pub fn new(device_name: &str) -> Result<Self, String> {
        let mut stats = Self {
            file: None,
            sync_start: None,
            last_sync: None,
            last_render: None,
            syncs: Vec::new(),
            frames: Vec::new(),
            compiled_shaders: 0,
            calls: 0,
        };
        if let Ok(path) = std::env::var("PIKA_STATS") {
            let file = File::create(&path)
                .map_err(|e| format!("cannot create PIKA_STATS file {path}: {e}"))?;
            stats.file = Some((path, file));
            let host = std::fs::read_to_string("/proc/sys/kernel/hostname").unwrap_or_default();
            stats.append(format!("host {}\ndevice {device_name}\n", host.trim()))?;
        }
        Ok(stats)
    }

    pub fn begin_sync(&mut self) {
        self.sync_start = Some(Instant::now());
    }

    pub fn end_sync(&mut self, pulled: Pulled, census: Census) -> Result<(), String> {
        let start = self
            .sync_start
            .take()
            .ok_or("a sync ended that never began: the delegate must call pika_sync_begin")?;
        let sync = Sync {
            time: start.elapsed(),
            period: self.last_sync.replace(start).map(|last| start - last),
            pulled,
            census,
        };
        self.append(line("sync", self.syncs.len() + 1, &sync.pairs()))?;
        self.syncs.push(sync);
        Ok(())
    }

    pub fn begin_render(&mut self) -> Option<Duration> {
        let now = Instant::now();
        self.last_render.replace(now).map(|last| now - last)
    }

    pub fn frame(&mut self, frame: Frame) -> Result<(), String> {
        self.append(line("frame", self.frames.len() + 1, &frame.pairs()))?;
        self.frames.push(frame);
        Ok(())
    }

    fn append(&mut self, text: String) -> Result<(), String> {
        let Some((path, file)) = &mut self.file else {
            return Ok(());
        };
        file.write_all(text.as_bytes())
            .map_err(|e| format!("cannot write PIKA_STATS file {path}: {e}"))
    }

    pub fn summary(&self) -> String {
        let percentiles = |values: Vec<f64>| -> String {
            let (p50, p95, max) = percentiles(values);
            format!("{p50:.2}/{p95:.2}/{max:.2}")
        };
        let mut text = format!("{} syncs, {} frames", self.syncs.len(), self.frames.len());
        let Some(last) = self.frames.last() else {
            return text;
        };
        text += &format!(
            ", last at {}×{}; ms as p50/p95/max:",
            last.width, last.height
        );
        let syncs: Vec<_> = self.syncs.iter().map(|s| s.pairs()).collect();
        let frames: Vec<_> = self.frames.iter().map(|f| f.pairs()).collect();
        for (records, prefix) in [(&syncs, "sync_"), (&frames, "")] {
            let Some(keys) = records.last() else {
                continue;
            };
            for (key, _) in keys.iter().filter(|(k, _)| k.ends_with("_ms")) {
                let values = records
                    .iter()
                    .filter_map(|r| r.iter().find(|(k, _)| k == key).map(|(_, v)| *v))
                    .collect();
                let name = key.strip_suffix("_ms").unwrap_or(key);
                text += &format!("\n  {prefix}{name} {}", percentiles(values));
            }
        }
        let periods = self.frames.iter().filter_map(|f| f.recorded.period).map(ms);
        let (misses, run) = misses(periods);
        text += &format!("\n  frames over {BUDGET_MS} ms: {misses}, longest run {run}");
        let m = &last.memory;
        text += &format!(
            "\n  memory: geometry {}, views {}, targets {}, host {}; vram {} used of {}",
            size(m.geometry.device),
            size(m.views.device),
            size(m.targets.device),
            size(m.geometry.host + m.views.host + m.targets.host),
            size(m.vram_used),
            size(m.vram_budget),
        );
        text
    }

    /// `gpuMemoryUsed` is the key usdview's HUD reads.
    pub fn host(&self) -> Vec<(String, f64)> {
        let mut pairs = vec![
            ("syncs".into(), self.syncs.len() as f64),
            ("frames".into(), self.frames.len() as f64),
            ("compiled_shaders".into(), self.compiled_shaders as f64),
        ];
        if let Some(sync) = self.syncs.last() {
            pairs.extend(
                sync.pairs()
                    .into_iter()
                    .map(|(k, v)| (format!("sync_{k}"), v)),
            );
        }
        if let Some(frame) = self.frames.last() {
            pairs.extend(frame.pairs());
            pairs.push(("gpuMemoryUsed".into(), frame.memory.vram_used as f64));
        }
        pairs
    }
}

impl Sync {
    pub fn pairs(&self) -> Vec<(String, f64)> {
        let p = &self.pulled;
        let c = &self.census;
        let mut pairs = vec![("time_ms".to_string(), ms(self.time))];
        if let Some(period) = self.period {
            pairs.push(("period_ms".into(), ms(period)));
        }
        let counts = [
            ("inserted", p.inserted),
            ("removed", p.removed),
            ("mesh_bytes", p.mesh.pulled),
            ("mesh_redundant_bytes", p.mesh.redundant),
            ("instancer_bytes", p.instancer.pulled),
            ("instancer_redundant_bytes", p.instancer.redundant),
            ("material_bytes", p.material.pulled),
            ("material_redundant_bytes", p.material.redundant),
            ("light_bytes", p.light.pulled),
            ("light_redundant_bytes", p.light.redundant),
            ("curve_bytes", p.curve_bytes),
            ("meshes", c.meshes),
            ("mesh_instances", c.mesh_instances),
            ("triangles", c.triangles),
            ("prototype_triangles", c.prototype_triangles),
            ("refined_triangles", c.refined_triangles),
            ("refined_prototype_triangles", c.refined_prototype_triangles),
            ("geometry_bytes", c.geometry_bytes),
            ("refined_bytes", c.refined_bytes),
            ("materials", c.materials),
            ("instancers", c.instancers),
            ("curves", c.curves),
            ("lights", c.lights),
        ];
        pairs.extend(counts.map(|(k, v)| (k.to_string(), v as f64)));
        pairs.extend((c.counted.iter()).map(|(t, n)| (format!("counted_{t}"), *n as f64)));
        pairs
    }
}

impl Frame {
    /// `layout` and `draws` are 1 when they were rewritten, and `late` is 1 when the frame was
    /// placed a call after it was drawn.
    pub fn pairs(&self) -> Vec<(String, f64)> {
        let m = &self.memory;
        let r = &self.recorded;
        let s = &r.shading;
        let mut pairs = vec![
            ("width".to_string(), f64::from(self.width)),
            ("height".into(), f64::from(self.height)),
        ];
        if let Some(period) = r.period {
            pairs.push(("period_ms".into(), ms(period)));
        }
        pairs.extend([
            ("record_ms".into(), ms(r.record)),
            ("wait_ms".into(), ms(self.times.wait)),
            ("place_ms".into(), ms(self.place)),
            ("texture_read_ms".into(), ms(s.read)),
        ]);
        pairs.extend((r.laps.iter()).map(|(label, t)| (format!("record_{label}_ms"), ms(*t))));
        pairs.extend(
            (self.times.spans.iter()).map(|(label, t)| (format!("gpu_{label}_ms"), ms(*t))),
        );
        let counts = [
            ("uploaded_bytes", r.update.bytes),
            ("read_bytes", self.read_bytes),
            ("drawn_instances", u64::from(self.drawn[0])),
            ("drawn_triangles", u64::from(self.drawn[1])),
            ("drawn_lights", r.lights as u64),
            ("sample", u64::from(r.sample)),
            ("shadow_pages_held", u64::from(self.shadow.held)),
            ("shadow_pages_wanted", u64::from(self.shadow.wanted)),
            ("shadow_pages_drawn", u64::from(self.shadow.drawn)),
            ("shadow_pages_live", u64::from(self.shadow.live)),
            ("shadow_draws", u64::from(self.shadow.draws)),
            ("shadow_triangles", u64::from(self.shadow.triangles)),
            ("geometry_bytes", m.geometry.device),
            ("view_bytes", m.views.device),
            ("target_bytes", m.targets.device),
            ("material_bytes", m.materials.device),
            ("shadow_bytes", m.shadows.device),
            ("surfel_bytes", m.surfels.device),
            ("probe_bytes", m.probes.device),
            (
                "host_bytes",
                m.geometry.host
                    + m.views.host
                    + m.targets.host
                    + m.materials.host
                    + m.shadows.host
                    + m.surfels.host
                    + m.probes.host,
            ),
            ("vram_used_bytes", m.vram_used),
            ("vram_budget_bytes", m.vram_budget),
            ("moved_meshes", r.moved as u64),
            ("moved_transforms", r.transforms as u64),
            ("layout", u64::from(r.update.layout)),
            ("draws", u64::from(r.update.draws)),
            ("late", u64::from(r.late)),
            ("call", r.call),
            ("probe_steps", u64::from(r.probe_steps)),
            ("compiled_surfaces", s.compiled as u64),
            ("baked_textures", s.baked as u64),
            ("texture_uploaded_bytes", s.loaded),
            ("pending_materials", s.pending as u64),
            ("pending_textures", s.pending_textures as u64),
            ("lowered_textures", s.lowered_textures as u64),
            ("unseen_textures", s.needs.unseen as u64),
            ("unestimated_textures", s.needs.unestimated as u64),
            ("blurred_textures", s.needs.blurred as u64),
        ];
        pairs.extend(counts.map(|(k, v)| (k.to_string(), v as f64)));
        // Every frame has the same keys, so no grid writes zeros.
        let ([x, y, z], cell) = r.grid.map_or(([0; 3], 0.0), |g| (g.cells, g.cell));
        pairs.extend(
            [("grid_x", x), ("grid_y", y), ("grid_z", z)].map(|(k, v)| (k.into(), v.into())),
        );
        pairs.push(("grid_cell".into(), f64::from(cell)));
        pairs.push(("surfels".into(), f64::from(self.surfels)));
        pairs.push(("captured".into(), f64::from(self.captured)));
        pairs.push(("sky_visibility".into(), f64::from(self.sky_visibility)));
        pairs.push(("invalid_probes".into(), f64::from(self.invalid_probes)));
        pairs.push(("probe_moves".into(), f64::from(self.probe_moves)));
        pairs
    }
}

fn line(kind: &str, index: usize, pairs: &[(String, f64)]) -> String {
    let mut text = format!("{kind} {index}");
    for (key, value) in pairs {
        let fraction = ["grid_cell", "sky_visibility", "probe_moves"].contains(&key.as_str());
        match key.ends_with("_ms") || fraction {
            true => text += &format!(" {key} {value:.3}"),
            false => text += &format!(" {key} {value:.0}"),
        }
    }
    text + "\n"
}

/// Percentiles by nearest rank, of a set that isn't empty.
fn percentiles(mut values: Vec<f64>) -> (f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    let rank = |p: f64| values[((p * values.len() as f64) as usize).min(values.len() - 1)];
    (rank(0.5), rank(0.95), values[values.len() - 1])
}

fn misses(periods: impl Iterator<Item = f64>) -> (usize, usize) {
    let (mut misses, mut run, mut longest) = (0, 0, 0);
    for period in periods {
        run = if period > BUDGET_MS { run + 1 } else { 0 };
        misses += usize::from(period > BUDGET_MS);
        longest = longest.max(run);
    }
    (misses, longest)
}

pub fn size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.1} MB", b / 1e6)
    } else {
        format!("{} B", bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture::Needs;

    fn frame(period: Option<f64>) -> Frame {
        let ms = |t: f64| Duration::from_secs_f64(t / 1e3);
        Frame {
            width: 1620,
            height: 1080,
            recorded: Recorded {
                period: period.map(ms),
                record: ms(1.5),
                update: Update {
                    bytes: 4096,
                    layout: false,
                    draws: true,
                },
                shading: shade::Update {
                    compiled: 0,
                    baked: 2,
                    loaded: 3_145_728,
                    read: ms(0.25),
                    pending: 1,
                    pending_textures: 2,
                    lowered_textures: 3,
                    needs: Needs {
                        unseen: 4,
                        unestimated: 5,
                        blurred: 6,
                    },
                },
                laps: vec![("need", ms(0.5)), ("fit", ms(0.75))],
                sample: 3,
                lights: 47,
                moved: 338,
                transforms: 12,
                grid: Some(Grid {
                    origin: [0.0; 3],
                    cell: 0.375,
                    cells: [40, 40, 20],
                }),
                late: true,
                call: 3,
                probe_steps: 8,
            },
            times: Times {
                wait: ms(5.25),
                spans: vec![
                    ("upload", ms(0.875)),
                    ("cull", ms(0.125)),
                    ("draw", ms(2.0)),
                    ("readback", ms(1.375)),
                ],
            },
            place: ms(4.5),
            read_bytes: 20_995_200,
            drawn: [1274, 11_550_000],
            shadow: shadow::Counts {
                wanted: 300,
                held: 256,
                drawn: 12,
                live: 5,
                draws: 9000,
                triangles: 400_000,
            },
            surfels: 3_000_000,
            captured: 2,
            sky_visibility: 0.25,
            invalid_probes: 9,
            probe_moves: 1.5,
            memory: Memory {
                geometry: gpu::Memory {
                    device: 1 << 30,
                    host: 1 << 20,
                },
                views: gpu::Memory {
                    device: 40_000,
                    host: 8,
                },
                targets: gpu::Memory {
                    device: 14_000_000,
                    host: 21_000_000,
                },
                materials: gpu::Memory::default(),
                shadows: gpu::Memory {
                    device: 64 << 20,
                    host: 8,
                },
                surfels: gpu::Memory {
                    device: 96 << 20,
                    host: 4,
                },
                probes: gpu::Memory {
                    device: 2 << 20,
                    host: 2 << 20,
                },
                vram_used: 2_000_000_000,
                vram_budget: 15_000_000_000,
            },
        }
    }

    #[test]
    fn frame_line_is_key_value_pairs_named_by_mark() {
        let expected = "frame 7 width 1620 height 1080 period_ms 29.000 record_ms 1.500 \
             wait_ms 5.250 place_ms 4.500 texture_read_ms 0.250 record_need_ms 0.500 record_fit_ms 0.750 gpu_upload_ms 0.875 gpu_cull_ms 0.125 \
             gpu_draw_ms 2.000 gpu_readback_ms 1.375 uploaded_bytes 4096 \
             read_bytes 20995200 drawn_instances 1274 drawn_triangles 11550000 drawn_lights 47 sample 3 \
             shadow_pages_held 256 shadow_pages_wanted 300 shadow_pages_drawn 12 shadow_pages_live 5 shadow_draws 9000 \
             shadow_triangles 400000 geometry_bytes 1073741824 view_bytes 40000 target_bytes 14000000 \
             material_bytes 0 shadow_bytes 67108864 surfel_bytes 100663296 probe_bytes 2097152 host_bytes 24145748 vram_used_bytes 2000000000 vram_budget_bytes 15000000000 \
             moved_meshes 338 moved_transforms 12 layout 0 draws 1 late 1 call 3 probe_steps 8 compiled_surfaces 0 baked_textures 2 texture_uploaded_bytes 3145728 pending_materials 1 \
             pending_textures 2 lowered_textures 3 unseen_textures 4 unestimated_textures 5 \
             blurred_textures 6 grid_x 40 grid_y 40 grid_z 20 grid_cell 0.375 surfels 3000000 captured 2 sky_visibility 0.250 \
             invalid_probes 9 probe_moves 1.500\n";
        assert_eq!(line("frame", 7, &frame(Some(29.0)).pairs()), expected);
        // A first frame has no period, so its line isn't the reference line with the period zeroed.
        let first = line("frame", 7, &frame(None).pairs());
        assert!(!first.contains("period_ms"), "{first}");
        assert_ne!(
            first,
            expected.replace("period_ms 29.000", "period_ms 0.000")
        );
    }

    #[test]
    fn host_pairs_carry_the_last_frame_and_usdviews_key() {
        let mut stats = Stats {
            file: None,
            sync_start: None,
            last_sync: None,
            last_render: None,
            syncs: Vec::new(),
            frames: vec![frame(None), frame(Some(29.0))],
            compiled_shaders: 0,
            calls: 0,
        };
        let get = |stats: &Stats, key: &str| {
            (stats.host().into_iter())
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
        };
        assert_eq!(get(&stats, "frames"), Some(2.0));
        assert_eq!(get(&stats, "period_ms"), Some(29.0));
        assert_eq!(get(&stats, "gpuMemoryUsed"), Some(2e9));
        // The control: without frames the frame keys are absent, not zero.
        stats.frames.clear();
        assert_eq!(get(&stats, "frames"), Some(0.0));
        assert_eq!(get(&stats, "period_ms"), None);
        assert_eq!(get(&stats, "gpuMemoryUsed"), None);
    }

    #[test]
    fn percentiles_are_nearest_rank() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentiles(values.clone()), (51.0, 96.0, 100.0));
        // Not interpolated, since the interpolated p95 of 1..=100 would be 95.05.
        assert_ne!(percentiles(values).1, 95.05);
        assert_eq!(percentiles(vec![3.0]), (3.0, 3.0, 3.0));
    }

    #[test]
    fn misses_count_periods_over_budget_and_their_longest_run() {
        let periods = [30.0, 42.0, 50.0, 30.0, 45.0, 41.67];
        assert_eq!(misses(periods.into_iter()), (3, 2));
        // The control: the same periods a hair under the budget miss nothing.
        assert_eq!(misses(periods.iter().map(|p| p - 9.0)), (0, 0));
    }

    #[test]
    fn summary_lists_each_time_once() {
        let stats = Stats {
            file: None,
            sync_start: None,
            last_sync: None,
            last_render: None,
            syncs: Vec::new(),
            frames: vec![frame(None), frame(Some(29.0)), frame(Some(31.0))],
            compiled_shaders: 0,
            calls: 0,
        };
        let summary = stats.summary();
        assert!(
            summary.starts_with("0 syncs, 3 frames, last at 1620×1080"),
            "{summary}"
        );
        assert!(
            summary.contains("\n  period 31.00/31.00/31.00"),
            "{summary}"
        );
        assert!(summary.contains("\n  gpu_draw 2.00/2.00/2.00"), "{summary}");
        assert_eq!(summary.matches("gpu_draw").count(), 1);
        assert!(
            summary.contains("frames over 41.67 ms: 0, longest run 0"),
            "{summary}"
        );
        assert!(
            summary.contains("vram 2.00 GB used of 15.00 GB"),
            "{summary}"
        );
    }
}
