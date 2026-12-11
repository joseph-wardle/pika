//! The device checks. The first frame draws a known rectangle offscreen and compares the pixels
//! read back with the image it must produce. The surfel lists link stacked planes of surfels, whose
//! order along the lists is known.

use ash::vk;

use pika::commands::Commands;
use pika::gpu::{self, Buffer};
use pika::shader::Shader;
use pika::surfel::{self, Along, Lists, NONE};
use pika::target::{self, Target};

/// The target's width and height. A power of two keeps the shader's mapping from pixels to NDC
/// exact, and positions must fit in the 8-bit channels.
pub const SIZE: i32 = 64;

/// The drawn rectangle in pixels, `[x0, y0, x1, y1]` with exclusive ends. It is off-centre and
/// not square, so a flipped or transposed image fails.
pub const RECT: [i32; 4] = [16, 8, 56, 40];

/// `RECT` moved 1 px right, which is the negative control. Each pixel holds its own position,
/// so only the two edge columns differ, which is 2 × height pixels.
pub const SHIFTED: [i32; 4] = [17, 8, 57, 40];

pub const SHIFTED_MISMATCHES: usize = 2 * (RECT[3] - RECT[1]) as usize;

const FORMAT: vk::Format = vk::Format::R8G8B8A8_UINT;

/// The image a draw of `rect` must produce, as tightly packed RGBA8_UINT rows. Pixels inside
/// the rectangle hold `[x, y, 1, 255]`, and pixels outside hold zero.
pub fn expected(rect: [i32; 4]) -> Vec<u8> {
    let [x0, y0, x1, y1] = rect;
    let mut pixels = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let inside = (x0..x1).contains(&x) && (y0..y1).contains(&y);
            let pixel = if inside {
                [x as u8, y as u8, 1, 255]
            } else {
                [0; 4]
            };
            pixels.extend_from_slice(&pixel);
        }
    }
    pixels
}

pub fn mismatches(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len(), "images differ in size");
    let (a, b) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
    a.iter().zip(b).filter(|(p, q)| p != q).count()
}

pub struct Offscreen<'a> {
    // Fields drop in order, so the commands and target wait for idle first.
    commands: Commands,
    target: Target,
    device: &'a gpu::Device<'a>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl<'a> Offscreen<'a> {
    pub fn new(device: &'a gpu::Device<'a>, shader: &Shader) -> Result<Self, String> {
        let commands = Commands::new(device)?;
        let target = Target::new(device, &[(FORMAT, 4)], &[], SIZE as u32, SIZE as u32)?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .size(size_of::<Push>() as u32)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
        // SAFETY: the device is alive and `layout_info` outlives the call.
        let layout = unsafe { device.raw.create_pipeline_layout(&layout_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout failed: {e}"))?;
        let mut o = Self {
            commands,
            target,
            device,
            layout,
            pipeline: vk::Pipeline::null(),
        };
        o.pipeline = pipeline(&device.raw, o.layout, &shader.spirv, o.target.area())?;
        Ok(o)
    }

    pub fn draw(&mut self, rect: [i32; 4]) -> Result<Vec<u8>, String> {
        // A draw or copy that never lands leaves 0xCD, which no pixel can hold.
        self.target.pixels(0).fill(0xCD);
        let cb = self.commands.begin()?;
        self.target
            .begin_rendering(cb, &[vk::ClearColorValue::default()]);
        let push = Push {
            rect,
            size: [SIZE, SIZE],
        };
        let d = &self.device.raw;
        // SAFETY: the command buffer is recording inside rendering with the format the pipeline was
        // built for on this device.
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                &push.bytes(),
            );
            d.cmd_draw(cb, 6, 1, 0, 0);
        }
        self.target.end_rendering(cb);
        self.target.readback(cb, &[true]);
        self.commands.submit()?;
        self.commands.wait()?;
        Ok(self.target.pixels(0).to_vec())
    }
}

impl Drop for Offscreen<'_> {
    fn drop(&mut self) {
        let d = &self.device.raw;
        // SAFETY: both handles came from this device or are null, and no submit is pending, because
        // `draw` waits for each one.
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Laid out as Slang lays out `Push` in `check.slang`.
#[repr(C)]
struct Push {
    rect: [i32; 4],
    size: [i32; 2],
}

impl Push {
    fn bytes(&self) -> Vec<u8> {
        self.rect
            .iter()
            .chain(&self.size)
            .flat_map(|v| v.to_ne_bytes())
            .collect()
    }
}

/// No blending, because integer formats can't blend. The target's depth buffer is attached but
/// unused.
fn pipeline(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    spirv: &[u32],
    area: vk::Rect2D,
) -> Result<vk::Pipeline, String> {
    let module_info = vk::ShaderModuleCreateInfo::default().code(spirv);
    // SAFETY: the device is alive and `module_info` outlives the call.
    let module = unsafe { d.create_shader_module(&module_info, None) }
        .map_err(|e| format!("vkCreateShaderModule failed: {e}"))?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(c"vs"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(module)
            .name(c"fs"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewports = [vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: SIZE as f32,
        height: SIZE as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let scissors = [area];
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let formats = [FORMAT];
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&formats)
        .depth_attachment_format(target::DEPTH_FORMAT);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default();
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .depth_stencil_state(&depth)
        .layout(layout)
        .push_next(&mut rendering);
    // SAFETY: the device is alive, `module` and `layout` came from it, and everything `info`
    // points to outlives the call.
    let pipeline = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    // SAFETY: the pipeline is built, so nothing uses the shader module any more.
    unsafe { d.destroy_shader_module(module, None) };
    pipeline
        .map(|p| p[0])
        .map_err(|(_, e)| format!("vkCreateGraphicsPipelines failed: {e}"))
}

/// Surfels a stacked plane's side.
const LATTICE: usize = 48;
const PLANES: usize = 6;
/// Between surfels in a plane, a tenth of the gap between planes.
const SPACING: f32 = 0.01;
const GAP: f32 = 0.1;

/// Whether the lists link stacked planes in order, whatever the surfels' order, and fail to when
/// reversed. Prints the counts.
pub fn lists(device: &gpu::Device, shader: &Shader, sort: &Shader) -> Result<bool, String> {
    let up = [0.0, 0.0, 1.0];
    let stacked = planes(up);
    let mut listed = Listed::new(device, shader, sort, stacked.len())?;
    let links = listed.links(&stacked, up)?;
    let stacked_order = order(&links, plane);
    let shuffle = shuffle(stacked.len());
    let shuffled: Vec<_> = shuffle.iter().map(|&i| stacked[i]).collect();
    let differing = differing(&links, &listed.links(&shuffled, up)?, &shuffle);
    let tilted = order(
        &listed.links(&planes([1.0, 2.0, 3.0]), [2.0, 2.0, 3.0])?,
        plane,
    );
    let down = order(&listed.links(&stacked, [0.0, 0.0, -1.0])?, plane);
    let steps = PLANES - 1;
    println!("lists up stacked planes: {stacked_order:?} (climbs must be {steps} per head)");
    println!("lists of them shuffled: {differing} surfels linked otherwise (must be 0)");
    println!("lists up tilted planes: {tilted:?} (falls must be 0)");
    println!("lists down control: {down:?} (falls must be {steps} per head)");
    let paired = [&stacked_order, &tilted, &down]
        .iter()
        .all(|o| o.unpaired == 0);
    Ok(paired
        && stacked_order.climbs == steps * stacked_order.heads
        && stacked_order.skips + stacked_order.falls == 0
        && differing == 0
        && tilted.falls == 0
        && down.falls == steps * down.heads
        && down.climbs + down.skips == 0)
}

/// Surfels in `PLANES` square lattices stacked along `normal`, each as `[position, normal]` and
/// black.
fn planes(normal: [f32; 3]) -> Vec<[f32; 11]> {
    let n = normalize(normal);
    let e = normalize(cross(n, [n[1], n[2], n[0]]));
    let f = cross(n, e);
    let mut surfels = Vec::new();
    for k in 0..PLANES {
        for i in 0..LATTICE * LATTICE {
            let [a, b] = [i % LATTICE, i / LATTICE].map(|v| v as f32 * SPACING);
            let p: [f32; 3] = std::array::from_fn(|c| a * e[c] + b * f[c] + k as f32 * GAP * n[c]);
            surfels.push([p[0], p[1], p[2], n[0], n[1], n[2], 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
    }
    surfels
}

/// The plane of each surfel `planes` made.
fn plane(surfel: usize) -> usize {
    surfel / (LATTICE * LATTICE)
}

/// A fixed shuffle of `n` places, by the draws of a linear congruential generator.
fn shuffle(n: usize) -> Vec<usize> {
    let mut state = 1u64;
    let mut draws: Vec<(u64, usize)> = (0..n)
        .map(|i| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33, i)
        })
        .collect();
    draws.sort();
    draws.into_iter().map(|(_, i)| i).collect()
}

/// Surfels whose links differ from `links` once `shuffled`, the links of the surfels placed by
/// `shuffle`, are mapped back.
fn differing(links: &[[u32; 2]], shuffled: &[[u32; 2]], shuffle: &[usize]) -> usize {
    let back = |t: u32| {
        if t == NONE {
            NONE
        } else {
            shuffle[t as usize] as u32
        }
    };
    let moved = |(j, l): (usize, &[u32; 2])| links[shuffle[j]] != l.map(back);
    shuffled.iter().enumerate().filter(|&e| moved(e)).count()
}

/// What the links say of the planes' order.
#[derive(Debug, PartialEq)]
struct Order {
    /// Surfels with nothing before them, one per list.
    heads: usize,
    /// Links to the next plane up.
    climbs: usize,
    /// Links past the next plane up.
    skips: usize,
    /// Links to a plane below.
    falls: usize,
    /// Links whose far end doesn't link back.
    unpaired: usize,
}

fn order(links: &[[u32; 2]], plane: impl Fn(usize) -> usize) -> Order {
    let mut o = Order {
        heads: 0,
        climbs: 0,
        skips: 0,
        falls: 0,
        unpaired: 0,
    };
    for (s, &[prev, next]) in links.iter().enumerate() {
        o.heads += usize::from(prev == NONE);
        let back = |t: u32, side: usize| t != NONE && links[t as usize][side] != s as u32;
        o.unpaired += usize::from(back(prev, 1) || back(next, 0));
        if next == NONE {
            continue;
        }
        match plane(next as usize) as isize - plane(s) as isize {
            0 => {}
            1 => o.climbs += 1,
            ..0 => o.falls += 1,
            _ => o.skips += 1,
        }
    }
    o
}

/// The lists built on this device over surfels uploaded from the host.
struct Listed<'a> {
    // Fields drop in order, so the commands wait for idle first.
    commands: Commands,
    lists: Lists,
    surfels: Buffer,
    links: Buffer,
    device: &'a gpu::Device<'a>,
}

impl<'a> Listed<'a> {
    fn new(
        device: &'a gpu::Device<'a>,
        shader: &Shader,
        sort: &Shader,
        count: usize,
    ) -> Result<Self, String> {
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let storage =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let read = vk::BufferUsageFlags::TRANSFER_DST;
        Ok(Self {
            commands: Commands::new(device)?,
            lists: Lists::new(device, &shader.spirv, &sort.spirv)?,
            surfels: Buffer::host(device, count as u64 * surfel::BYTES, storage, host)?,
            links: Buffer::host(device, count as u64 * 8, read, host)?,
            device,
        })
    }

    /// The links of `surfels` along `direction`, as `[before, after]`.
    fn links(
        &mut self,
        surfels: &[[f32; 11]],
        direction: [f32; 3],
    ) -> Result<Vec<[u32; 2]>, String> {
        let bytes = gpu::bytes(surfels);
        self.surfels.bytes()[..bytes.len()].copy_from_slice(bytes);
        // A link that never lands reads as linked to itself.
        self.links.bytes().fill(0);
        let mut low = [f32::MAX; 3];
        let mut high = [f32::MIN; 3];
        for s in surfels {
            for a in 0..3 {
                low[a] = low[a].min(s[a]);
                high[a] = high[a].max(s[a]);
            }
        }
        let along = Along {
            direction: normalize(direction),
            low,
            high,
            spacing: SPACING,
        };
        let cb = self.commands.begin()?;
        let held = surfels.len() as u32;
        let listed = (self.lists).record(self.device, cb, self.surfels.address, held, &along)?;
        surfel::barrier(&self.device.raw, cb);
        self.lists.link(cb, &listed);
        let links = self.lists.links().ok_or("the lists hold no links")?;
        let written = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
        let region = vk::BufferCopy::default().size(held as u64 * 8);
        let d = &self.device.raw;
        // SAFETY: recording outside a render pass, between buffers of this device that fit `region`
        unsafe {
            d.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().memory_barriers(&[written]),
            );
            d.cmd_copy_buffer(cb, links.raw, self.links.raw, &[region]);
        }
        self.commands.submit()?;
        self.commands.wait()?;
        let links = self.links.bytes()[..held as usize * 8].as_chunks::<4>().0;
        let links: Vec<u32> = links.iter().map(|&b| u32::from_ne_bytes(b)).collect();
        Ok(links.as_chunks::<2>().0.to_vec())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(image: &[u8], x: i32, y: i32) -> &[u8] {
        let i = ((y * SIZE + x) * 4) as usize;
        &image[i..i + 4]
    }

    #[test]
    fn expected_covers_rect_with_exclusive_ends() {
        let image = expected(RECT);
        assert_eq!(image.len(), (SIZE * SIZE * 4) as usize);
        assert_eq!(pixel(&image, 16, 8), [16, 8, 1, 255]);
        assert_eq!(pixel(&image, 55, 39), [55, 39, 1, 255]);
        assert_eq!(pixel(&image, 15, 8), [0; 4]);
        assert_eq!(pixel(&image, 16, 7), [0; 4]);
        assert_eq!(pixel(&image, 56, 39), [0; 4]);
        assert_eq!(pixel(&image, 55, 40), [0; 4]);
    }

    #[test]
    fn order_counts_climbs_falls_and_one_sided_links() {
        let plane = |s: usize| [0, 1, 2, 0][s];
        // A list up three planes, and a surfel alone.
        let links = [[NONE, 1], [0, 2], [1, NONE], [NONE, NONE]];
        let expected = Order {
            heads: 2,
            climbs: 2,
            skips: 0,
            falls: 0,
            unpaired: 0,
        };
        assert_eq!(order(&links, plane), expected);
        // Control: the list reversed falls, and a link from the lone surfel isn't returned.
        let reversed = [[1, NONE], [2, 0], [NONE, 1], [NONE, 0]];
        let expected = Order {
            heads: 2,
            climbs: 0,
            skips: 0,
            falls: 2,
            unpaired: 1,
        };
        assert_eq!(order(&reversed, plane), expected);
    }

    #[test]
    fn shuffled_links_map_back() {
        let links = [[NONE, 1], [0, 2], [1, NONE]];
        // Surfel 2 placed first, then 0, then 1.
        let shuffle = [2, 0, 1];
        let shuffled = [[2, NONE], [NONE, 2], [1, 0]];
        assert_eq!(differing(&links, &shuffled, &shuffle), 0);
        // Control: one link left in shuffled order.
        let unmapped = [[1, NONE], [NONE, 2], [1, 0]];
        assert_eq!(differing(&links, &unmapped, &shuffle), 1);
    }

    #[test]
    fn identical_images_match() {
        assert_eq!(mismatches(&expected(RECT), &expected(RECT)), 0);
    }

    #[test]
    fn shifted_rect_differs_in_two_columns() {
        assert_eq!(
            mismatches(&expected(RECT), &expected(SHIFTED)),
            SHIFTED_MISMATCHES
        );
    }

    #[test]
    fn unwritten_readback_fails_every_pixel() {
        // The GPU path fills the readback buffer with 0xCD before each draw.
        let unwritten = vec![0xCD; (SIZE * SIZE * 4) as usize];
        assert_eq!(
            mismatches(&expected(RECT), &unwritten),
            (SIZE * SIZE) as usize
        );
    }
}
