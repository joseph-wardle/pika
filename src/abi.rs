//! The C functions the Hydra delegate calls.

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard};

use crate::material::{Connection, Network, Node, Value};
use crate::renderer::{Aov, Format, Frame, Renderer};
use crate::store::{
    InstanceCategories, InstancePrimvars, Instancing, Interpolation, LightParams, Link, Normals,
    Refined, RefinedTexcoord, Scheme, Shape, Stencils, Subset, Texcoord, Texture, Topology,
};

pub const OK: i32 = 0;
pub const ERROR: i32 = 1;
pub const PANIC: i32 = 2;

pub type Handle = Mutex<Renderer>;

#[repr(C)]
pub struct CLight {
    light_type: *const c_char,
    intensity: f32,
    exposure: f32,
    color: [f32; 3],
    normalize: bool,
    angle: f32,
    radius: f32,
    width: f32,
    height: f32,
    length: f32,
    visible: bool,
    shadow: bool,
}

#[repr(C)]
pub struct CSubset {
    material: *const c_char,
    faces: *const i32,
    face_count: usize,
}

#[repr(C)]
pub struct CTopology {
    scheme: *const c_char,
    face_vertex_counts: *const i32,
    face_count: usize,
    face_vertex_indices: *const i32,
    index_count: usize,
    left_handed: bool,
    holes: *const i32,
    hole_count: usize,
    subsets: *const CSubset,
    subset_count: usize,
    refined: *const CRefined,
}

#[repr(C)]
pub struct CRefined {
    face_vertex_counts: *const i32,
    face_count: usize,
    face_vertex_indices: *const i32,
    index_count: usize,
    holes: *const i32,
    hole_count: usize,
    stencils: CStencils,
}

#[repr(C)]
pub struct CStencils {
    offsets: *const u32,
    count: usize,
    indices: *const i32,
    weights: *const f32,
    entry_count: usize,
}

#[repr(C)]
pub struct CRefinedTexcoord {
    face_vertex_indices: *const i32,
    index_count: usize,
    stencils: CStencils,
}

/// # Safety
/// Each of `s`'s arrays must be as long as its count says.
unsafe fn stencils(s: &CStencils) -> Stencils {
    // SAFETY: the caller passes arrays as long as their counts.
    unsafe {
        Stencils {
            offsets: slice(s.offsets, s.count + 1).to_vec(),
            indices: slice(s.indices, s.entry_count).to_vec(),
            weights: slice(s.weights, s.entry_count).to_vec(),
        }
    }
}

#[repr(C)]
pub struct CInstancePrimvars {
    transforms: *const [f64; 16],
    transform_count: usize,
    translations: *const [f32; 3],
    translation_count: usize,
    rotations: *const [f32; 4],
    rotation_count: usize,
    scales: *const [f32; 3],
    scale_count: usize,
}

#[repr(C)]
pub struct CParam {
    name: *const c_char,
    kind: *const c_char,
    floats: [f32; 16],
    float_count: usize,
    integer: i32,
    text: *const c_char,
}

#[repr(C)]
pub struct CNode {
    path: *const c_char,
    node_type: *const c_char,
    params: *const CParam,
    param_count: usize,
}

#[repr(C)]
pub struct CConnection {
    from: *const c_char,
    output: *const c_char,
    to: *const c_char,
    input: *const c_char,
}

#[repr(C)]
pub struct CNetwork {
    nodes: *const CNode,
    node_count: usize,
    connections: *const CConnection,
    connection_count: usize,
    surface: *const c_char,
}

#[repr(C)]
pub struct CAov {
    format: *const c_char,
    pixels: *mut u8,
    len: usize,
}

#[repr(C)]
pub struct CStat {
    key: [c_char; 48],
    value: f64,
}

#[repr(C)]
pub struct CFrame {
    world_to_view: [f64; 16],
    projection: [f64; 16],
    width: u32,
    height: u32,
    window: [i32; 4],
    clear_color: [f32; 4],
    color: CAov,
    depth: CAov,
    normal: CAov,
    render_tags: *const *const c_char,
    render_tag_count: usize,
    texture_cap: u32,
    shadow_pool: u32,
    sun_threshold: f32,
    occlusion_distance: f32,
    dome_light_camera_visibility: bool,
    batch: bool,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn call(f: impl FnOnce() -> Result<(), String>) -> i32 {
    let (status, message) = match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => return OK,
        Ok(Err(message)) => (ERROR, message),
        Err(payload) => (
            PANIC,
            format!(
                "Pika panicked ({}); it renders nothing until the delegate is recreated",
                panic_message(payload.as_ref())
            ),
        ),
    };
    // C would end the message at the first NUL.
    let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = message);
    status
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown payload".into())
}

/// Hydra may pass null for an empty array, which `slice::from_raw_parts` does not allow.
///
/// # Safety
/// Unless `len` is 0, `ptr` must be valid for `len` reads for `'a`.
unsafe fn slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        return &[];
    }
    // SAFETY: the caller guarantees `len` readable values at `ptr`.
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

/// # Safety
/// As for `slice`.
unsafe fn primvar<T: Clone>(ptr: *const T, len: usize) -> Option<Vec<T>> {
    // SAFETY: the caller guarantees `len` readable values at `ptr`.
    (!ptr.is_null()).then(|| unsafe { slice(ptr, len) }.to_vec())
}

/// # Safety
/// As for `string`.
unsafe fn path(ptr: *const c_char) -> Result<Option<String>, String> {
    // SAFETY: the caller guarantees a NUL-terminated string.
    let path = unsafe { string(ptr)? };
    Ok((!path.is_empty()).then_some(path))
}

/// # Safety
/// `ptr` must be a NUL-terminated string.
unsafe fn string(ptr: *const c_char) -> Result<String, String> {
    // SAFETY: the caller guarantees a NUL-terminated string.
    let s = unsafe { CStr::from_ptr(ptr) };
    s.to_str()
        .map(str::to_owned)
        .map_err(|_| format!("{s:?} is not UTF-8"))
}

/// # Safety
/// `p`'s strings must be NUL-terminated and `float_count` at most 16.
unsafe fn value(p: &CParam) -> Result<Value, String> {
    // SAFETY: the caller guarantees the strings.
    let (kind, text) = unsafe { (string(p.kind)?, string(p.text)?) };
    Ok(match kind.as_str() {
        "float" => Value::Float(p.floats[..p.float_count.min(16)].to_vec()),
        "int" => Value::Int(p.integer),
        "bool" => Value::Bool(p.integer != 0),
        "text" => Value::Text(text),
        "asset" => Value::Asset(text),
        _ => return Err(format!("unknown parameter kind {kind:?}")),
    })
}

/// # Safety
/// `c`'s arrays must be as long as their counts, and its strings NUL-terminated.
unsafe fn network(c: &CNetwork) -> Result<Network, String> {
    let mut network = Network {
        // SAFETY: the caller passes a NUL-terminated surface path.
        surface: unsafe { path(c.surface)? },
        ..Default::default()
    };
    // SAFETY: the caller passes node and connection arrays as long as their counts.
    let (nodes, connections) = unsafe {
        (
            slice(c.nodes, c.node_count),
            slice(c.connections, c.connection_count),
        )
    };
    for n in nodes {
        // SAFETY: each node's strings are NUL-terminated and its params as long as its count.
        let (path, node_type, params) = unsafe {
            (
                string(n.path)?,
                string(n.node_type)?,
                slice(n.params, n.param_count),
            )
        };
        let mut node = Node {
            node_type,
            ..Default::default()
        };
        for p in params {
            // SAFETY: each param's strings are NUL-terminated.
            let (name, value) = unsafe { (string(p.name)?, value(p)?) };
            node.params.insert(name, value);
        }
        network.nodes.insert(path, node);
    }
    for c in connections {
        // SAFETY: each connection's strings are NUL-terminated.
        let (from, output, to, input) = unsafe {
            (
                string(c.from)?,
                string(c.output)?,
                string(c.to)?,
                string(c.input)?,
            )
        };
        let node = (network.nodes.get_mut(&to))
            .ok_or_else(|| format!("a connection to {to}, which is not a node of the network"))?;
        if node.connections.contains_key(&input) {
            return Err(format!("input {input} of {to} is connected twice"));
        }
        node.connections
            .insert(input, Connection { node: from, output });
    }
    Ok(network)
}

fn lock(handle: &Handle) -> Result<MutexGuard<'_, Renderer>, String> {
    handle
        .lock()
        .map_err(|_| "the renderer was poisoned by an earlier panic (reported above)".into())
}

#[unsafe(no_mangle)]
pub extern "C" fn pika_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// # Safety
/// `out` must be valid for one pointer write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_renderer_new(out: *mut *mut Handle) -> i32 {
    call(|| {
        let renderer = Renderer::new()?;
        eprintln!("pika: rendering on {}", renderer.device_name);
        let handle = Box::into_raw(Box::new(Mutex::new(renderer)));
        // SAFETY: the delegate passes room for one value at `out`.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// # Safety
/// `renderer` must come from `pika_renderer_new` and not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_renderer_free(renderer: *mut Handle) -> i32 {
    call(|| {
        // SAFETY: the delegate hands back a pointer from `Box::into_raw` and never uses it again.
        let handle = unsafe { Box::from_raw(renderer) };
        let renderer = handle.into_inner().unwrap_or_else(|e| e.into_inner());
        eprintln!("pika: {}", renderer.stats.summary());
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_render(
    renderer: *const Handle,
    frame: *const CFrame,
    converged: *mut bool,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a frame.
        let (handle, f) = unsafe { (&*renderer, &*frame) };
        let aov = |a: &CAov, name: &str| -> Result<Option<Aov>, String> {
            if a.pixels.is_null() {
                return Ok(None);
            }
            // SAFETY: the AOV's format is a NUL-terminated string.
            let format = unsafe { string(a.format)? };
            Ok(Some(Aov {
                format: Format::from_name(&format).map_err(|e| format!("the {name} AOV: {e}"))?,
                // SAFETY: the delegate passes an AOV buffer of `len` bytes.
                pixels: unsafe { std::slice::from_raw_parts_mut(a.pixels, a.len) },
            }))
        };
        let window = f.window.map(|v| u32::try_from(v).unwrap_or(u32::MAX));
        // SAFETY: the delegate passes `render_tag_count` tags.
        let render_tags = unsafe { slice(f.render_tags, f.render_tag_count) }
            .iter()
            // SAFETY: each tag is a NUL-terminated string.
            .map(|&t| unsafe { string(t) })
            .collect::<Result<Vec<_>, _>>()?;
        let frame = || -> Result<Frame, String> {
            Ok(Frame {
                world_to_view: f.world_to_view,
                projection: f.projection,
                width: f.width,
                height: f.height,
                window,
                clear_color: f.clear_color,
                color: aov(&f.color, "color")?,
                depth: aov(&f.depth, "depth")?,
                normal: aov(&f.normal, "normal")?,
                render_tags: render_tags.clone(),
                texture_cap: f.texture_cap,
                shadow_pool: f.shadow_pool,
                sun_threshold: f.sun_threshold,
                occlusion_distance: f.occlusion_distance,
                dome_light_camera_visibility: f.dome_light_camera_visibility,
            })
        };
        let mut renderer = lock(handle)?;
        renderer.stats.calls += 1;
        let mut done = renderer.render(frame()?)?;
        // husk and usdrecord ask again only every 100 ms.
        while f.batch && !done && renderer.settled() {
            done = renderer.render(frame()?)?;
        }
        // SAFETY: the delegate passes room for one value.
        unsafe { *converged = done };
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_new(
    renderer: *const Handle,
    path: *const c_char,
    out: *mut u64,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, path) = unsafe { (&*renderer, string(path)?) };
        let id = lock(handle)?.store.insert_mesh(path);
        // SAFETY: the delegate passes room for one value at `out`.
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_free(renderer: *const Handle, id: u64) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.remove_mesh(id))
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_topology(
    renderer: *const Handle,
    id: u64,
    topology: *const CTopology,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and arrays as long as their counts.
        let (handle, t) = unsafe { (&*renderer, &*topology) };
        let mut subsets = Vec::new();
        // SAFETY: `t.subsets` holds `t.subset_count` subsets.
        for s in unsafe { slice(t.subsets, t.subset_count) } {
            subsets.push(Subset {
                // SAFETY: each subset's material is NUL-terminated and its faces as long as their count.
                material: unsafe { string(s.material)? },
                faces: unsafe { slice(s.faces, s.face_count) }.to_vec(),
            });
        }
        let topology = Topology {
            // SAFETY: the scheme is a NUL-terminated string.
            scheme: Scheme::from_token(&unsafe { string(t.scheme)? })?,
            // SAFETY: the topology's arrays are as long as their counts.
            face_vertex_counts: unsafe { slice(t.face_vertex_counts, t.face_count) }.to_vec(),
            face_vertex_indices: unsafe { slice(t.face_vertex_indices, t.index_count) }.to_vec(),
            left_handed: t.left_handed,
            // SAFETY: the holes are as long as their count.
            holes: unsafe { slice(t.holes, t.hole_count) }.to_vec(),
            subsets,
            // SAFETY: `refined` is null or points at a refined topology.
            refined: unsafe { t.refined.as_ref() }.map(|r| Refined {
                // SAFETY: the refined arrays and stencils are as long as their counts.
                face_vertex_counts: unsafe { slice(r.face_vertex_counts, r.face_count) }.to_vec(),
                face_vertex_indices: unsafe { slice(r.face_vertex_indices, r.index_count) }
                    .to_vec(),
                holes: unsafe { slice(r.holes, r.hole_count) }.to_vec(),
                stencils: unsafe { stencils(&r.stencils) },
            }),
        };
        lock(handle)?.store.set_topology(id, topology)
    })
}

/// # Safety
/// `renderer` must not have been freed, and `points` must point at `count` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_points(
    renderer: *const Handle,
    id: u64,
    points: *const [f32; 3],
    count: usize,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and `count` values.
        let (handle, points) = unsafe { (&*renderer, slice(points, count).to_vec()) };
        lock(handle)?.store.set_points(id, points)
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_normals(
    renderer: *const Handle,
    id: u64,
    interpolation: *const c_char,
    normals: *const [f32; 3],
    count: usize,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, token) = unsafe { (&*renderer, string(interpolation)?) };
        // SAFETY: `normals` holds `count` values.
        let values = unsafe { slice(normals, count) }.to_vec();
        let normals = Normals {
            interpolation: Interpolation::from_token(&token)?,
            values,
        };
        lock(handle)?.store.set_normals(id, Some(normals))
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_no_normals(renderer: *const Handle, id: u64) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.set_normals(id, None))
}

/// # Safety
/// `renderer` must not have been freed, and `out` must have room for `capacity` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_texcoord_name(
    renderer: *const Handle,
    id: u64,
    out: *mut c_char,
    capacity: usize,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed.
        let name = lock(unsafe { &*renderer })?.store.texcoord_name(id)?;
        let name = CString::new(name.unwrap_or_default())
            .map_err(|_| "the primvar's name holds a NUL".to_owned())?;
        let bytes = name.as_bytes_with_nul();
        if bytes.len() > capacity {
            return Err(format!(
                "the primvar's name {name:?} is longer than {capacity} bytes"
            ));
        }
        // SAFETY: the delegate passes `capacity` bytes at `out`, and `bytes` is no longer than that.
        unsafe {
            out.cast::<u8>()
                .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
        };
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_texcoord(
    renderer: *const Handle,
    id: u64,
    name: *const c_char,
    interpolation: *const c_char,
    values: *const [f32; 2],
    count: usize,
    refined: *const CRefinedTexcoord,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and NUL-terminated strings.
        let (handle, name, token) = unsafe { (&*renderer, string(name)?, string(interpolation)?) };
        // SAFETY: `values` holds `count` values.
        let values = unsafe { slice(values, count) }.to_vec();
        let texcoord = Texcoord {
            name,
            interpolation: Interpolation::from_token(&token)?,
            values,
            // SAFETY: `refined` is null or points at a refined texcoord.
            refined: unsafe { refined.as_ref() }.map(|r| RefinedTexcoord {
                // SAFETY: its indices and stencils are as long as their counts.
                face_vertex_indices: unsafe { slice(r.face_vertex_indices, r.index_count) }
                    .to_vec(),
                stencils: unsafe { stencils(&r.stencils) },
            }),
        };
        lock(handle)?.store.set_texcoord(id, Some(texcoord))
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_no_texcoord(renderer: *const Handle, id: u64) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.set_texcoord(id, None))
}

/// # Safety
/// `renderer` must not have been freed, and `matrix` must point at 16 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_transform(
    renderer: *const Handle,
    id: u64,
    matrix: *const [f64; 16],
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and 16 matrix values.
        let (handle, matrix) = unsafe { (&*renderer, *matrix) };
        lock(handle)?.store.set_transform(id, matrix)
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_visible(renderer: *const Handle, id: u64, visible: bool) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.set_visible(id, visible))
}

/// # Safety
/// `renderer` must not have been freed, and `tag` must be a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_render_tag(
    renderer: *const Handle,
    id: u64,
    tag: *const c_char,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, tag) = unsafe { (&*renderer, string(tag)?) };
        lock(handle)?.store.set_render_tag(id, tag)
    })
}

/// # Safety
/// `renderer` must not have been freed, and `material` must be a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_material(
    renderer: *const Handle,
    id: u64,
    material: *const c_char,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, material) = unsafe { (&*renderer, string(material)?) };
        lock(handle)?.store.set_material(id, material)
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_instancer(
    renderer: *const Handle,
    id: u64,
    instancer: *const c_char,
    indices: *const i32,
    count: usize,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, instancer) = unsafe { (&*renderer, path(instancer)?) };
        let instancing = instancer.map(|instancer| Instancing {
            instancer,
            // SAFETY: `indices` holds `count` values.
            indices: unsafe { slice(indices, count) }.to_vec(),
        });
        lock(handle)?.store.set_instancing(id, instancing)
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_mesh_categories(
    renderer: *const Handle,
    id: u64,
    categories: *const *const c_char,
    count: usize,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and `count` values.
        let (handle, categories) = unsafe { (&*renderer, slice(categories, count)) };
        let categories = (categories.iter())
            // SAFETY: each category is a NUL-terminated string.
            .map(|&c| unsafe { string(c) })
            .collect::<Result<_, _>>()?;
        lock(handle)?.store.set_categories(id, categories)
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_instancer_new(
    renderer: *const Handle,
    path: *const c_char,
    out: *mut u64,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, path) = unsafe { (&*renderer, string(path)?) };
        let id = lock(handle)?.store.insert_instancer(path);
        // SAFETY: the delegate passes room for one value at `out`.
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_instancer_free(renderer: *const Handle, id: u64) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.remove_instancer(id))
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_instancer_parent(
    renderer: *const Handle,
    id: u64,
    parent: *const c_char,
    indices: *const i32,
    count: usize,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, parent) = unsafe { (&*renderer, path(parent)?) };
        let parent = parent.map(|instancer| Instancing {
            instancer,
            // SAFETY: `indices` holds `count` values.
            indices: unsafe { slice(indices, count) }.to_vec(),
        });
        lock(handle)?.store.set_instancer_parent(id, parent)
    })
}

/// # Safety
/// `renderer` must not have been freed. `counts` must hold `count` values, and `categories` as many strings as they add up to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_instancer_categories(
    renderer: *const Handle,
    id: u64,
    counts: *const usize,
    count: usize,
    categories: *const *const c_char,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and `count` counts.
        let (handle, counts) = unsafe { (&*renderer, slice(counts, count)) };
        // SAFETY: `categories` holds as many strings as `counts` adds up to.
        let tokens = unsafe { slice(categories, counts.iter().sum()) };
        let mut instances = Vec::with_capacity(count);
        let mut rest = tokens;
        for &n in counts {
            let (now, later) = rest.split_at(n);
            rest = later;
            // SAFETY: each of them is a NUL-terminated string.
            let set = (now.iter()).map(|&c| unsafe { string(c) });
            instances.push(set.collect::<Result<_, _>>()?);
        }
        let categories = InstanceCategories::new(instances);
        lock(handle)?.store.set_instance_categories(id, categories)
    })
}

/// # Safety
/// `renderer` must not have been freed, and `matrix` must point at 16 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_instancer_transform(
    renderer: *const Handle,
    id: u64,
    matrix: *const [f64; 16],
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and 16 matrix values.
        let (handle, matrix) = unsafe { (&*renderer, *matrix) };
        lock(handle)?.store.set_instancer_transform(id, matrix)
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_instancer_primvars(
    renderer: *const Handle,
    id: u64,
    primvars: *const CInstancePrimvars,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and arrays as long as their counts.
        let (handle, p) = unsafe { (&*renderer, &*primvars) };
        // SAFETY: each primvar array is null or as long as its count.
        let primvars = unsafe {
            InstancePrimvars {
                transforms: primvar(p.transforms, p.transform_count),
                translations: primvar(p.translations, p.translation_count),
                rotations: primvar(p.rotations, p.rotation_count),
                scales: primvar(p.scales, p.scale_count),
            }
        };
        lock(handle)?.store.set_instance_primvars(id, primvars)
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_material_new(
    renderer: *const Handle,
    path: *const c_char,
    out: *mut u64,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, path) = unsafe { (&*renderer, string(path)?) };
        let id = lock(handle)?.store.insert_material(path);
        // SAFETY: the delegate passes room for one value at `out`.
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_material_free(renderer: *const Handle, id: u64) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.remove_material(id))
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_material_network(
    renderer: *const Handle,
    id: u64,
    network: *const CNetwork,
    dirty: *mut bool,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a network whose arrays and strings are valid.
        let (handle, network) = unsafe { (&*renderer, self::network(&*network)?) };
        let changed = lock(handle)?.store.set_network(id, network)?;
        // SAFETY: the delegate passes room for one value at `dirty`.
        unsafe { dirty.write(changed) };
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_curves_new(
    renderer: *const Handle,
    path: *const c_char,
    out: *mut u64,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, path) = unsafe { (&*renderer, string(path)?) };
        let id = lock(handle)?.store.insert_curves(path);
        // SAFETY: the delegate passes room for one value at `out`.
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_curves_free(renderer: *const Handle, id: u64) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.remove_curves(id))
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_curves_pulled(renderer: *const Handle, id: u64, bytes: usize) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.pulled_curves(id, bytes))
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_light_new(
    renderer: *const Handle,
    path: *const c_char,
    out: *mut u64,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and a NUL-terminated string.
        let (handle, path) = unsafe { (&*renderer, string(path)?) };
        let id = lock(handle)?.store.insert_light(path);
        // SAFETY: the delegate passes room for one value at `out`.
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_light_free(renderer: *const Handle, id: u64) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.remove_light(id))
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_light_params(
    renderer: *const Handle,
    id: u64,
    params: *const CLight,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and the light's parameters.
        let (handle, p) = unsafe { (&*renderer, &*params) };
        // SAFETY: the light's type is a NUL-terminated string.
        let shape = match unsafe { string(p.light_type)? }.as_str() {
            "distantLight" => Shape::Distant { angle: p.angle },
            "sphereLight" => Shape::Sphere { radius: p.radius },
            "rectLight" => Shape::Rect {
                width: p.width,
                height: p.height,
            },
            "diskLight" => Shape::Disk { radius: p.radius },
            "cylinderLight" => Shape::Cylinder {
                length: p.length,
                radius: p.radius,
            },
            "domeLight" => Shape::Dome,
            other => return Err(format!("Pika draws no {other}")),
        };
        let params = LightParams {
            intensity: p.intensity,
            exposure: p.exposure,
            color: p.color,
            normalize: p.normalize,
            shape,
            visible: p.visible,
            shadow: p.shadow,
        };
        lock(handle)?.store.set_light_params(id, params)
    })
}

/// # Safety
/// `renderer` must not have been freed, and `matrix` must point at 16 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_light_transform(
    renderer: *const Handle,
    id: u64,
    matrix: *const [f64; 16],
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and 16 matrix values.
        let (handle, matrix) = unsafe { (&*renderer, *matrix) };
        lock(handle)?.store.set_light_transform(id, matrix)
    })
}

/// # Safety
/// `renderer` must not have been freed, and `file` and `format` must be NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_light_texture(
    renderer: *const Handle,
    id: u64,
    file: *const c_char,
    format: *const c_char,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and NUL-terminated strings.
        let (handle, file, format) = unsafe { (&*renderer, string(file)?, string(format)?) };
        let texture = Texture { file, format };
        lock(handle)?.store.set_light_texture(id, texture)
    })
}

/// # Safety
/// `renderer` must not have been freed, and `light` and `shadow` must be NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_light_link(
    renderer: *const Handle,
    id: u64,
    light: *const c_char,
    shadow: *const c_char,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and NUL-terminated strings.
        let (handle, light, shadow) = unsafe { (&*renderer, string(light)?, string(shadow)?) };
        let link = Link { light, shadow };
        lock(handle)?.store.set_light_link(id, link)
    })
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_counted_new(
    renderer: *const Handle,
    prim_type: *const c_char,
    path: *const c_char,
    out: *mut u64,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed and NUL-terminated strings.
        let (handle, prim_type, path) = unsafe { (&*renderer, string(prim_type)?, string(path)?) };
        let id = lock(handle)?.store.insert_counted(prim_type, path);
        // SAFETY: the delegate passes room for one value at `out`.
        unsafe { out.write(id) };
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_counted_free(renderer: *const Handle, id: u64) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.store.remove_counted(id))
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_sync_begin(renderer: *const Handle) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed.
        lock(unsafe { &*renderer })?.begin_sync();
        Ok(())
    })
}

/// # Safety
/// `renderer` must not have been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_sync_end(renderer: *const Handle) -> i32 {
    // SAFETY: the delegate passes a renderer it has not freed.
    call(|| lock(unsafe { &*renderer })?.end_sync())
}

/// # Safety
/// `renderer` must not have been freed, and every other pointer must be valid for the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pika_stats(
    renderer: *const Handle,
    out: *mut CStat,
    capacity: usize,
    count: *mut usize,
) -> i32 {
    call(|| {
        // SAFETY: the delegate passes a renderer it has not freed.
        let pairs = lock(unsafe { &*renderer })?.stats.host();
        if pairs.len() > capacity {
            return Err(format!("{} stats do not fit in {capacity}", pairs.len()));
        }
        for (i, (key, value)) in pairs.iter().enumerate() {
            let mut stat = CStat {
                key: [0; 48],
                value: *value,
            };
            if key.len() >= stat.key.len() {
                return Err(format!("the stat key {key} is too long for pika_stat"));
            }
            for (c, b) in stat.key.iter_mut().zip(key.bytes()) {
                *c = b as c_char;
            }
            // SAFETY: `i` is below `capacity`, and the delegate passes room for that many stats.
            unsafe { out.add(i).write(stat) };
        }
        // SAFETY: the delegate passes room for one value.
        unsafe { count.write(pairs.len()) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn a_panic_says_what_it_said() {
        let payloads: [Box<dyn Any + Send>; 3] = [
            Box::new("a str"),
            Box::new(String::from("a string")),
            Box::new(7u8),
        ];
        let messages: Vec<String> = payloads.iter().map(|p| panic_message(p.as_ref())).collect();
        assert_eq!(messages, ["a str", "a string", "unknown payload"]);
    }

    fn last_error() -> String {
        // SAFETY: the pointer is valid until the next failing call on this thread.
        unsafe { CStr::from_ptr(pika_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn ok_leaves_no_error() {
        assert_eq!(call(|| Ok(())), OK);
    }

    #[test]
    fn error_becomes_status_and_message() {
        assert_eq!(call(|| Err("no device".into())), ERROR);
        assert_eq!(last_error(), "no device");
    }

    #[test]
    fn panic_becomes_status_and_message() {
        assert_eq!(call(|| panic!("index out of range")), PANIC);
        assert!(
            last_error().contains("index out of range"),
            "{}",
            last_error()
        );
    }

    #[test]
    fn panic_while_locked_poisons_later_calls() {
        let handle = Mutex::new(());
        let use_lock = || {
            let _guard = handle.lock().map_err(|_| "poisoned".to_string())?;
            Ok(())
        };
        assert_eq!(call(use_lock), OK);
        let panic_while_locked = || {
            let _guard = handle.lock().unwrap();
            panic!("bug");
        };
        assert_eq!(call(panic_while_locked), PANIC);
        // The same call passed before the panic, so the panic is why it fails now.
        assert_eq!(call(use_lock), ERROR);
        assert_eq!(last_error(), "poisoned");
    }
}
