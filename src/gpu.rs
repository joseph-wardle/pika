//! The Vulkan instance and device, and the buffers and pipelines built on them.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;

/// Pika needs Vulkan 1.3 for dynamic rendering and synchronization2.
pub const REQUIRED_API: u32 = vk::API_VERSION_1_3;

const VALIDATION_LAYER: &std::ffi::CStr = c"VK_LAYER_KHRONOS_validation";

pub struct DeviceInfo {
    pub handle: vk::PhysicalDevice,
    pub name: String,
    pub kind: vk::PhysicalDeviceType,
    pub api_version: u32,
    pub vram_bytes: u64,
    pub ray_query: bool,
    pub memory_budget: bool,
    /// The first queue family with graphics, compute and timestamps.
    pub queue_family: Option<u32>,
    pub timestamp_bits: u32,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period: f32,
}

impl DeviceInfo {
    pub fn unsuitable_reason(&self) -> Option<&'static str> {
        if self.kind == vk::PhysicalDeviceType::CPU {
            Some("CPU device")
        } else if self.api_version < REQUIRED_API {
            Some("needs Vulkan 1.3")
        } else if self.queue_family.is_none() {
            Some("no graphics+compute queue with timestamps")
        } else {
            None
        }
    }
}

pub fn choose(devices: &[DeviceInfo]) -> Option<usize> {
    let rank = |kind| match kind {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        _ => 3,
    };
    devices
        .iter()
        .enumerate()
        .filter(|(_, d)| d.unsuitable_reason().is_none())
        .min_by_key(|(_, d)| (rank(d.kind), std::cmp::Reverse(d.vram_bytes)))
        .map(|(i, _)| i)
}

pub fn memory_type(
    types: &[vk::MemoryType],
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    (0..types.len() as u32)
        .find(|&i| type_bits & (1 << i) != 0 && types[i as usize].property_flags.contains(flags))
        .ok_or_else(|| format!("no memory type has {flags:?} (allowed types {type_bits:#b})"))
}

pub fn version_string(v: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(v),
        vk::api_version_minor(v),
        vk::api_version_patch(v)
    )
}

pub struct Instance {
    // `entry` keeps libvulkan loaded, so it must outlive `raw`.
    _entry: ash::Entry,
    raw: ash::Instance,
    // Boxed, because the messenger's callback holds a pointer to it.
    messages: Box<AtomicU32>,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub loader_version: u32,
    pub devices: Vec<DeviceInfo>,
}

impl Instance {
    pub fn new() -> Result<Self, String> {
        // SAFETY: loading libvulkan runs its initialisers, and the system's loader is trusted.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| {
            format!(
                "could not load the Vulkan loader (libvulkan.so.1): {e}. \
                 Install it (RHEL: `dnf install vulkan-loader`, Ubuntu: `apt install libvulkan1`) \
                 and a GPU driver."
            )
        })?;

        // SAFETY: `entry` holds a loaded Vulkan library.
        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|e| format!("vkEnumerateInstanceVersion failed: {e}"))?
            .unwrap_or(vk::API_VERSION_1_0);
        if loader_version < REQUIRED_API {
            return Err(format!(
                "the Vulkan loader is {}; Pika needs 1.3 or newer. Update the Vulkan loader.",
                version_string(loader_version)
            ));
        }

        let validation = validation_found(&entry)?;
        let messages = Box::new(AtomicU32::new(0));

        // The layer leaves sync validation off by default.
        let sync_on = vk::TRUE;
        let mut sync = vk::LayerSettingEXT::default()
            .layer_name(VALIDATION_LAYER)
            .setting_name(c"validate_sync")
            .ty(vk::LayerSettingTypeEXT::BOOL32);
        // ash's `values` takes bytes, so it would count four values instead of one.
        sync.value_count = 1;
        sync.p_values = (&raw const sync_on).cast();
        // The bake's capture reads fewer of a surface's inputs than its vertex stage writes, since
        // the furnace has no lights or reflections. That only wastes interpolation.
        let consumed = c"WARNING-Shader-OutputNotConsumed".as_ptr();
        let mut filter = vk::LayerSettingEXT::default()
            .layer_name(VALIDATION_LAYER)
            .setting_name(c"message_id_filter")
            .ty(vk::LayerSettingTypeEXT::STRING);
        filter.value_count = 1;
        filter.p_values = (&raw const consumed).cast();
        let settings = [sync, filter];
        let mut layer_settings = vk::LayerSettingsCreateInfoEXT::default().settings(&settings);
        let mut messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(count_message))
            .user_data((&raw const *messages).cast_mut().cast());

        let app = vk::ApplicationInfo::default()
            .application_name(c"pika")
            .api_version(REQUIRED_API);
        let layers = [VALIDATION_LAYER.as_ptr()];
        let extensions = [
            vk::EXT_DEBUG_UTILS_NAME.as_ptr(),
            vk::EXT_LAYER_SETTINGS_NAME.as_ptr(),
        ];
        let mut create_info = vk::InstanceCreateInfo::default().application_info(&app);
        if validation {
            // The chained messenger also reports on vkCreateInstance itself.
            create_info = create_info
                .enabled_layer_names(&layers)
                .enabled_extension_names(&extensions)
                .push_next(&mut layer_settings)
                .push_next(&mut messenger_info);
        }
        // SAFETY: `create_info` and everything it points to outlive the call.
        let raw = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| format!("vkCreateInstance failed: {e}"))?;

        // From here on `raw` must be destroyed if anything fails, so build `Self` first.
        let mut instance = Self {
            messenger: None,
            messages,
            raw,
            loader_version,
            devices: Vec::new(),
            _entry: entry,
        };
        if validation {
            let loader = ash::ext::debug_utils::Instance::new(&instance._entry, &instance.raw);
            // SAFETY: debug_utils is enabled, and `user_data` outlives the messenger.
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
                .map_err(|e| format!("vkCreateDebugUtilsMessengerEXT failed: {e}"))?;
            instance.messenger = Some((loader, messenger));
        }
        // SAFETY: the instance is alive.
        let physical = unsafe { instance.raw.enumerate_physical_devices() }
            .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e}"))?;
        instance.devices = physical
            .into_iter()
            .map(|pd| instance.describe(pd))
            .collect::<Result<_, _>>()?;
        Ok(instance)
    }

    /// `None` if the validation layer wasn't found.
    pub fn validation_messages(&self) -> Option<u32> {
        self.messenger
            .as_ref()
            .map(|_| self.messages.load(Ordering::Relaxed))
    }

    fn describe(&self, pd: vk::PhysicalDevice) -> Result<DeviceInfo, String> {
        // SAFETY: `pd` came from this instance, which is alive.
        let (props, memory, families, extensions) = unsafe {
            (
                self.raw.get_physical_device_properties(pd),
                self.raw.get_physical_device_memory_properties(pd),
                self.raw.get_physical_device_queue_family_properties(pd),
                self.raw.enumerate_device_extension_properties(pd),
            )
        };
        let extensions =
            extensions.map_err(|e| format!("vkEnumerateDeviceExtensionProperties failed: {e}"))?;

        let name = props
            .device_name_as_c_str()
            .map_or_else(|_| "<unnamed>".into(), |n| n.to_string_lossy().into_owned());
        let vram_bytes = memory
            .memory_heaps_as_slice()
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .sum();
        let has = |name| {
            extensions
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(name))
        };
        let ray_query = has(vk::KHR_RAY_QUERY_NAME);
        let memory_budget = has(vk::EXT_MEMORY_BUDGET_NAME);
        let wanted = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let queue_family = families
            .iter()
            .position(|f| f.queue_flags.contains(wanted) && f.timestamp_valid_bits > 0);

        Ok(DeviceInfo {
            handle: pd,
            name,
            kind: props.device_type,
            api_version: props.api_version,
            vram_bytes,
            ray_query,
            memory_budget,
            queue_family: queue_family.map(|i| i as u32),
            timestamp_bits: queue_family.map_or(0, |i| families[i].timestamp_valid_bits),
            timestamp_period: props.limits.timestamp_period,
        })
    }

    pub fn open(&self, index: usize) -> Result<Device<'_>, String> {
        let info = &self.devices[index];
        let queue_family = info.queue_family.ok_or_else(|| {
            format!(
                "{} has no graphics+compute queue with timestamps",
                info.name
            )
        })?;
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        // Scalar block layout matches slangc's pointer layout and `repr(C)`. A float3 that follows a
        // float3 sits at offset 12.
        let mut vulkan13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .scalar_block_layout(true)
            .draw_indirect_count(true);
        let features = vk::PhysicalDeviceFeatures::default()
            .multi_draw_indirect(true)
            .draw_indirect_first_instance(true)
            .independent_blend(true)
            .fragment_stores_and_atomics(true)
            .shader_clip_distance(true)
            .texture_compression_bc(true);
        let extensions = [vk::EXT_MEMORY_BUDGET_NAME.as_ptr()];
        let extensions = &extensions[..usize::from(info.memory_budget)];
        let create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&features)
            .enabled_extension_names(extensions)
            .push_next(&mut vulkan12)
            .push_next(&mut vulkan13);
        // SAFETY: the physical device belongs to this instance, and `create_info` outlives the call.
        let raw =
            unsafe { self.raw.create_device(info.handle, &create_info, None) }.map_err(|e| {
                format!(
                    "vkCreateDevice on {} failed: {e}. Pika needs multiDrawIndirect, \
                 drawIndirectFirstInstance, independentBlend, textureCompressionBC, \
                 fragmentStoresAndAtomics, shaderClipDistance, scalarBlockLayout and \
                 drawIndirectCount.",
                    info.name
                )
            })?;
        // SAFETY: the device was created with one queue in `queue_family`.
        let queue = unsafe { raw.get_device_queue(queue_family, 0) };
        // SAFETY: the physical device belongs to this instance, which is alive.
        let memory = unsafe { self.raw.get_physical_device_memory_properties(info.handle) };
        let ceiling = match std::env::var("PIKA_BUDGET") {
            Ok(s) if !s.is_empty() => Some(
                (s.parse::<u64>())
                    .map_err(|_| format!("PIKA_BUDGET {s} is not a number of bytes"))?,
            ),
            _ => None,
        };
        Ok(Device {
            instance: self,
            physical: info.handle,
            raw,
            queue_family,
            queue,
            timestamp_bits: info.timestamp_bits,
            timestamp_period: info.timestamp_period,
            memory_types: memory.memory_types_as_slice().to_vec(),
            memory_budget: info.memory_budget,
            ceiling,
        })
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        if let Some((loader, messenger)) = &self.messenger {
            // SAFETY: the messenger was created on this instance and is destroyed only here.
            unsafe { loader.destroy_debug_utils_messenger(*messenger, None) };
        }
        // SAFETY: every `Device` borrows this instance, so none of them outlives it.
        unsafe { self.raw.destroy_instance(None) };
    }
}

fn validation_found(entry: &ash::Entry) -> Result<bool, String> {
    // SAFETY: `entry` holds a loaded Vulkan library.
    let layers = unsafe { entry.enumerate_instance_layer_properties() }
        .map_err(|e| format!("vkEnumerateInstanceLayerProperties failed: {e}"))?;
    if !layers
        .iter()
        .any(|l| l.layer_name_as_c_str() == Ok(VALIDATION_LAYER))
    {
        return Ok(false);
    }
    // SAFETY: `entry` holds a loaded Vulkan library.
    let extensions =
        unsafe { entry.enumerate_instance_extension_properties(Some(VALIDATION_LAYER)) }
            .map_err(|e| format!("vkEnumerateInstanceExtensionProperties failed: {e}"))?;
    if !extensions
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(vk::EXT_LAYER_SETTINGS_NAME))
    {
        return Err(
            "the Vulkan validation layer is too old to provide VK_EXT_layer_settings. \
             Point VK_ADD_LAYER_PATH at Vulkan SDK 1.3.268 or newer."
                .into(),
        );
    }
    Ok(true)
}

unsafe extern "system" fn count_message(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    messages: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the layer passes valid data, and `messages` outlives the messenger.
    let (text, messages) = unsafe { ((*data).message_as_c_str(), &*messages.cast::<AtomicU32>()) };
    messages.fetch_add(1, Ordering::Relaxed);
    let text = text.map_or("<no message>".into(), |t| t.to_string_lossy());
    eprintln!("validation: {text}");
    vk::FALSE
}

pub struct Device<'a> {
    instance: &'a Instance,
    physical: vk::PhysicalDevice,
    pub raw: ash::Device,
    pub queue_family: u32,
    pub queue: vk::Queue,
    pub timestamp_bits: u32,
    pub timestamp_period: f32,
    pub memory_types: Vec<vk::MemoryType>,
    memory_budget: bool,
    /// `PIKA_BUDGET` in bytes, which replaces each device-local heap's budget.
    ceiling: Option<u64>,
}

impl Device<'_> {
    pub fn limits(&self) -> vk::PhysicalDeviceLimits {
        // SAFETY: the physical device belongs to this instance, which is alive.
        unsafe { (self.instance.raw).get_physical_device_properties(self.physical) }.limits
    }

    /// Use and budget for each heap, by index. Each heap is judged on its own, because the small
    /// CPU-writable device-local heap holds no textures however free it is.
    pub fn heaps(&self) -> Vec<Heap> {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default();
        if self.memory_budget {
            properties = properties.push_next(&mut budget);
        }
        // SAFETY: the device belongs to this instance, which is alive, and `budget` is chained only
        // when the extension is enabled.
        unsafe {
            (self.instance.raw)
                .get_physical_device_memory_properties2(self.physical, &mut properties)
        };
        let heaps = properties.memory_properties.memory_heaps_as_slice();
        (0..heaps.len())
            .map(|i| {
                let local = heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
                Heap {
                    used: budget.heap_usage[i],
                    allowed: match (local, self.ceiling) {
                        (true, Some(ceiling)) => ceiling,
                        _ => budget.heap_budget[i],
                    },
                }
            })
            .collect()
    }

    pub fn heap(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Result<usize, String> {
        let i = memory_type(&self.memory_types, type_bits, flags)?;
        Ok(self.memory_types[i as usize].heap_index as usize)
    }
}

/// Bytes used and allowed. Both are 0 without `VK_EXT_memory_budget`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Heap {
    pub used: u64,
    pub allowed: u64,
}

/// The first heap that `needs` (bytes per heap) would overflow. A heap with an unknown budget
/// takes anything.
pub fn overflow(heaps: &[Heap], needs: &[u64]) -> Option<usize> {
    (0..heaps.len()).find(|&i| {
        let h = heaps[i];
        needs[i] > 0 && h.allowed > 0 && h.used + needs[i] > h.allowed
    })
}

impl Drop for Device<'_> {
    fn drop(&mut self) {
        // SAFETY: every object on this device borrows it, so all of them are destroyed and idle.
        unsafe { self.raw.destroy_device(None) };
    }
}

pub fn allocate(
    device: &Device,
    needs: vk::MemoryRequirements,
    flags: vk::MemoryPropertyFlags,
    allocate_flags: vk::MemoryAllocateFlags,
) -> Result<vk::DeviceMemory, String> {
    let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(allocate_flags);
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(needs.size)
        .memory_type_index(memory_type(
            &device.memory_types,
            needs.memory_type_bits,
            flags,
        )?)
        .push_next(&mut flags_info);
    // SAFETY: the device is alive and `info` outlives the call.
    unsafe { device.raw.allocate_memory(&info, None) }.map_err(|e| {
        format!(
            "vkAllocateMemory ({} bytes, {flags:?}) failed: {e}",
            needs.size
        )
    })
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Memory {
    pub device: u64,
    pub host: u64,
}

impl std::ops::AddAssign for Memory {
    fn add_assign(&mut self, other: Self) {
        self.device += other.device;
        self.host += other.host;
    }
}

/// Only for plain values without padding, such as floats, integers and the shaders' `repr(C)`
/// records.
pub fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: callers pass plain data without padding, so every byte is initialized.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

/// Handles start null, so a failed `new` can drop a partly built buffer.
pub struct Buffer {
    // Owners keep the `Device` alive longer than their buffers, by field order.
    device: ash::Device,
    pub raw: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    /// 0 for a host buffer without SHADER_DEVICE_ADDRESS usage.
    pub address: vk::DeviceAddress,
    mapped: *mut u8,
}

// SAFETY: `mapped` is memory this buffer owns, and it is only reached through `&mut self`.
unsafe impl Send for Buffer {}

impl Buffer {
    pub fn device_local(
        device: &Device,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, String> {
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let mut b = Self::create(device, size, usage)?;
        // SAFETY: the buffer was created on this device, which is alive.
        let needs = unsafe { device.raw.get_buffer_memory_requirements(b.raw) };
        b.memory = allocate(
            device,
            needs,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryAllocateFlags::DEVICE_ADDRESS,
        )?;
        // SAFETY: the buffer was created on this device, and the memory was just allocated for it.
        unsafe { device.raw.bind_buffer_memory(b.raw, b.memory, 0) }
            .map_err(|e| format!("vkBindBufferMemory failed: {e}"))?;
        let info = vk::BufferDeviceAddressInfo::default().buffer(b.raw);
        // SAFETY: the buffer was created with SHADER_DEVICE_ADDRESS usage and its memory is bound.
        b.address = unsafe { device.raw.get_buffer_device_address(&info) };
        Ok(b)
    }

    /// `flags` must include HOST_VISIBLE and HOST_COHERENT.
    pub fn host(
        device: &Device,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: vk::MemoryPropertyFlags,
    ) -> Result<Self, String> {
        let mut b = Self::create(device, size, usage)?;
        // SAFETY: the buffer was created on this device, which is alive.
        let needs = unsafe { device.raw.get_buffer_memory_requirements(b.raw) };
        let addressed = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let allocate_flags = match addressed {
            true => vk::MemoryAllocateFlags::DEVICE_ADDRESS,
            false => vk::MemoryAllocateFlags::empty(),
        };
        b.memory = allocate(device, needs, flags, allocate_flags)?;
        // SAFETY: the buffer was created on this device, and the memory was just allocated for it.
        unsafe { device.raw.bind_buffer_memory(b.raw, b.memory, 0) }
            .map_err(|e| format!("vkBindBufferMemory failed: {e}"))?;
        if addressed {
            let info = vk::BufferDeviceAddressInfo::default().buffer(b.raw);
            // SAFETY: the buffer was created with SHADER_DEVICE_ADDRESS usage and its memory is bound.
            b.address = unsafe { device.raw.get_buffer_device_address(&info) };
        }
        // Freeing the memory in `drop` also unmaps it.
        // SAFETY: the memory is host visible and not mapped yet.
        let mapped = unsafe {
            device
                .raw
                .map_memory(b.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        };
        b.mapped = mapped
            .map_err(|e| format!("vkMapMemory failed: {e}"))?
            .cast();
        Ok(b)
    }

    fn info(size: u64, usage: vk::BufferUsageFlags) -> vk::BufferCreateInfo<'static> {
        // Vulkan doesn't allow empty buffers.
        vk::BufferCreateInfo::default()
            .size(size.max(16))
            .usage(usage)
    }

    fn create(device: &Device, size: u64, usage: vk::BufferUsageFlags) -> Result<Self, String> {
        let mut b = Self {
            device: device.raw.clone(),
            raw: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size,
            address: 0,
            mapped: std::ptr::null_mut(),
        };
        let info = Self::info(size, usage);
        // SAFETY: the device is alive and `info` outlives the call.
        b.raw = unsafe { device.raw.create_buffer(&info, None) }
            .map_err(|e| format!("vkCreateBuffer ({size} bytes, {usage:?}) failed: {e}"))?;
        Ok(b)
    }

    /// The caller must have waited for any GPU work that uses the buffer.
    pub fn bytes(&mut self) -> &mut [u8] {
        assert!(!self.mapped.is_null(), "a device-local buffer has no bytes");
        // SAFETY: `mapped` covers the whole memory, which is at least `size` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.mapped, self.size as usize) }
    }

    pub fn memory(&self) -> Memory {
        match self.mapped.is_null() {
            true => Memory {
                device: self.size,
                host: 0,
            },
            false => Memory {
                device: 0,
                host: self.size,
            },
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the handles came from this device or are null, and the device is idle.
        unsafe {
            self.device.destroy_buffer(self.raw, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

pub fn graphics(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    module: vk::ShaderModule,
    entries: [&std::ffi::CStr; 2],
    colors: &[(vk::Format, vk::ColorComponentFlags)],
    depth_format: vk::Format,
    depth: vk::PipelineDepthStencilStateCreateInfo,
) -> Result<vk::Pipeline, String> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(entries[0]),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(module)
            .name(entries[1]),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    // USD's counter-clockwise front faces wind clockwise here, because y isn't flipped.
    // hydra/images/behind.usda fails if this is reversed.
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_attachments: Vec<_> = (colors.iter())
        .map(|&(_, mask)| vk::PipelineColorBlendAttachmentState::default().color_write_mask(mask))
        .collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let formats: Vec<_> = colors.iter().map(|&(format, _)| format).collect();
    let dynamic = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&formats)
        .depth_attachment_format(depth_format);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    // SAFETY: `module` and `layout` came from this live device, and `info` outlives the call.
    unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }
        .map(|p| p[0])
        .map_err(|(_, e)| format!("vkCreateGraphicsPipelines ({colors:?}) failed: {e}"))
}

/// A compute pass. Its shaders read only push constants and walk their items in a grid-stride
/// loop.
pub struct Compute {
    // The owner's device table. The owner's device outlives this, by field order.
    device: ash::Device,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Compute {
    /// Must match the shaders' `numthreads(64, 1, 1)`.
    const GROUP_SIZE: u64 = 64;
    /// The fewest groups Vulkan guarantees in one dispatch dimension.
    const MAX_GROUPS: u64 = 65535;

    pub fn new(
        device: &Device,
        spirv: &[u32],
        name: &std::ffi::CStr,
        push_size: usize,
    ) -> Result<Self, String> {
        let d = &device.raw;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push_size as u32)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
        // SAFETY: the device is alive and `layout_info` outlives the call.
        let layout = unsafe { d.create_pipeline_layout(&layout_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout failed: {e}"))?;
        let mut c = Self {
            device: d.clone(),
            layout,
            pipeline: vk::Pipeline::null(),
        };
        let module_info = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: the device is alive and `module_info` outlives the call.
        let module = unsafe { d.create_shader_module(&module_info, None) }
            .map_err(|e| format!("vkCreateShaderModule failed: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(name);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(c.layout);
        // SAFETY: `module` and the layout came from this live device, and `info` outlives the call.
        let built = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        // SAFETY: the pipeline is built, so nothing uses the shader module any more.
        unsafe { d.destroy_shader_module(module, None) };
        c.pipeline = built
            .map(|p| p[0])
            .map_err(|(_, e)| format!("vkCreateComputePipelines failed: {e}"))?;
        Ok(c)
    }

    /// Records one dispatch per range, outside a render pass. `push(first, count, stride)` must
    /// return a `repr(C)` struct without padding.
    pub fn record<P: Copy>(
        &self,
        cb: vk::CommandBuffer,
        ranges: &[std::ops::Range<u32>],
        push: impl Fn(u32, u32, u32) -> P,
    ) {
        let d = &self.device;
        // SAFETY: recording outside a render pass, with a pipeline from this device.
        unsafe { d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline) };
        for r in ranges.iter().filter(|r| !r.is_empty()) {
            let count = r.end - r.start;
            let groups = (count as u64)
                .div_ceil(Self::GROUP_SIZE)
                .min(Self::MAX_GROUPS);
            let constants = push(r.start, count, (groups * Self::GROUP_SIZE) as u32);
            let bytes = bytes(std::slice::from_ref(&constants));
            // SAFETY: the layout was created on this device.
            unsafe {
                d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                d.cmd_dispatch(cb, groups as u32, 1, 1);
            }
        }
    }
}

impl Drop for Compute {
    fn drop(&mut self) {
        // SAFETY: the handles came from this device or are null, and the device is idle.
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(kind: vk::PhysicalDeviceType, api_version: u32, vram_gib: u64) -> DeviceInfo {
        DeviceInfo {
            handle: vk::PhysicalDevice::null(),
            name: format!("{kind:?}"),
            kind,
            api_version,
            vram_bytes: vram_gib << 30,
            ray_query: false,
            memory_budget: false,
            queue_family: Some(0),
            timestamp_bits: 64,
            timestamp_period: 1.0,
        }
    }

    fn memory(flags: vk::MemoryPropertyFlags) -> vk::MemoryType {
        vk::MemoryType {
            property_flags: flags,
            heap_index: 0,
        }
    }

    #[test]
    fn memory_type_needs_all_flags_and_an_allowed_type() {
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let types = [
            memory(vk::MemoryPropertyFlags::DEVICE_LOCAL),
            memory(vk::MemoryPropertyFlags::HOST_VISIBLE),
            memory(host),
            memory(host | vk::MemoryPropertyFlags::HOST_CACHED),
        ];
        assert_eq!(memory_type(&types, 0b1111, host), Ok(2));
        // Type 2 has the properties but is not among the allowed types.
        assert_eq!(memory_type(&types, 0b1011, host), Ok(3));
        assert!(memory_type(&types, 0b0011, host).is_err());
    }

    #[test]
    fn each_heap_holds_only_its_own_allocations() {
        // VRAM, host memory, and NVIDIA's small CPU-writable window into VRAM.
        let heap = |used, allowed| Heap { used, allowed };
        let heaps = [heap(10, 12), heap(0, 100), heap(1, 4)];
        assert_eq!(overflow(&heaps, &[2, 50, 3]), None);
        assert_eq!(overflow(&heaps, &[0, 0, 0]), None);
        // Negative control: the needs fit the free bytes summed over heaps, but not heap 0's.
        assert_eq!(overflow(&heaps, &[3, 0, 0]), Some(0));
        assert_eq!(overflow(&heaps, &[0, 101, 0]), Some(1));
        assert_eq!(overflow(&heaps, &[0, 0, 4]), Some(2));
        // A heap whose budget the driver doesn't report takes anything.
        assert_eq!(overflow(&[heap(0, 0)], &[1 << 40]), None);
    }

    #[test]
    fn prefers_discrete_over_larger_integrated() {
        let devices = [
            device(vk::PhysicalDeviceType::INTEGRATED_GPU, REQUIRED_API, 32),
            device(vk::PhysicalDeviceType::DISCRETE_GPU, REQUIRED_API, 16),
        ];
        assert_eq!(choose(&devices), Some(1));
    }

    #[test]
    fn prefers_more_vram_between_discrete() {
        let devices = [
            device(vk::PhysicalDeviceType::DISCRETE_GPU, REQUIRED_API, 12),
            device(vk::PhysicalDeviceType::DISCRETE_GPU, REQUIRED_API, 16),
        ];
        assert_eq!(choose(&devices), Some(1));
    }

    #[test]
    fn rejects_cpu_old_api_and_missing_queue() {
        let mut no_queue = device(vk::PhysicalDeviceType::DISCRETE_GPU, REQUIRED_API, 16);
        no_queue.queue_family = None;
        let devices = [
            // A software rasteriser such as llvmpipe is never chosen.
            device(vk::PhysicalDeviceType::CPU, REQUIRED_API, 64),
            device(
                vk::PhysicalDeviceType::DISCRETE_GPU,
                vk::API_VERSION_1_2,
                16,
            ),
            no_queue,
        ];
        assert_eq!(choose(&devices), None);
        assert_eq!(devices[0].unsuitable_reason(), Some("CPU device"));
        assert_eq!(devices[1].unsuitable_reason(), Some("needs Vulkan 1.3"));
        assert_eq!(
            devices[2].unsuitable_reason(),
            Some("no graphics+compute queue with timestamps")
        );
    }
}
