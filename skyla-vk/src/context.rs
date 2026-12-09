use anyhow::{anyhow, Context as _, Result};
use ash::vk;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CStr;

pub struct Context {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub(crate) device: ash::Device,
    pub(crate) queue: vk::Queue,
    pub(crate) cmd_pool: vk::CommandPool,
    pub(crate) memory_types: Vec<vk::MemoryType>,
    pub(crate) timestamp_period: f64,
    name: String,
    /// The subgroup size that each pipeline runs with. The kernels give each
    /// row or unit of work one whole subgroup.
    pub subgroup_size: u32,
    /// Whether pipelines can require that subgroup size and full subgroups.
    pub(crate) size_control: bool,
    pub max_allocation_size: u64,
    pub(crate) max_storage_range: u64,
    pub(crate) modules: RefCell<HashMap<&'static str, vk::ShaderModule>>,
}

fn has_extension(available: &[vk::ExtensionProperties], name: &CStr) -> bool {
    available.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
}

/// The device that SKYLA_DEVICE names, else the first integrated GPU, else
/// the first device.
fn pick_device(instance: &ash::Instance) -> Result<vk::PhysicalDevice> {
    let devices = unsafe { instance.enumerate_physical_devices() }?;
    if let Ok(i) = std::env::var("SKYLA_DEVICE") {
        return devices
            .get(i.parse::<usize>()?)
            .copied()
            .ok_or_else(|| anyhow!("SKYLA_DEVICE={i} is out of range ({} devices)", devices.len()));
    }
    devices
        .iter()
        .copied()
        .find(|&d| {
            unsafe { instance.get_physical_device_properties(d) }.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
        })
        .or_else(|| devices.first().copied())
        .ok_or_else(|| anyhow!("no Vulkan device"))
}

impl Context {
    pub fn new() -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| anyhow!("no Vulkan loader ({e}); on macOS, install MoltenVK and the Vulkan loader"))?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"skyla")
            .engine_name(c"skyla-kernel")
            .api_version(vk::API_VERSION_1_1);
        let instance_exts = unsafe { entry.enumerate_instance_extension_properties(None) }?;
        let portability = has_extension(&instance_exts, vk::KHR_PORTABILITY_ENUMERATION_NAME);
        let enabled = [vk::KHR_PORTABILITY_ENUMERATION_NAME.as_ptr()];
        let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        let mut create = vk::InstanceCreateInfo::default().application_info(&app);
        if portability {
            create = create
                .enabled_extension_names(&enabled)
                .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        if std::env::var("SKYLA_VALIDATION").is_ok_and(|v| v == "1") {
            create = create.enabled_layer_names(&layers);
        }
        let instance = unsafe { entry.create_instance(&create, None) }.context("vkCreateInstance")?;

        let physical = pick_device(&instance)?;
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let device_exts = unsafe { instance.enumerate_device_extension_properties(physical) }?;
        let size_ext = has_extension(&device_exts, vk::EXT_SUBGROUP_SIZE_CONTROL_NAME);

        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut size_props = vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup)
            .push_next(&mut maintenance3);
        if size_ext {
            props2 = props2.push_next(&mut size_props);
        }
        unsafe { instance.get_physical_device_properties2(physical, &mut props2) };

        let mut size_features = vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default();
        if size_ext {
            let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut size_features);
            unsafe { instance.get_physical_device_features2(physical, &mut features2) };
        }
        let subgroup_size = subgroup.subgroup_size;
        let size_control = size_ext
            && std::env::var_os("SKYLA_NO_SIZE_CONTROL").is_none()
            && size_features.subgroup_size_control == vk::TRUE
            && size_features.compute_full_subgroups == vk::TRUE
            && size_props
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            && (size_props.min_subgroup_size..=size_props.max_subgroup_size).contains(&subgroup_size);
        let needed = vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC;
        anyhow::ensure!(
            subgroup.supported_operations.contains(needed)
                && subgroup.supported_stages.contains(vk::ShaderStageFlags::COMPUTE),
            "the device has no subgroup arithmetic in compute shaders"
        );

        let queue_family = unsafe { instance.get_physical_device_queue_family_properties(physical) }
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| anyhow!("no compute queue"))? as u32;
        let priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let mut exts = Vec::new();
        if has_extension(&device_exts, vk::KHR_PORTABILITY_SUBSET_NAME) {
            exts.push(vk::KHR_PORTABILITY_SUBSET_NAME.as_ptr());
        }
        let mut enable_size = vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true);
        let mut device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos);
        if size_control {
            exts.push(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME.as_ptr());
            device_info = device_info.push_next(&mut enable_size);
        }
        let device_info = device_info.enabled_extension_names(&exts);
        let device = unsafe { instance.create_device(physical, &device_info, None) }.context("vkCreateDevice")?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }?;
        let mem = unsafe { instance.get_physical_device_memory_properties(physical) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            cmd_pool,
            memory_types: mem.memory_types[..mem.memory_type_count as usize].to_vec(),
            timestamp_period: props.limits.timestamp_period as f64,
            name,
            subgroup_size,
            size_control,
            max_allocation_size: maintenance3.max_memory_allocation_size,
            max_storage_range: props.limits.max_storage_buffer_range as u64,
            modules: RefCell::new(HashMap::new()),
        })
    }

    /// Vulkan has no portable tensor units, so prompts use the shader matmul.
    pub fn has_tensor_units(&self) -> bool {
        false
    }

    /// Whether the batched attention kernels of the Metal backend exist here.
    pub fn has_prefill_attention(&self) -> bool {
        false
    }

    /// Whether pipelines require the subgroup size, with full subgroups.
    pub fn subgroup_size_control(&self) -> bool {
        self.size_control
    }

    pub fn device_name(&self) -> String {
        format!("{} (Vulkan, subgroup {})", self.name, self.subgroup_size)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, m) in self.modules.borrow_mut().drain() {
                self.device.destroy_shader_module(m, None);
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
