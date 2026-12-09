use crate::{Buffer, Context};
use anyhow::{anyhow, Result};
use ash::vk;

/// Storage buffer bindings in every descriptor set. A kernel declares only
/// the ones that it uses.
const BINDINGS: u32 = 8;
const PUSH_BYTES: u32 = 128;
/// The specialization constants that hold the workgroup size.
const LOCAL_SIZE_ID: u32 = 100;

pub struct Pipeline {
    device: ash::Device,
    pub(crate) raw: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    max_range: u64,
}

/// The workgroup size of each kernel. The matvec kernels give each row group
/// one subgroup, so a workgroup holds `waves` subgroups whatever their size.
fn threads(name: &str, spec: &[u32], subgroup: u32) -> [u32; 3] {
    let first = spec.first().copied().unwrap_or(1);
    match name {
        "matvec_q4k" | "matvec_q6k" | "matvec_q8_0" => [subgroup, first, 1],
        "moe_logits" => [subgroup, 1, 1],
        "probe" => [subgroup, 4, 1],
        "qkv_prep" => [spec.get(2).copied().unwrap_or(128), 1, 1],
        "attention" | "attention_merge" => [128, 1, 1],
        "bandwidth" => [first, 1, 1],
        _ => [256, 1, 1],
    }
}

impl Context {
    /// A pipeline for the kernel `name` with one set of buffer bindings.
    pub fn create_pipeline(&self, name: &'static str, spec: &[u32]) -> Result<Pipeline> {
        self.create_pipeline_sets(name, spec, 1)
    }

    /// A pipeline for the kernel `name` with `n_sets` sets of buffer bindings.
    /// The values of `spec` go to the specialization constants 0, 1, ...
    pub fn create_pipeline_sets(&self, name: &'static str, spec: &[u32], n_sets: u32) -> Result<Pipeline> {
        let device = &self.device;
        let module = self.module(name)?;
        let bindings: Vec<_> = (0..BINDINGS)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
        }?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH_BYTES)];
        let set_layouts = [set_layout];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push),
                None,
            )
        }?;

        let local = threads(name, spec, self.subgroup_size);
        let values: Vec<u32> = spec.iter().copied().chain(local).collect();
        let entries: Vec<_> = (0..spec.len() as u32)
            .chain(LOCAL_SIZE_ID..LOCAL_SIZE_ID + 3)
            .enumerate()
            .map(|(i, id)| {
                vk::SpecializationMapEntry::default()
                    .constant_id(id)
                    .offset(4 * i as u32)
                    .size(4)
            })
            .collect();
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let spec_info = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT::default()
            .required_subgroup_size(self.subgroup_size);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&spec_info);
        if self.size_control && local[0].is_multiple_of(self.subgroup_size) {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS_EXT)
                .push_next(&mut required);
        }
        let create = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let raw = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &create, None) }
            .map_err(|(_, e)| anyhow!("pipeline for {name} with specialization {spec:?}: {e}"))?[0];

        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(BINDINGS * n_sets)];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(n_sets)
                    .pool_sizes(&sizes),
                None,
            )
        }?;
        let layouts = vec![set_layout; n_sets as usize];
        let sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
        }?;
        Ok(Pipeline {
            device: device.clone(),
            raw,
            layout,
            set_layout,
            pool,
            sets,
            max_range: self.max_storage_range,
        })
    }

    fn module(&self, name: &'static str) -> Result<vk::ShaderModule> {
        if let Some(&m) = self.modules.borrow().get(name) {
            return Ok(m);
        }
        let bytes = crate::shaders::spirv(name).ok_or_else(|| anyhow!("no Vulkan kernel for {name}"))?;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
        let m = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
        }?;
        self.modules.borrow_mut().insert(name, m);
        Ok(m)
    }
}

impl Pipeline {
    pub fn bind_buffers(&self, buffers: &[&Buffer]) {
        self.bind_set_buffers(0, buffers);
    }

    /// Binds `buffers` to bindings 0, 1, ... of set `set`, as Metal binds
    /// them to buffer indices.
    pub fn bind_set_buffers(&self, set: usize, buffers: &[&Buffer]) {
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
            .iter()
            .map(|b| {
                let range = match b.size.max(16) > self.max_range {
                    true => self.max_range,
                    false => vk::WHOLE_SIZE,
                };
                [vk::DescriptorBufferInfo::default().buffer(b.raw).range(range)]
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.sets[set])
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    pub(crate) fn bind(&self, cmd: vk::CommandBuffer, set: usize) {
        let point = vk::PipelineBindPoint::COMPUTE;
        unsafe {
            self.device.cmd_bind_pipeline(cmd, point, self.raw);
            self.device
                .cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[self.sets[set]], &[]);
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.raw, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
