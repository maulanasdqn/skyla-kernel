use crate::Context;
use anyhow::{anyhow, Result};
use ash::vk;
use ash::vk::MemoryPropertyFlags;

pub struct Buffer {
    device: ash::Device,
    pub(crate) raw: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    ptr: *mut u8,
}

impl Buffer {
    pub fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        Some(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size as usize) })
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        Some(unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.size as usize / 4) })
    }

    pub fn as_f32_mut(&mut self) -> Option<&mut [f32]> {
        Some(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.size as usize / 4) })
    }

    pub fn as_u32_mut(&mut self) -> Option<&mut [u32]> {
        Some(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u32, self.size as usize / 4) })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.device.unmap_memory(self.memory);
            self.device.destroy_buffer(self.raw, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

impl Context {
    /// The largest buffer that one storage binding can address.
    pub fn max_buffer(&self) -> u64 {
        self.max_allocation_size.min(self.max_storage_range)
    }

    /// A buffer that the CPU and the GPU share. Mobile GPUs have one memory,
    /// so a device-local and host-visible type exists. The type without
    /// HOST_CACHED comes first: with it, an Adreno GPU snoops the CPU caches
    /// on each read and reads 20 times slower.
    pub fn alloc_host(&self, size: u64) -> Result<Buffer> {
        let coherent = MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT;
        let excluded = MemoryPropertyFlags::DEVICE_COHERENT_AMD | MemoryPropertyFlags::DEVICE_UNCACHED_AMD;
        let device = &self.device;
        let info = vk::BufferCreateInfo::default()
            .size(size.max(16))
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let raw = unsafe { device.create_buffer(&info, None) }?;
        let req = unsafe { device.get_buffer_memory_requirements(raw) };
        let pick = |required: MemoryPropertyFlags| {
            self.memory_types.iter().enumerate().position(|(i, t)| {
                req.memory_type_bits & (1 << i) != 0
                    && t.property_flags.contains(required)
                    && !t.property_flags.intersects(excluded)
            })
        };
        let pick_uncached = |required: MemoryPropertyFlags| {
            self.memory_types.iter().enumerate().position(|(i, t)| {
                req.memory_type_bits & (1 << i) != 0
                    && t.property_flags.contains(required)
                    && !t.property_flags.intersects(excluded | MemoryPropertyFlags::HOST_CACHED)
            })
        };
        let memory_type = pick_uncached(coherent | MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| pick(coherent | MemoryPropertyFlags::DEVICE_LOCAL))
            .or_else(|| pick(coherent))
            .ok_or_else(|| anyhow!("no host-visible coherent memory type"))?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(memory_type as u32);
        let memory = match unsafe { device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_buffer(raw, None) };
                return Err(anyhow!("allocating {size} bytes of shared memory: {e}"));
            }
        };
        unsafe { device.bind_buffer_memory(raw, memory, 0) }?;
        let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }? as *mut u8;
        Ok(Buffer {
            device: device.clone(),
            raw,
            memory,
            size,
            ptr,
        })
    }
}
