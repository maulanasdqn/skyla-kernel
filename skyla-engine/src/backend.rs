#[cfg(any(not(target_vendor = "apple"), feature = "vulkan"))]
mod selected {
    pub use skyla_vk as gpu;
    pub const MATMUL_TILE_COLS: u32 = 32;
    pub const MOE_TILE_COLS: u32 = 32;
    pub const HALF_INPUTS: bool = false;
    pub const HYBRID: bool = false;

    pub fn has_tensor_units(_ctx: &gpu::Context) -> bool {
        false
    }
}

#[cfg(all(target_vendor = "apple", not(feature = "vulkan")))]
mod selected {
    pub use skyla_metal as gpu;
    pub const MATMUL_TILE_COLS: u32 = 64;
    pub const MOE_TILE_COLS: u32 = 32;
    pub const HALF_INPUTS: bool = true;
    pub const HYBRID: bool = true;

    pub fn has_tensor_units(ctx: &gpu::Context) -> bool {
        std::env::var_os(super::NO_TENSOR_ENV).is_none() && ctx.has_tensor_units()
    }
}

pub use selected::*;

pub const NO_TENSOR_ENV: &str = "SKYLA_NO_TENSOR";

pub const MATMUL_SIMD: skyla_shaders::Shader = skyla_shaders::Shader {
    name: "matmul_simd",
    spirv: &[],
};

pub const TO_HALF: skyla_shaders::Shader = skyla_shaders::Shader {
    name: "to_half",
    spirv: &[],
};

pub const SSM_CONV: skyla_shaders::Shader = skyla_shaders::Shader {
    name: "ssm_conv",
    spirv: &[],
};

pub const DELTANET: skyla_shaders::Shader = skyla_shaders::Shader {
    name: "deltanet",
    spirv: &[],
};

pub const ATTENTION_PREFILL: skyla_shaders::Shader = skyla_shaders::Shader {
    name: "attention_prefill",
    spirv: &[],
};

pub const ATTENTION_TENSOR: skyla_shaders::Shader = skyla_shaders::Shader {
    name: "attention_tensor",
    spirv: &[],
};

pub const SSM_NORM: skyla_shaders::Shader = skyla_shaders::Shader {
    name: "ssm_norm",
    spirv: &[],
};
