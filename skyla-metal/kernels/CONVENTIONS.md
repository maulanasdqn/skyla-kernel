# Metal kernel conventions

Each file `skyla-metal/kernels/<name>.metal` holds one compute kernel.
The engine compiles each kernel from source when a model loads.
This file gives the rules for a new kernel or a change to a kernel.

The key words MUST and MUST NOT in this file have the meanings in RFC 2119 and RFC 8174.

## File shape

```metal
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 2
#endif
constant uint N_REP = SPEC_0;

struct Push {
    uint q_off;
    float scale;
};

kernel void <name>(
    device float *a            [[buffer(0)]],
    const device uint *ctl     [[buffer(1)]],
    constant Push &p           [[buffer(2)]],
    uint3 wg   [[threadgroup_position_in_grid]],
    uint3 lid  [[thread_position_in_threadgroup]])
{
}
```

- Give the kernel function the same name as the file stem, for example `attention`.
- Declare only the attribute parameters that the kernel uses.
- Put the `Push` struct at the buffer index after the last buffer. The engine sets it with `setBytes`.
- Keep the fields of `Push` in the same order as the `push` array in `skyla-engine/src/graph.rs`.

## Specialization values

The engine compiles a pipeline with `SPEC_0` to `SPEC_n` defined to the values of its `spec` array.
The `spec` arrays are in `skyla-engine/src/kernels.rs`.

- Give each value a default with `#ifndef SPEC_i`, so that the file compiles alone.
- Use the values as compile-time constants. They can set the size of an array.
- Write a flag as `constant bool NAME = (SPEC_i) != 0;`.

The engine also defines `LANES` as 32, the width of an Apple SIMD group.

## Threadgroup size

`skyla-metal/src/pipeline.rs` sets the threads in each threadgroup from the kernel name.
If a new kernel needs a size other than 256, add its name to the `threads` function.

## Language version

The engine compiles a file that contains `metal_tensor` with Metal 4.0.
It compiles all other files with Metal 3.1.
Metal 4.0 needs macOS 26 or later.

## Check

1. Compile the file with the default values:

   ```sh
   xcrun -sdk macosx metal -std=metal3.1 -c skyla-metal/kernels/<name>.metal -o /dev/null
   ```

2. Compile the file with the values that the engine uses:

   ```sh
   xcrun -sdk macosx metal -std=metal3.1 -DSPEC_0=8 -DSPEC_2=1 -c skyla-metal/kernels/<name>.metal -o /dev/null
   ```

   NOTE: The `metal` command is part of the Metal toolchain of Xcode.

3. Run `skyla run --check` on a model that uses the kernel.

The compiler MUST show no errors and no warnings.
