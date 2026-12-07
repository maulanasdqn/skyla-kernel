# Skyla Kernel

Skyla Kernel runs large language models (LLMs) on the GPU of Apple devices: Macs with Apple silicon, iPhones, and iPads.
It uses Metal only.

Skyla compiles a specialized kernel for each model shape when the model loads.
It records each forward pass once and replays it for each token.
A plain CPU reference checks the output of each GPU kernel.

## Results

The machine is an Apple M5 MacBook with a 10-core GPU and 16 GB of unified memory.
Each run uses a 512-token prompt and 128 generated tokens, after one warm-up run.
All values are tokens per second (tok/s).

| Model | Format | Size | Generation | Prompt |
|---|---|---:|---:|---:|
| Qwen3-0.6B | Q8_0 | 0.6 GB | 175 | 7 062 |
| Qwen3.5-0.8B | Q8_0 | 0.8 GB | 145 | 5 977 |
| Qwen3-4B-Instruct-2507 | Q4_K_M | 2.3 GB | 49.5 | 1 262 |
| DeepSeek-R1-0528-Qwen3-8B | Q4_K_M | 4.7 GB | 27.1 | 705 |
| Qwen3.5-9B | Q4_K_M | 5.8 GB | 25.0 | 686 |
| Qwen3-30B-A3B-Instruct-2507 REAP-15B (MoE) | Q4_K_M | 9.1 GB | 55.6 | 1 017 |

MoE means mixture of experts. The 30B model uses 8 of its 128 experts for each token.

Memory bandwidth sets the generation speed. The weight kernels read 120 to 150 GB/s.
`skyla bench-bw` measures 134 to 136 GB/s on this machine.

Compared with MLX 0.32 on the same machine (earlier measurement, 4-bit and 8-bit MLX weights):

| Model | Generation, Skyla | Generation, MLX | Prompt, Skyla | Prompt, MLX |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 175 | 167 | 7 062 | 8 065 |
| Qwen3-4B-Instruct-2507 | 49.5 | 51.9 | 1 262 | 1 363 |
| DeepSeek-R1-0528-Qwen3-8B | 27.1 | 28.9 | 705 | 737 |
| Qwen3-30B-A3B REAP-15B | 55.6 | 61.2 | 1 017 | 1 119 |

Q4_K_M keeps the output head and part of each `down` matrix in 6.5-bit Q6_K.
MLX uses 4.5-bit weights for all matrices. This difference is most of the gap at generation.

## Requirements

- A Mac with Apple silicon, or an iPhone or iPad. We tune and test Skyla on the M5.
- macOS 26 or iOS 26 or later for the Metal 4 tensor units. Prompt processing uses them.
- [Rust](https://rustup.rs/), stable.

Skyla compiles its Metal kernels from source when a model loads. You do not need Xcode on a Mac.

NOTE: Earlier Apple GPUs and OS versions before 26 can run the Metal 3.1 kernels. We did not test them on hardware.

## iPhone and iPad

The same crates build for iOS with no change. The engine uses only Metal and shared memory, which iOS also has.

| Target | Use |
|---|---|
| `aarch64-apple-ios` | An iPhone or iPad |
| `aarch64-apple-ios-sim` | The iOS simulator on a Mac with Apple silicon |

The iOS app and its C interface (`skyla-ffi`) are in [skyla-platform](https://github.com/maulanasdqn/skyla-platform).
The app needs the `com.apple.developer.kernel.increased-memory-limit` entitlement. Without it, iOS stops the app at a lower memory limit.

To test the kernels in the iOS simulator:

1. Add the target:

   ```sh
   rustup target add aarch64-apple-ios-sim
   ```

2. Build the command for the simulator, in skyla-platform:

   ```sh
   cargo build --release -p skyla-cli --target aarch64-apple-ios-sim
   ```

3. Start a simulator, then run the check in it:

   ```sh
   xcrun simctl boot "iPhone 17 Pro"
   xcrun simctl spawn booted ./target/aarch64-apple-ios-sim/release/skyla run path/to/model.gguf --tokens <ids> --check
   ```

The simulator GPU has no tensor units, and each buffer is at most 256 MiB.
Thus the simulator tests the Metal 3.1 kernels only.
Qwen3-0.6B, Qwen3.5-0.8B, and Qwen3-4B match the reference in the simulator with a 512-token prompt.

Speeds on an iPhone 17 Pro (A19 Pro GPU), with a 521-token prompt, in tok/s:

| Model | Generation | Prompt |
|---|---:|---:|
| Qwen3-0.6B Q8_0 | 92.9 | 3 068 |
| Qwen3-4B-2507, an abliterated fine-tune, Q4_K_M | 24.2 | 444 |

We measured these speeds before the change to the prompt matmul tile. The iOS app in skyla-platform measures them. Set `SKYLA_BENCH_MODEL` to a model file in the Documents folder of the app.

## Quick start

This repository holds the kernels, the engine, and the CPU reference.
The `skyla` command is in [skyla-platform](https://github.com/maulanasdqn/skyla-platform).

1. Clone the two repositories into one folder:

   ```sh
   git clone https://github.com/maulanasdqn/skyla-kernel.git
   git clone https://github.com/maulanasdqn/skyla-platform.git
   ```

2. Build the command:

   ```sh
   cd skyla-platform
   cargo build --release -p skyla-cli
   ```

3. Start a chat with a GGUF model file:

   ```sh
   ./target/release/skyla chat path/to/model.gguf
   ```

GGUF is the model file format of llama.cpp.

## Commands

| Command | What it does |
|---|---|
| `skyla chat <model>` | Start a chat in the terminal |
| `skyla serve <model>` | Start the inference service |
| `skyla run <model> --tokens <ids>` | Generate tokens from token ids |
| `skyla run <model> --tokens <ids> --check` | Compare each step with the CPU reference |
| `skyla run <model> --tokens <ids> --profile` | Show the GPU time of each stage |
| `skyla probe` | Show the Metal device and its limits |
| `skyla bench-bw` | Measure the read bandwidth of the GPU and the CPU |

## Supported models

| Item | Supported |
|---|---|
| Architectures | `qwen3`, `qwen3moe`, `qwen35`, and the text part of `qwen3vl` |
| Weight formats | Q8_0, Q4_K, Q6_K |
| Head size | 128 or 256 |
| Batch size | 1 for generation |

A Q4_K_S file that contains Q5_K tensors does not load.

## KV cache

The KV cache holds the keys and values of the attention layers.
Set its format with `--kv`.

| `--kv` | Keys | Values | Size | Worst logit error, Qwen3-0.6B | Worst logit error, Qwen3-4B |
|---|---|---|---:|---:|---:|
| `f16` | f16 | f16 | 100% | 0.013 | 0.007 |
| `v8` (default) | f16 | int8 | 77% | 0.076 | 0.029 |
| `q8` | int8 | int8 | 53% | 0.362 | 0.080 |

An int8 entry has one f16 scale for each 32 values.
With int8 keys, Skyla rotates the query and the key by the same Hadamard transform.
The rotation spreads outlier channels over all scale blocks. The dot product does not change.

`q8` is the fastest format at long context. At 3 500 tokens on Qwen3-4B, decode attention takes 2.70 ms with `q8` and 3.16 ms with `v8`.

## How it works

1. **Load.** Skyla reads the GGUF file into GPU buffers. It splits each weight block into aligned regions, so that each load is 16 bytes.
2. **Plan.** Skyla puts all activations at fixed offsets in one buffer.
3. **Record.** Skyla records one command list for a decode step. It records two for prompt chunks: one for 128 tokens and one for 512 tokens.
4. **Replay.** For each token, Skyla writes the token and the position to GPU memory, then replays the recording.

The token, the position, and the chunk size are in GPU memory. Thus a recording never changes.

| Kernel | Design |
|---|---|
| Matrix-vector (decode) | One SIMD group for each group of rows. Q8_0 folds the RMS norm and the SiLU gate into its input. |
| Matrix-matrix (prompt) | 64 rows by 128 tokens, or 64 tokens in the 128-token step. Weights go to f16 in threadgroup memory. The Metal 4 `matmul2d` op reads the f16 activations from device memory and multiplies on the tensor units. A small tile lets more threadgroups share a GPU core. |
| Decode attention | Split over the keys, with online softmax. One SIMD group takes up to 4 query heads of one KV head. |
| Prompt attention | Flash attention with `matmul2d` for Q·Kᵀ and P·V. |
| Gated DeltaNet | One threadgroup for each value head. The recurrent state stays in registers for a full prompt chunk. |

## Correctness

`skyla-ref` is a plain f32 CPU implementation of the `qwen3` and `qwen35` forward passes.
`skyla run --check` runs the GPU engine and the reference in lockstep.
It shows the top token and the largest logit difference at each step.

Qwen3-0.6B, Qwen3.5-0.8B, Qwen3-4B, and Qwen3-30B-A3B match the reference on each greedy token, with `--kv v8` and with `--kv q8`.

## Repository layout

| Crate | Contents |
|---|---|
| `skyla-metal` | The Metal layer: device, buffers, pipelines, recorded command lists, and the kernels in `kernels/` |
| `skyla-engine` | The weight planner, the activation buffer, the KV cache layouts, and the decode and prompt graphs |
| `skyla-gguf` | The GGUF reader, with dequantization of F32, F16, Q8_0, Q4_K, and Q6_K |
| `skyla-ref` | The f32 CPU reference and the RoPE tables |

The rules for a Metal kernel are in [skyla-metal/kernels/CONVENTIONS.md](skyla-metal/kernels/CONVENTIONS.md).
The measurements and the design history are in [docs/roadmap.md](docs/roadmap.md).

## Limitations

- Skyla runs only on Apple GPUs. We removed the Vulkan backend for other GPUs in December 2026.
- Prompt processing is slower than MLX: 88 to 96% of its speed.
- Prompt speed drops at long context. Qwen3-4B processes 1 262 tok/s at 512 tokens and 930 tok/s at 3 584 tokens.
- A hot or charging MacBook can be up to 30% slower. Compare speeds only from runs that alternate after a cool-down.

## License

[MIT](LICENSE)
