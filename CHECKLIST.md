# Paged Attention Inference Engine — Progress Checklist

## Setup
- [x] Docker container with PyTorch + CUDA (pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel)
- [x] NVIDIA Container Toolkit configured for GPU passthrough
- [x] Llama 3.2 1B weights downloaded to ~/.cache/huggingface
- [x] Volume mount configured for weights and code
- [ ] VS Code Dev Containers set up for in-container development

## Section 1: Naive Inference
- [ ] Load Llama 3.2 1B weights in PyTorch
- [ ] Implement a single forward pass (no generation loop yet)
- [ ] Implement the autoregressive generation loop
- [ ] Allocate KV cache as two plain tensors (keys, values)
- [ ] Verify tokens come out correctly (greedy decode is fine)
- [ ] Understand exactly what gets written to the KV cache and when

## Section 2: Paged KV Cache
- [ ] Design the block allocator (fixed-size blocks, free list)
- [ ] Implement a block table per sequence
- [ ] Refactor KV cache writes/reads to go through the block table
- [ ] Support multiple concurrent requests
- [ ] Observe and articulate the memory fragmentation problem it solves

## Section 3: Custom CUDA Decode Kernel
- [ ] Write a naive paged attention kernel (no optimizations)
- [ ] Implement block table lookup and non-contiguous KV fetch
- [ ] Implement online softmax within the kernel
- [ ] Compute weighted output accumulation
- [ ] Integrate kernel into the inference loop
- [ ] Profile with `ncu`
- [ ] Plot on the roofline model (measure achieved vs peak memory bandwidth)

## Section 4: HIP / ROCm Port
- [ ] Run `hipify` on the CUDA kernel
- [ ] Spin up a ROCm instance (Vast.ai or similar)
- [ ] Fix compilation errors and runtime issues
- [ ] Document differences between CUDA and HIP/ROCm

## Section 5: Benchmarks & Writeup
- [ ] Benchmark throughput vs batch size
- [ ] Benchmark latency vs sequence length
- [ ] Roofline plot showing memory bandwidth utilization
- [ ] Compare against naive PyTorch attention baseline
- [ ] Write up results for GitHub README
