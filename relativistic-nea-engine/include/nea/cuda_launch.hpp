#pragma once
// Kernel launch. With NEA_CUDA_EMULATE the kernels run sequentially on the host
// (see tests/cuda_emulation), so their logic can be tested without a GPU.
#ifdef NEA_CUDA_EMULATE
#define NEA_LAUNCH(kernel, grid, block, ...)                        \
    for (unsigned b_ = 0; b_ < static_cast<unsigned>(grid); ++b_)   \
        for (unsigned t_ = 0; t_ < static_cast<unsigned>(block); ++t_) { \
            blockIdx.x = b_;                                        \
            threadIdx.x = t_;                                       \
            blockDim.x = static_cast<unsigned>(block);              \
            kernel(__VA_ARGS__);                                    \
        }
#else
#define NEA_LAUNCH(kernel, grid, block, ...) kernel<<<grid, block>>>(__VA_ARGS__)
#endif
