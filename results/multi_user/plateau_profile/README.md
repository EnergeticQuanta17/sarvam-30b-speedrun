# Why 8 and 16 users give the same total speed (2-bit build, no draft head)

`nsys` kernel summaries (`nsys stats --report cuda_gpu_kern_sum`) of one round of 256-token answers at 4, 8, 16 and 32
users. Expert time = all MoE expert matmul kernels (`mul_mat_vec_q_moe`, and `mul_mat_q` with an expert-id tile spec),
divided by 256 decode steps. Distinct experts per layer = 128 x (1 - (1 - 6/128)^users), assuming even routing.
The 2-bit file's expert weights average 4.06 MB per expert per layer (18 MoE layers).

| users | wall per step | expert time per step | expert kernel | distinct experts / layer | expert weights read |
|---:|---:|---:|---|---:|---:|
| 4 | 5.7 ms | 2.3 ms | `mul_mat_vec_q_moe` | ~22 | ~715 GB/s |
| 8 | 8.5 ms | 4.7 ms | `mul_mat_vec_q_moe` | ~41 | ~640 GB/s |
| 16 | 16.5 ms | 12.6 ms | `mul_mat_q` (tiled) | ~69 | ~400 GB/s |
| 32 | 24.2 ms | 20.6 ms | `mul_mat_q` (tiled) | ~100 | ~355 GB/s |

llama.cpp uses the matrix-vector kernels for up to 8 tokens (`MMVQ_MAX_BATCH_SIZE 8` in `ggml-cuda/mmvq.cuh`) and the
tiled `mul_mat_q` kernel above that. With 16 users most experts get one or two tokens, so the tiled kernel, built for big
batches, reads weights far below the card's 896 GB/s. The 16-user step reads ~1.7x the expert weights of the 8-user step
but its expert work takes ~2.4x as long, so the step time doubles and the total stays flat (970 vs 977 tok/s).
At 32 users each expert gets more tokens per tile and the total climbs again (1,350).
