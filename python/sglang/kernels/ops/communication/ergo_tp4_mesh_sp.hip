#include <hip/hip_runtime.h>
#include <stdint.h>

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

struct MeshSP4Args {
    const uint16_t* src;
    uint16_t* out;
    uint16_t* inbox[4];
    uint32_t* flags[4];
    int32_t rank;
    int32_t elems;
    uint32_t seq;
};

__device__ __forceinline__ uint32_t load_system(const uint32_t* ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void store_system(uint32_t* ptr, uint32_t value) {
    __hip_atomic_store(ptr, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ float bf16_to_float(uint16_t value) {
    return __uint_as_float(((uint32_t)value) << 16);
}

__device__ __forceinline__ uint16_t float_to_bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

extern "C" __global__ void __launch_bounds__(512, 1)
mesh_reduce_scatter_bf16_tp4(MeshSP4Args args) {
    constexpr int world = 4;
    const int wg = blockIdx.x;
    const int workgroups = gridDim.x;
    const int tid = threadIdx.x;
    const int rank = args.rank;
    const int shard_v4 = (args.elems >> 3) / world;
    const int begin = (int)(((int64_t)wg * shard_v4) / workgroups);
    const int end = (int)(((int64_t)(wg + 1) * shard_v4) / workgroups);
    const uint32_t ready = args.seq;
    const uint32_t done = ready | 0x80000000u;
    const u32x4* src = (const u32x4*)args.src;

    if (args.seq > 1 && tid < world - 1) {
        const int peer = (rank + 1 + tid) & (world - 1);
        const uint32_t previous_done = (args.seq - 1) | 0x80000000u;
        while (load_system(args.flags[rank] + wg * world + peer) !=
               previous_done) {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    __syncthreads();
    for (int i = begin + tid; i < end; i += blockDim.x) {
        #pragma unroll
        for (int step = 1; step < world; ++step) {
            const int peer = (rank + step) & (world - 1);
            const u32x4 value =
                __builtin_nontemporal_load(src + (size_t)peer * shard_v4 + i);
            __builtin_nontemporal_store(
                value,
                (u32x4*)args.inbox[peer] + (size_t)rank * shard_v4 + i);
        }
    }
    __syncthreads();
    if (tid < world - 1) {
        const int peer = (rank + 1 + tid) & (world - 1);
        store_system(args.flags[peer] + wg * world + rank, ready);
    }
    if (tid < world - 1) {
        const int peer = (rank + 1 + tid) & (world - 1);
        while (load_system(args.flags[rank] + wg * world + peer) != ready) {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    __syncthreads();

    const u32x4* own = src + (size_t)rank * shard_v4;
    const u32x4* inbox = (const u32x4*)args.inbox[rank];
    u32x4* out = (u32x4*)args.out;
    for (int i = begin + tid; i < end; i += blockDim.x) {
        float accum[8];
        u32x4 value = __builtin_nontemporal_load(own + i);
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            accum[2 * lane] = bf16_to_float((uint16_t)(value[lane] & 0xffffu));
            accum[2 * lane + 1] = bf16_to_float((uint16_t)(value[lane] >> 16));
        }
        #pragma unroll
        for (int peer = 0; peer < world; ++peer) {
            if (peer == rank) {
                continue;
            }
            u32x4 remote = __builtin_nontemporal_load(
                inbox + (size_t)peer * shard_v4 + i);
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane) {
                accum[2 * lane] +=
                    bf16_to_float((uint16_t)(remote[lane] & 0xffffu));
                accum[2 * lane + 1] +=
                    bf16_to_float((uint16_t)(remote[lane] >> 16));
            }
        }
        u32x4 result;
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            result[lane] = (uint32_t)float_to_bf16(accum[2 * lane]) |
                ((uint32_t)float_to_bf16(accum[2 * lane + 1]) << 16);
        }
        out[i] = result;
    }
    __syncthreads();
    if (tid < world - 1) {
        const int peer = (rank + 1 + tid) & (world - 1);
        store_system(args.flags[peer] + wg * world + rank, done);
    }
}

extern "C" __global__ void __launch_bounds__(512, 1)
mesh_all_gather_bf16_tp4(MeshSP4Args args) {
    constexpr int world = 4;
    const int wg = blockIdx.x;
    const int workgroups = gridDim.x;
    const int tid = threadIdx.x;
    const int rank = args.rank;
    const int shard_v4 = args.elems >> 3;
    const int begin = (int)(((int64_t)wg * shard_v4) / workgroups);
    const int end = (int)(((int64_t)(wg + 1) * shard_v4) / workgroups);
    const uint32_t ready = args.seq;
    const uint32_t done = ready | 0x80000000u;
    const u32x4* src = (const u32x4*)args.src;
    u32x4* local_inbox = (u32x4*)args.inbox[rank];
    u32x4* out = (u32x4*)args.out;

    if (args.seq > 1 && tid < world - 1) {
        const int peer = (rank + 1 + tid) & (world - 1);
        const uint32_t previous_done = (args.seq - 1) | 0x80000000u;
        while (load_system(args.flags[rank] + wg * world + peer) !=
               previous_done) {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    __syncthreads();
    for (int i = begin + tid; i < end; i += blockDim.x) {
        const u32x4 value = src[i];
        __builtin_nontemporal_store(value, local_inbox + i);
        out[(size_t)rank * shard_v4 + i] = value;
    }
    __syncthreads();
    if (tid < world - 1) {
        const int peer = (rank + 1 + tid) & (world - 1);
        store_system(args.flags[peer] + wg * world + rank, ready);
    }
    if (tid < world - 1) {
        const int peer = (rank + 1 + tid) & (world - 1);
        while (load_system(args.flags[rank] + wg * world + peer) != ready) {
            __builtin_amdgcn_s_sleep(8);
        }
    }
    __syncthreads();

    for (int i = begin + tid; i < end; i += blockDim.x) {
        #pragma unroll
        for (int step = 1; step < world; ++step) {
            const int peer = (rank + step) & (world - 1);
            const u32x4 value = __builtin_nontemporal_load(
                (const u32x4*)args.inbox[peer] + i);
            out[(size_t)peer * shard_v4 + i] = value;
        }
    }
    __syncthreads();
    if (tid < world - 1) {
        const int peer = (rank + 1 + tid) & (world - 1);
        store_system(args.flags[peer] + wg * world + rank, done);
    }
}
