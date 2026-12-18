// Standalone exhaustive squared-L2 worker. Binary protocol is in deep_truth.py.
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

using Key = unsigned long long;
constexpr Key missing = std::numeric_limits<Key>::max();
constexpr int threads = 128;
constexpr int items = 8;
constexpr int block_rows = threads * items;

void cuda_check(cudaError_t code) {
    if (code != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(code));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) { cuda_check(cudaMalloc(&data, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data = nullptr;
};

__global__ void transpose(const float* input, float* output, int n, int dim) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int coord = blockIdx.y;
    if (row < n) {
        output[size_t(coord) * n + row] = input[size_t(row) * dim + coord];
    }
}

__global__ void rank_blocks(const float* base, const float* queries, int n, int dim,
                            uint32_t first, int k, Key* result, unsigned* invalid) {
    using Sort = cub::BlockRadixSort<Key, threads, items>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ float query[1024];
    for (int d = threadIdx.x; d < dim; d += threads) {
        query[d] = queries[size_t(blockIdx.y) * dim + d];
    }
    __syncthreads();
    Key keys[items];
    for (int item = 0; item < items; ++item) {
        const int row = blockIdx.x * block_rows + item * threads + threadIdx.x;
        keys[item] = missing;
        if (row < n) {
            float distance = 0;
            for (int d = 0; d < dim; ++d) {
                const float delta = __fsub_rn(base[size_t(d) * n + row], query[d]);
                distance = __fmaf_rn(delta, delta, distance);
            }
            if (isfinite(distance)) {
                keys[item] = (Key(__float_as_uint(distance)) << 32) | (first + row);
            } else {
                atomicOr(invalid, 1u);
            }
        }
    }
    Sort(temp).Sort(keys);
    const size_t offset = (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * k;
    for (int item = 0; item < items; ++item) {
        const int rank = threadIdx.x * items + item;
        if (rank < k) {
            result[offset + rank] = keys[item];
        }
    }
}

// Rank each item in the opposite list with binary search. For equal keys
// (padding sentinels), the left item sorts first. Each output rank has one writer.
__device__ int opposite_rank(const Key* keys, int k, Key value, bool right_item) {
    int low = 0, high = k;
    while (low < high) {
        const int middle = (low + high) / 2;
        if (keys[middle] < value || (right_item && keys[middle] == value)) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    return low;
}

__global__ void reduce_blocks(const Key* inputs, int groups, int k, Key* result) {
    const int left_group = 2 * blockIdx.x;
    const Key* left = inputs + (size_t(blockIdx.y) * groups + left_group) * k;
    const Key* right = left + k;
    Key* output = result + (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * k;
    for (int i = threadIdx.x; i < k; i += threads) {
        if (left_group + 1 == groups) {
            output[i] = left[i];
        } else {
            const int left_rank = i + opposite_rank(right, k, left[i], false);
            const int right_rank = i + opposite_rank(left, k, right[i], true);
            if (left_rank < k) {
                output[left_rank] = left[i];
            }
            if (right_rank < k) {
                output[right_rank] = right[i];
            }
        }
    }
}

void receive(void* data, size_t bytes) {
    if (std::fread(data, 1, bytes, stdin) != bytes) {
        throw std::runtime_error("truncated CUDA worker request");
    }
}

void send(const void* data, size_t bytes) {
    if (std::fwrite(data, 1, bytes, stdout) != bytes || std::fflush(stdout) != 0) {
        throw std::runtime_error("could not write CUDA worker response");
    }
}

// Enable CUDA event collection only when requested by the fixture benchmark.
class Timings {
public:
    explicit Timings(bool active) : active_(active) {
        if (active_) {
            for (auto& event : events_) {
                cuda_check(cudaEventCreate(&event));
            }
        }
    }
    ~Timings() {
        for (auto event : events_) {
            if (event) {
                cudaEventDestroy(event);
            }
        }
    }
    void record(size_t slot) {
        if (active_) {
            cuda_check(cudaEventRecord(events_[slot]));
        }
    }
    void collect(std::initializer_list<size_t> phases) {
        if (active_) {
            cuda_check(cudaEventSynchronize(events_[phases.size()]));
            size_t slot = 0;
            for (size_t phase : phases) {
                float ms = 0;
                cuda_check(cudaEventElapsedTime(&ms, events_[slot], events_[slot + 1]));
                elapsed_[phase] += ms;
                ++slot;
            }
        }
    }
    void report() const { send(elapsed_.data(), elapsed_.size() * sizeof(double)); }
private:
    bool active_;
    std::array<cudaEvent_t, 5> events_{};
    std::array<double, 6> elapsed_{};
};

int positive(const char* word, int maximum) {
    char* end = nullptr;
    const long value = std::strtol(word, &end, 10);
    if (*end || value < 1 || value > maximum) {
        throw std::runtime_error("invalid CUDA worker dimensions, tile size or top-k");
    }
    return static_cast<int>(value);
}

int main(int argc, char** argv) {
    try {
        if (argc < 6 || argc > 7) {
            throw std::runtime_error("expected DIM BASE_TILE QUERY_TILE K GPU_BYTES [report|profile]");
        }
        const std::string_view mode = argc == 7 ? argv[6] : "";
        const bool profile = mode == "profile";
        if (argc == 7 && !profile && mode != "report") {
            throw std::runtime_error("unknown CUDA reporting mode");
        }
        const int dim = positive(argv[1], 1024), base_tile = positive(argv[2], 262144);
        const int query_tile = positive(argv[3], 1024), k = positive(argv[4], block_rows);
        char* end = nullptr;
        const size_t budget = std::strtoull(argv[5], &end, 10);
        if (*end || !budget || budget > (8ull << 30)) {
            throw std::runtime_error("invalid CUDA byte budget");
        }
        const size_t base_values = size_t(base_tile) * dim, query_values = size_t(query_tile) * dim;
        const int max_groups = (base_tile + block_rows - 1) / block_rows;
        const size_t keys = size_t(max_groups) * query_tile * k;
        const size_t needed = (2 * base_values + query_values) * sizeof(float)
                            + 2 * keys * sizeof(Key) + sizeof(unsigned);
        size_t free = 0, total = 0;
        cuda_check(cudaSetDevice(0));
        cuda_check(cudaMemGetInfo(&free, &total));
        constexpr size_t reserve = 256ull << 20;
        if (needed > budget || free < reserve || needed > free - reserve) {
            throw std::runtime_error("CUDA tile allocations exceed budget or available device memory");
        }
        DeviceBuffer<float> original(base_values), base(base_values), queries(query_values);
        DeviceBuffer<Key> ranks(keys), merge(keys);
        DeviceBuffer<unsigned> invalid(1);
        Timings timings(profile);
        std::vector<float> host(std::max(base_values, query_values));
        std::vector<Key> result(size_t(query_tile) * k);
        uint32_t n = 0, first = 0;
        send("R", 1);
        if (argc == 7) {
            size_t after = 0;
            cuda_check(cudaMemGetInfo(&after, &total));
            const uint64_t memory[] = {needed, free, after};
            send(memory, sizeof(memory));
        }
        for (int op = std::fgetc(stdin); op != EOF; op = std::fgetc(stdin)) {
            uint32_t msg[2];
            receive(msg, sizeof(msg));
            if (op == 'B' && msg[0] && msg[0] <= base_tile
                    && uint64_t(msg[0]) + msg[1] <= (1ull << 32)) {
                n = msg[0];
                first = msg[1];
                const size_t bytes = size_t(n) * dim * sizeof(float);
                receive(host.data(), bytes);
                timings.record(0);
                cuda_check(cudaMemcpy(original.data, host.data(), bytes, cudaMemcpyHostToDevice));
                timings.record(1);
                transpose<<<dim3((n + 255) / 256, dim), 256>>>(original.data, base.data, n, dim);
                cuda_check(cudaGetLastError());
                timings.record(2);
                timings.collect({0, 1});
            } else if (op == 'Q' && n && msg[0] && msg[0] <= query_tile) {
                const int nq = msg[0];
                const size_t bytes = size_t(nq) * dim * sizeof(float);
                receive(host.data(), bytes);
                timings.record(0);
                cuda_check(cudaMemcpy(queries.data, host.data(), bytes, cudaMemcpyHostToDevice));
                cuda_check(cudaMemset(invalid.data, 0, sizeof(unsigned)));
                int groups = (n + block_rows - 1) / block_rows;
                Key* current = ranks.data;
                Key* next = merge.data;
                timings.record(1);
                rank_blocks<<<dim3(groups, nq), threads>>>(base.data, queries.data, n, dim,
                                                         first, k, current, invalid.data);
                cuda_check(cudaGetLastError());
                timings.record(2);
                while (groups > 1) {
                    const int reduced = (groups + 1) / 2;
                    reduce_blocks<<<dim3(reduced, nq), threads>>>(current, groups, k, next);
                    cuda_check(cudaGetLastError());
                    groups = reduced;
                    std::swap(current, next);
                }
                timings.record(3);
                unsigned bad = 0;
                cuda_check(cudaMemcpy(&bad, invalid.data, sizeof(bad), cudaMemcpyDeviceToHost));
                if (bad) {
                    throw std::runtime_error("squared L2 overflow or nonfinite input in CUDA tile");
                }
                const size_t output_bytes = size_t(nq) * k * sizeof(Key);
                cuda_check(cudaMemcpy(result.data(), current, output_bytes, cudaMemcpyDeviceToHost));
                timings.record(4);
                timings.collect({2, 3, 4, 5});
                send(result.data(), output_bytes);
            } else if (op == 'P' && profile && msg[0] == 0 && msg[1] == 0) {
                timings.report();
            } else {
                throw std::runtime_error("invalid CUDA worker request");
            }
        }
        if (std::ferror(stdin)) {
            throw std::runtime_error("could not read CUDA worker input");
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "deep_exact: %s\n", error.what());
        return 1;
    }
}
