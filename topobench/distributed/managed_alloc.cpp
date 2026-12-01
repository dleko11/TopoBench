// CUDA managed-memory allocator for torch.cuda.memory.CUDAPluggableAllocator.
//
// Every GPU tensor is allocated with cudaMallocManaged, so a process can use
// more memory than its GPU holds: the driver migrates pages on demand and
// evicts cold ones to host memory. A pluggable allocator replaces PyTorch's
// caching allocator, so freed blocks are kept here in per-size free lists and
// reused (cudaFree synchronises the device). Reuse is stream-ordered, as in
// PyTorch's allocator: a block freed on the host is handed to the next
// allocation, whose kernels run after the ones still using it on the same
// stream. Sizes are rounded up (512 B below 1 MiB, 2 MiB above) to improve
// reuse.
//
// The CUDA runtime is resolved at run time from the copy PyTorch loaded, so
// this file builds with a plain C++ compiler and no CUDA headers.

#include <dlfcn.h>
#include <sys/types.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

typedef int (*MallocManaged)(void**, size_t, unsigned int);
typedef int (*Free)(void*);
typedef int (*MemAdvise)(const void*, size_t, int, int);

const unsigned int kAttachGlobal = 1;
const int kAdviseSetPreferredLocation = 3;
const int kAdviseSetAccessedBy = 5;

MallocManaged malloc_managed = nullptr;
Free cuda_free = nullptr;
MemAdvise mem_advise = nullptr;
int advice = -1;  // TB_MANAGED_ADVISE: none, preferred or accessed

std::mutex mutex;
std::unordered_map<size_t, std::vector<void*>> free_blocks;
size_t allocated = 0;  // bytes handed out and not yet freed
size_t peak = 0;
size_t reserved = 0;  // bytes obtained from cudaMallocManaged

void load() {
  if (malloc_managed != nullptr) return;
  const char* names[] = {"libcudart.so.12", "libcudart.so.11.0", "libcudart.so"};
  void* handle = nullptr;
  for (const char* name : names) {
    handle = dlopen(name, RTLD_NOW | RTLD_NOLOAD);
    if (handle != nullptr) break;
  }
  for (const char* name : names) {
    if (handle != nullptr) break;
    handle = dlopen(name, RTLD_NOW);
  }
  if (handle == nullptr) handle = dlopen(nullptr, RTLD_NOW);
  malloc_managed = (MallocManaged)dlsym(handle, "cudaMallocManaged");
  cuda_free = (Free)dlsym(handle, "cudaFree");
  mem_advise = (MemAdvise)dlsym(handle, "cudaMemAdvise");
  if (malloc_managed == nullptr || cuda_free == nullptr) {
    std::fprintf(stderr, "managed_alloc: CUDA runtime not found\n");
    std::abort();
  }
  const char* choice = std::getenv("TB_MANAGED_ADVISE");
  if (choice != nullptr && std::string(choice) == "preferred") {
    advice = kAdviseSetPreferredLocation;
  } else if (choice != nullptr && std::string(choice) == "accessed") {
    advice = kAdviseSetAccessedBy;
  }
}

size_t round_up(size_t size) {
  const size_t small = 512, large = size_t(2) << 20;
  const size_t unit = size < (size_t(1) << 20) ? small : large;
  return ((size + unit - 1) / unit) * unit;
}

}  // namespace

extern "C" {

void* tb_managed_malloc(ssize_t size, int device, void* stream) {
  std::lock_guard<std::mutex> guard(mutex);
  load();
  size_t bytes = round_up(size > 0 ? size_t(size) : 1);
  void* pointer = nullptr;
  auto& blocks = free_blocks[bytes];
  if (!blocks.empty()) {
    pointer = blocks.back();
    blocks.pop_back();
  } else {
    if (malloc_managed(&pointer, bytes, kAttachGlobal) != 0) return nullptr;
    reserved += bytes;
    if (advice >= 0 && mem_advise != nullptr) {
      mem_advise(pointer, bytes, advice, device);
    }
  }
  allocated += bytes;
  if (allocated > peak) peak = allocated;
  return pointer;
}

void tb_managed_free(void* pointer, ssize_t size, int device, void* stream) {
  std::lock_guard<std::mutex> guard(mutex);
  size_t bytes = round_up(size > 0 ? size_t(size) : 1);
  free_blocks[bytes].push_back(pointer);
  allocated -= bytes;
}

size_t tb_managed_allocated() {
  std::lock_guard<std::mutex> guard(mutex);
  return allocated;
}

size_t tb_managed_peak() {
  std::lock_guard<std::mutex> guard(mutex);
  return peak;
}

size_t tb_managed_reserved() {
  std::lock_guard<std::mutex> guard(mutex);
  return reserved;
}

void tb_managed_reset_peak() {
  std::lock_guard<std::mutex> guard(mutex);
  peak = allocated;
}

}  // extern "C"
