# `sycl::group_broadcast` silently accepts a non-uniform `local_id` (icpx 2025.3 → 2026.2, intel/llvm trunk)

## Summary

SYCL 2020 (rev. 13) §4.17.2.2 gives `group_broadcast(g, x, local_id)` the precondition *"`local_id` must be the same for all work-items in the group"*. DPC++ lowers it to SPIR-V `OpGroupBroadcast`, where *"Behavior is undefined unless `LocalId` is the same for all invocations"*.

icpx and the open-source intel/llvm compiler accept a per-lane (non-uniform) `local_id` with **no diagnostic**, even with `-Wall -Wextra -Wpedantic`. At run time every lane silently receives the value chosen by lane 0's id. The intended per-lane exchange is `sycl::select_from_group` (§4.17.3.4). Both live in `<sycl/sycl.hpp>`, take the same arguments, and are easy to confuse.

This is undefined behaviour, so the result itself is not a miscompile. The problem is that nothing in the toolchain says anything, and the wrong-but-plausible result can turn into memory corruption downstream.

## Reproduces on

| Compiler | Device | Diagnostic | `group_broadcast` result |
|---|---|---|---|
| icpx 2025.3.2 (`20250302`) | Intel Data Center GPU Max 1550 (PVC), Level Zero 1.6.33578+42 | none | lane 0's value on all 16 lanes ([log](poc-run.log)) |
| icpx 2025.3.3 (`intel/oneapi-basekit:2025.3.2-0-devel-ubuntu24.04`) | Intel OpenCL CPU 2026.20.3 | none | lane 0's value on all 16 lanes ([log](logs/icpx-2025.3.3-opencl-cpu.log)) |
| icpx 2026.2.0 (`intel/oneapi:2026.2.0-devel-ubuntu24.04`) | Intel OpenCL CPU 2026.22.10 | none | lane 0's value on all 16 lanes ([log](logs/icpx-2026.2.0-repro-docker.log)) |
| icpx 2026.2.0, AOT `-fsycl-targets=spir64_gen -Xs "-device pvc"` (ocloc 26.40.40196.15) | compile only | none | ISA reads one lane's id, see below ([log](logs/icpx-2026.2.0-repro-docker.log)) |
| intel/llvm nightly 2026-12-04 ([`88b0199e5aef`](https://github.com/intel/llvm/commit/88b0199e5aef95a649d2f28c24fb0dd31f558ff4)) | Intel OpenCL CPU 2026.22.11 | none | lane 0's value on all 16 lanes ([log](logs/intel-llvm-nightly-2026-12-04-opencl-cpu.log)) |

The behaviour is the same on GPU and CPU, so it is not specific to PVC. The device sanitizers do not catch it either: with icpx 2026.2.0, `-Xarch_device -fsanitize=address`, `=memory` and `=thread` all instrument the kernel, report nothing, and exit 0.

## Reproduce without a GPU (Docker)

```sh
./repro-docker.sh                 # icpx 2026.2.0, runs on the OpenCL CPU device
AOT_PVC=1 ./repro-docker.sh       # also compiles for PVC and prints the GPU ISA
./repro-docker.sh intel/oneapi-basekit:2025.3.2-0-devel-ubuntu24.04   # another release
```

This works on x86-64 Linux and on Apple Silicon (OrbStack or Docker Desktop with Rosetta). The image is about 14 GB unpacked.

## Minimal reproducer

[`sycl_group_broadcast_ub_poc.cpp`](sycl_group_broadcast_ub_poc.cpp) has the full version with a table and a mismatch count. The core is:

```cpp
#include <sycl/sycl.hpp>
#include <cstdio>

int main() {
  constexpr int SG = 16;
  sycl::queue q;
  int *out = sycl::malloc_shared<int>(2 * SG, q);
  q.parallel_for(sycl::nd_range<1>{sycl::range<1>(SG), sycl::range<1>(SG)},
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                   auto sg = it.get_sub_group();
                   int lane = static_cast<int>(sg.get_local_linear_id());
                   int src = lane / 2; // NOT uniform across the sub-group
                   // Precondition violated (SYCL 2020 4.17.2.2), no diagnostic:
                   out[lane] = sycl::group_broadcast(sg, 100 + lane, src);
                   // What the author meant (per-lane source is allowed here):
                   out[SG + lane] = sycl::select_from_group(sg, 100 + lane, src);
                 })
      .wait();
  std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  for (int l = 0; l < SG; ++l)
    std::printf("lane %2d src %d  group_broadcast=%d  select_from_group=%d\n", l,
                l / 2, out[l], out[SG + l]);
  sycl::free(out, q);
}
```

Build and run: `icpx -fsycl -O2 -Wall -Wextra repro.cpp -o repro && ./repro`. There is no diagnostic. Output with the 2026-12-04 nightly on the OpenCL CPU device:

```
lane  0 src 0  group_broadcast=100  select_from_group=100
lane  1 src 0  group_broadcast=100  select_from_group=100
lane  2 src 1  group_broadcast=100  select_from_group=101
lane  3 src 1  group_broadcast=100  select_from_group=101
...
lane 14 src 7  group_broadcast=100  select_from_group=107
lane 15 src 7  group_broadcast=100  select_from_group=107
```

## What the compiler emits

SPIR-V produced by icpx 2026.2.0 (`llvm-spirv -to-text`; `%35 = 100`, `%37 = 2`, `%39 = Subgroup`). The same per-lane value `%38` feeds both instructions:

```
6 Load 2 34 4 2 4                    ; %34 = SubgroupLocalInvocationId
5 IAdd 2 36 34 35                    ; %36 = lane + 100
5 SDiv 2 38 34 37                    ; %38 = lane / 2       (divergent)
6 GroupBroadcast 2 40 39 36 38       ; OpGroupBroadcast, LocalId = %38  -> UB
6 GroupNonUniformShuffle 2 41 39 36 38
```

PVC ISA from the AOT build (`IGC_ShaderDumpEnable=1`, SIMD16). IGC reads the id of lane 0 only, then makes every lane read that one register:

```
shr (16|M0)      r3.0<1>:ud  r3.0<1;1,0>:ud  1:w        // src = lane >> 1, per lane
(W) mov (1|M0)   r6.0<1>:f   r3.0<0;1,0>:f              // keep lane 0's src only
(W) shl (1|M0)   r7.0<1>:uw  r6.0<0;1,0>:uw  0x2:uw
(W) add (1|M0)   a0.0<1>:uw  r7.0<0;1,0>:uw  0x100:uw   // one scalar address
    mov (16|M0)  r5.0<1>:d   r[a0.0]<0;1,0>:d           // group_broadcast: all lanes read it
    add (16|M0)  a0.0<1>:uw  r9.0<1;1,0>:uw  0x100:uw   // per-lane addresses
    mov (16|M0)  r8.0<1>:d   r[a0.0]<1,0>:d             // select_from_group: per-lane gather
```

## Expected behaviour

The broadcast itself is a legal outcome of undefined behaviour. What is missing is any way to find the mistake: a compile-time warning when `local_id` is provably non-uniform, or a check in debug builds.

## Workaround

Use `sycl::select_from_group(sg, value, source_id)` for any per-lane source. The PoC shows it produces the intended shuffle (zero mismatches) on every compiler and device above.

## Why it matters

In an internal codebase this pattern appeared in a particle-sort kernel that derives a destination slot from a sub-group exclusive scan. Each lane needed a different lane's value, so the code called `group_broadcast(sg, base, src_lane)` expecting a shuffle. icpx compiled it without warning. On PVC all lanes received the same destination slot, indices collided, later reads loaded stale data, and several iterations later the kernel hit a GPU page fault. The chain was: silent accept → wrong-but-plausible result → memory corruption → page fault.

## Suggested fixes

1. A device-compile-time warning when the `local_id` operand of `__spirv_GroupBroadcast` is provably divergent, for example data-dependent on `SubgroupLocalInvocationId` or `get_local_id`. LLVM's uniformity analysis can answer this question.
2. A debug-mode assertion in `group_broadcast` (for example when `NDEBUG` is not defined) that checks that `local_id` is uniform across the group.
3. A note in the `group_broadcast` documentation and header pointing to `select_from_group` for per-lane sources.

## Files

- `sycl_group_broadcast_ub_poc.cpp`: full PoC, which exits 1 when the bug is visible.
- `repro.cpp`: the minimal reproducer above.
- `repro-docker.sh`: reproduces without a GPU.
- `poc-run.log`, `poc-compile.log`: the original PVC run with icpx 2025.3.2. The compile log is empty because there were no diagnostics.
- `logs/`: runs with icpx 2025.3.3, icpx 2026.2.0 (output of `AOT_PVC=1 ./repro-docker.sh`) and the intel/llvm nightly.
