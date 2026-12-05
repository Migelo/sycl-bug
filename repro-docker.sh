#!/usr/bin/env bash
# Reproduce without an Intel GPU.
#
# Builds the PoC with icpx inside Intel's oneAPI Docker image, shows that no
# diagnostic is emitted, shows the SPIR-V that is shipped, and runs the kernel
# on the Intel OpenCL CPU device. With AOT_PVC=1 it also compiles ahead of time
# for PVC (Data Center GPU Max) and prints the relevant GPU ISA. No GPU is needed.
#
# Works on x86-64 Linux, and on Apple Silicon through OrbStack or Docker
# Desktop (the image runs under Rosetta).
#
#   ./repro-docker.sh                                   # default image below
#   ./repro-docker.sh intel/oneapi-basekit:2025.3.2-0-devel-ubuntu24.04
#   AOT_PVC=1 ./repro-docker.sh                         # also dump PVC ISA
set -uo pipefail

IMAGE=${1:-intel/oneapi:2026.2.0-devel-ubuntu24.04}

if [[ "${INSIDE_CONTAINER:-}" != 1 ]]; then
  here=$(cd "$(dirname "$0")" && pwd)
  exec docker run --rm --platform linux/amd64 \
    -e INSIDE_CONTAINER=1 -e AOT_PVC="${AOT_PVC:-0}" \
    -v "$here":/src:ro "$IMAGE" bash /src/repro-docker.sh
fi

# ---------------------------------------------------------------- in container
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
mkdir -p /tmp/w && cd /tmp/w
cp /src/sycl_group_broadcast_ub_poc.cpp poc.cpp

echo "== compiler";  icpx --version | head -1

echo; echo "== build: icpx -fsycl -O2 -Wall -Wextra -Wpedantic"
icpx -fsycl -O2 -Wall -Wextra -Wpedantic -o poc poc.cpp 2>&1 | tee build.log
echo "exit=${PIPESTATUS[0]}, diagnostics=$(grep -c -E 'warning|error' build.log)"

echo; echo "== SPIR-V shipped in the binary (llvm-spirv -to-text, kernel body)"
mkdir -p /tmp/w/spv
if icpx -fsycl -O2 -save-offload-code=/tmp/w/spv -o poc_spv poc.cpp >/dev/null 2>&1 ||
   icpx -fsycl -O2 -fsycl-dump-device-code=/tmp/w/spv -o poc_spv poc.cpp >/dev/null 2>&1; then
  "$(dirname "$(command -v icpx)")"/compiler/llvm-spirv -to-text spv/*.spv -o spv.txt &&
    grep -E ' (Load 2 [0-9]+ 4 |IAdd|SDiv|UDiv|ShiftRightLogical|GroupBroadcast|GroupNonUniformShuffle)' spv.txt | head -8
fi

echo; echo "== run on the Intel OpenCL CPU device"
ONEAPI_DEVICE_SELECTOR=opencl:cpu ./poc
echo "exit=$? (the PoC exits 1 when group_broadcast differs from the per-lane shuffle)"

if [[ "${AOT_PVC:-0}" == 1 ]]; then
  echo; echo "== AOT for PVC (ocloc) and the GPU ISA around the two calls"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >/dev/null && apt-get install -y -qq intel-ocloc >/dev/null 2>&1
  echo "ocloc $(ocloc --version 2>/dev/null | head -1)"
  IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=/tmp/w/igc \
    icpx -fsycl -O2 -fsycl-targets=spir64_gen -Xs "-device pvc" -o poc_pvc poc.cpp 2>&1 | grep -v '^Compilation from IR'
  echo "exit=${PIPESTATUS[0]}"
  grep -h -E 'shr \(16|\(W\) +(mov|shl|add) \(1\|M0\) +(r[0-9]+\.0<1>:(f|uw)|a0\.0)|r\[a0\.0\]|^ +add \(16\|M0\) +a0\.0' \
    igc/*simd16*.asm 2>/dev/null | sed -E 's/ +\{[^}]*\}//; s/ +\/\/.*$//'
fi
