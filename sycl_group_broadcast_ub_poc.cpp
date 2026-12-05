// Minimal reproducer: sycl::group_broadcast is accepted with a non-uniform
// local_id and silently broadcasts a single lane's choice.
//
// Build:
//   icpx -fsycl -O2 -o sycl_group_broadcast_ub_poc sycl_group_broadcast_ub_poc.cpp
// Run on a PVC tile:
//   ZE_AFFINITY_MASK=0.0 ./sycl_group_broadcast_ub_poc
// Run on the Intel OpenCL CPU device (no GPU needed, see repro-docker.sh):
//   ONEAPI_DEVICE_SELECTOR=opencl:cpu ./sycl_group_broadcast_ub_poc
//
// Per SYCL 2020 (rev. 13) section 4.17.2.2, the local_id argument of
// group_broadcast must be the same for all work-items in the group, so a
// per-lane value is undefined behavior. icpx accepts the call with no
// diagnostic. The correct per-lane exchange is sycl::select_from_group
// (SYCL 2020 section 4.17.3.4).

#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>

constexpr int SG = 16;

int main() {
    sycl::queue q{sycl::default_selector_v};  // GPU if present; ONEAPI_DEVICE_SELECTOR overrides
    auto dev = q.get_device();

    std::cout << "device: "  << dev.get_info<sycl::info::device::name>() << "\n";
    std::cout << "driver: "  << dev.get_info<sycl::info::device::driver_version>() << "\n";
#ifdef SYCL_LANGUAGE_VERSION
    std::cout << "SYCL_LANGUAGE_VERSION = " << SYCL_LANGUAGE_VERSION << "\n";
#endif
#ifdef __INTEL_LLVM_COMPILER
    std::cout << "__INTEL_LLVM_COMPILER = " << __INTEL_LLVM_COMPILER << "\n";
#endif
#ifdef __VERSION__
    std::cout << "__VERSION__ = " << __VERSION__ << "\n";
#endif

    constexpr int N = SG;
    std::vector<int> bcast(N, -1), shuf(N, -1);
    int sg_width_used = 0;

    {
        sycl::buffer<int, 1> b_bcast(bcast.data(), N);
        sycl::buffer<int, 1> b_shuf (shuf .data(), N);
        sycl::buffer<int, 1> b_width(&sg_width_used, 1);

        q.submit([&](sycl::handler& h) {
            auto a_bcast = b_bcast.get_access<sycl::access_mode::write>(h);
            auto a_shuf  = b_shuf .get_access<sycl::access_mode::write>(h);
            auto a_width = b_width.get_access<sycl::access_mode::write>(h);
            h.parallel_for(sycl::nd_range<1>{sycl::range<1>(N), sycl::range<1>(N)},
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    auto sg   = it.get_sub_group();
                    int  lane = static_cast<int>(sg.get_local_id()[0]);
                    int  myval = 100 + lane;     // each lane has a unique value
                    int  src   = lane / 2;       // NON-UNIFORM source id (UB for group_broadcast)

                    // SYCL 2020 group function (4.17.2.2). Spec requires the id to be uniform.
                    int via_broadcast = sycl::group_broadcast(sg, myval, src);
                    // SYCL 2020 group algorithm (4.17.3.4). Per-lane source id is allowed.
                    int via_select    = sycl::select_from_group(sg, myval, src);

                    a_bcast[lane] = via_broadcast;
                    a_shuf [lane] = via_select;
                    if (lane == 0) a_width[0] = static_cast<int>(sg.get_local_range()[0]);
                });
        }).wait_and_throw();
    }

    std::cout << "subgroup width used = " << sg_width_used << "\n\n";

    int select_mismatches = 0;
    int broadcast_mismatches = 0;
    std::cout << "lane | src=lane/2 | expected | group_broadcast | select_from_group\n";
    std::cout << "-----+------------+----------+-----------------+------------------\n";
    for (int lane = 0; lane < N; ++lane) {
        int src      = lane / 2;
        int expected = 100 + src;
        std::cout << "  " << (lane < 10 ? " " : "") << lane
                  << "  |     " << src << (src < 10 ? " " : "")
                  << "     |    " << expected
                  << "   |       " << bcast[lane]
                  << "       |        " << shuf[lane] << "\n";
        if (shuf[lane]  != expected) select_mismatches++;
        if (bcast[lane] != expected) broadcast_mismatches++;
    }
    std::cout << "\n";

    std::cout << "select_from_group mismatches vs expected per-lane shuffle: "
              << select_mismatches << " (should be 0)\n";
    std::cout << "group_broadcast   mismatches vs per-lane shuffle:          "
              << broadcast_mismatches
              << " (UB per spec; nonzero demonstrates wrong-result UB).\n";

    // Also print whether group_broadcast did at least produce some single uniform
    // value across all lanes (a "lucky" UB outcome) or scattered garbage.
    bool bcast_uniform = true;
    for (int lane = 1; lane < N; ++lane)
        if (bcast[lane] != bcast[0]) { bcast_uniform = false; break; }
    std::cout << "group_broadcast result uniform across lanes? "
              << (bcast_uniform ? "yes" : "no") << "\n";

    if (select_mismatches != 0) {
        std::cerr << "FAIL: select_from_group did not produce the per-lane shuffle.\n";
        return 2;
    }
    // Return non-zero if the UB call produced wrong results (the bug we want to show).
    return broadcast_mismatches > 0 ? 1 : 0;
}
