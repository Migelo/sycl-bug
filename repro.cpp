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
