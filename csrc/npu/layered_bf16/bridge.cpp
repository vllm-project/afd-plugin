// SPDX-License-Identifier: MIT
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl_rt.h"
extern "C" void run_layered(void*, void*, void*, void*, void*, void*, void*, void*, void*, int);
extern "C" const char* afd_layered_identity_v1() { return "910B3:v1:" AFD_BUILD_ID; }
extern "C" int afd_layered_enqueue_v1(void* stream, void* x, void* w13, void* w2, void* counts,
                       void* layer, void* scratch, void* act, void* out, int capacity) {
    try {
        at_npu::native::OpCommand::RunOpApiV2("AFDLayeredBF16", [=]() -> int {
            run_layered(stream, x, w13, w2, counts, layer, scratch, act, out, capacity);
            return 0;
        });
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "AFDLayeredBF16: %s\n", e.what());
        return -1;
    }
}
