#pragma once

#include <deep_gemm/layout/async_mega.hpp>
#include "../jit/jit.hpp"

namespace deep_gemm {

static std::string async_attn_send_source() {
    return R"(
#include <deep_gemm/async_attn_send.hpp>

static void __instantiate() {
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::async_attn_send::async_attn_send_impl<>);
}
)";
}

static void launch_async_attn_send(mega_moe::layout::SymBuffer sym, uint32_t slot, uint64_t tag) {
    const auto code = async_attn_send_source();
    if (runtime->get_dry_run()) {
        jit->compile_without_load("async_attn_send", code);
        return;
    }
    const auto kernel = jit->compile("async_attn_send", code);
    const auto stream = get_current_npu_stream();
    jit->launch(kernel, {.stream = stream, .num_blocks = kNumAIVs}, sym, slot, tag);
}

} // namespace deep_gemm
