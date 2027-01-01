#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "cam_v2_graph_txn.hpp"

using namespace afd::cam_v2::graph;

static void test_da_1000_monotonic() {
    CamV2IssueDomain dom{};
    CamV2TxnCell cell{};
    cam_v2_arm_issue_domain(dom);
    for (uint64_t i = 1; i <= 1000; ++i) {
        const uint64_t g = cam_v2_reserve_da_txn(dom, cell, static_cast<uint32_t>(i % 129), 128);
        assert(g == i);
        assert(cell.phase == kCamV2TxnPhaseReady);
        assert(cell.mode == kCamV2TxnModeDa);
        assert(cell.reserved_rounds == 1);
        assert(cell.error == kCamV2TxnErrNone);
        assert(cam_v2_expected_gen_for_round(cell, 0) == i);
        assert(cam_v2_expected_gen_for_round(cell, 1) == 0);
    }
    assert(dom.next_generation == 1001);
}

static void test_pa_multi_round_and_mixed_domain() {
    CamV2IssueDomain dom{};
    CamV2TxnCell pa_cell{}, da_cell{};
    cam_v2_arm_issue_domain(dom);

    // PA with capacity=65536, round_tokens=32768 reserves 2 generations: [1, 3)
    const uint64_t b1 = cam_v2_reserve_pa_txn(dom, pa_cell, 40000, 65536, 32768);
    assert(b1 == 1);
    assert(pa_cell.reserved_rounds == 2);
    assert(cam_v2_expected_gen_for_round(pa_cell, 0) == 1);
    assert(cam_v2_expected_gen_for_round(pa_cell, 1) == 2);
    assert(cam_v2_expected_gen_for_round(pa_cell, 2) == 0);
    assert(dom.next_generation == 3);

    // DA after PA must NOT collide with PA's reserved hole -> gets 3
    const uint64_t d1 = cam_v2_reserve_da_txn(dom, da_cell, 0, 128);
    assert(d1 == 3);
    assert(da_cell.valid_tokens == 0);
    assert(da_cell.phase == kCamV2TxnPhaseReady);
    assert(dom.next_generation == 4);

    // Zero-token PA still reserves the full capacity round range [4, 6)
    const uint64_t b2 = cam_v2_reserve_pa_txn(dom, pa_cell, 0, 65536, 32768);
    assert(b2 == 4);
    assert(pa_cell.valid_tokens == 0);
    assert(dom.next_generation == 6);
}

static void test_overflow_and_unarmed_errors() {
    CamV2IssueDomain dom{};
    CamV2TxnCell cell{};
    // Unarmed domain rejected
    assert(cam_v2_reserve_da_txn(dom, cell, 1, 128) == 0);
    assert(cell.phase == kCamV2TxnPhaseError);
    assert(cell.error == kCamV2TxnErrNotArmed);

    cam_v2_arm_issue_domain(dom);
    // N = capacity + 1 must fail explicitly without truncating or advancing cursor
    assert(cam_v2_reserve_da_txn(dom, cell, 129, 128) == 0);
    assert(cell.phase == kCamV2TxnPhaseError);
    assert(cell.error == kCamV2TxnErrTokenOverflow);
    assert(cell.valid_tokens == 129);
    assert(dom.next_generation == 1);
}

static void test_return_sector_verification() {
    const uint64_t ok[4] = {42, 42, 42, 42};
    assert(cam_v2_verify_return_sectors(42, 0b1111, ok, 4));
    assert(!cam_v2_verify_return_sectors(0, 0b1111, ok, 4));
    assert(!cam_v2_verify_return_sectors(42, 0, ok, 4));

    const uint64_t stale[4] = {42, 41, 42, 42};
    assert(!cam_v2_verify_return_sectors(42, 0b1111, stale, 4));
    // Partial mask excluding F1 still passes only if expected_f_mask excludes it
    assert(cam_v2_verify_return_sectors(42, 0b1101, stale, 4));

    // Partial F: missing last expected-F sector returns false
    const uint64_t partial_f[4] = {42, 42, 42, 0};
    assert(!cam_v2_verify_return_sectors(42, 0b1111, partial_f, 4));

    // Single-F mask 0b01 passes when only sector 0 matches
    const uint64_t single_f[4] = {42, 0, 0, 0};
    assert(cam_v2_verify_return_sectors(42, 0b01, single_f, 4));
}

static void test_txn_cell_lifecycle() {
    CamV2IssueDomain dom{};
    CamV2TxnCell cell{};
    cam_v2_arm_issue_domain(dom);

    // EMPTY -> READY
    assert(cell.phase == kCamV2TxnPhaseEmpty);
    const uint64_t g1 = cam_v2_reserve_da_txn(dom, cell, 64, 128);
    assert(g1 == 1);
    assert(cell.phase == kCamV2TxnPhaseReady);
    assert(cell.base_generation == 1);

    // CR retirement retains base_generation for audit
    cell.phase = kCamV2TxnPhaseEmpty;
    assert(cell.base_generation == 1);

    // Next DS safely reuses the cell with new generation
    const uint64_t g2 = cam_v2_reserve_da_txn(dom, cell, 32, 128);
    assert(g2 == 2);
    assert(cell.phase == kCamV2TxnPhaseReady);
    assert(cell.base_generation == 2);
    assert(cell.valid_tokens == 32);
}

static void test_gen_exhausted() {
    CamV2IssueDomain dom{};
    CamV2TxnCell cell{};
    cam_v2_arm_issue_domain(dom);

    // Set next_generation to max with R > 1 -> claim_range returns 0
    dom.next_generation = kCamV2MaxGeneration;
    assert(cam_v2_reserve_pa_txn(dom, cell, 100, 65536, 32768) == 0);
    assert(cell.phase == kCamV2TxnPhaseError);
    assert(cell.error == kCamV2TxnErrGenExhausted);

    // Exact boundary: next_generation = max - 1, R = 2 -> [max - 1, max] succeeds,
    // advancing next_generation past max so the subsequent claim fails with GEN_EXHAUSTED.
    dom.next_generation = kCamV2MaxGeneration - 1;
    assert(cam_v2_reserve_pa_txn(dom, cell, 100, 65536, 32768) == kCamV2MaxGeneration - 1);
    assert(cell.phase == kCamV2TxnPhaseReady);
    assert(cam_v2_reserve_da_txn(dom, cell, 1, 128) == 0);
    assert(cell.phase == kCamV2TxnPhaseError);
    assert(cell.error == kCamV2TxnErrGenExhausted);
}

static void test_dual_window_independence() {
    CamV2IssueDomain dom{};
    CamV2TxnCell cell_a{};
    CamV2TxnCell cell_b{};
    cam_v2_arm_issue_domain(dom);

    // Window A reserves generation 1
    const uint64_t ga = cam_v2_reserve_da_txn(dom, cell_a, 10, 128);
    assert(ga == 1);
    assert(cell_a.base_generation == 1);
    assert(cell_a.phase == kCamV2TxnPhaseReady);

    // Window B reserves generation 2 without overwriting A
    const uint64_t gb = cam_v2_reserve_da_txn(dom, cell_b, 20, 128);
    assert(gb == 2);
    assert(cell_b.base_generation == 2);
    assert(cell_b.phase == kCamV2TxnPhaseReady);

    // A's snapshot remains intact
    assert(cell_a.base_generation == 1);
    assert(cell_a.phase == kCamV2TxnPhaseReady);
    assert(cell_a.valid_tokens == 10);
    assert(cam_v2_expected_gen_for_round(cell_a, 0) == 1);

    // B's snapshot is independent
    assert(cell_b.base_generation == 2);
    assert(cell_b.valid_tokens == 20);
    assert(cam_v2_expected_gen_for_round(cell_b, 0) == 2);

    // Retire A, then C reuses A's cell with generation 3
    cell_a.phase = kCamV2TxnPhaseEmpty;
    const uint64_t gc = cam_v2_reserve_da_txn(dom, cell_a, 30, 128);
    assert(gc == 3);
    assert(cell_a.base_generation == 3);
    assert(cell_a.valid_tokens == 30);

    // B still holds generation 2
    assert(cell_b.base_generation == 2);
    assert(cell_b.phase == kCamV2TxnPhaseReady);
}

int main() {
    test_da_1000_monotonic();
    test_pa_multi_round_and_mixed_domain();
    test_overflow_and_unarmed_errors();
    test_return_sector_verification();
    test_txn_cell_lifecycle();
    test_gen_exhausted();
    test_dual_window_independence();
    std::cout << "ALL_CAM_V2_GRAPH_TXN_TESTS_PASSED" << std::endl;
    return 0;
}
