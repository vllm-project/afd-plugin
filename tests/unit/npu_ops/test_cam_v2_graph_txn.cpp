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
}

int main() {
    test_da_1000_monotonic();
    test_pa_multi_round_and_mixed_domain();
    test_overflow_and_unarmed_errors();
    test_return_sector_verification();
    std::cout << "ALL_CAM_V2_GRAPH_TXN_TESTS_PASSED" << std::endl;
    return 0;
}
