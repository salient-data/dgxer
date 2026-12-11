// The GPU side of the PLE reader's per-round handshake (crates/ple/src/round.rs).
//
// The round table lives in device-mapped host memory, as 32-bit words:
//   [0]  ready     rows of the current round whose slot is written; the
//                  reader bumps it once per row (release), the graph's
//                  cuStreamWaitValue32(ready >= R*16) blocks on it
//   [16] version   the round being served, written before the first bump
//   [17] n         its row count
//   [32] consumed  the last round the GPU finished gathering
//   [33] error     version of a round whose row count did not match the graph
//   [34] complete  1 once every row of the current round is published; a
//                  graph whose row count varies (the round graph's SWITCH)
//                  waits on complete == 1 instead of ready >= R*16
//   [48..]         slots: cache slot of each row, token-major, 16 per token
//
// Per round the graph runs: wait(ready >= R*16) -> ple_gather -> ple_round_done.
// ple_round_done resets ready, so a replay can only pass the wait after the
// reader has published the next round, and it publishes `consumed`, which
// tells the reader both that it may publish the next round and that the cache
// slots this round pinned may be evicted.
#include "common.cuh"

namespace ple_join {
constexpr int READY = 0, VERSION = 16, N = 17, CONSUMED = 32, ERROR = 33, COMPLETE = 34;
}

// Grid 1 x 32 threads, after ple_gather in the same stream.
extern "C" __global__ void ple_round_done(uint32_t* table, uint32_t expected_n) {
    using namespace ple_join;
    pdl_wait();
    if (threadIdx.x != 0) return;
    volatile uint32_t* t = table;
    const uint32_t version = t[VERSION];
    if (t[N] != expected_n) t[ERROR] = version;
    t[READY] = 0;
    t[COMPLETE] = 0;
    __threadfence_system();
    t[CONSUMED] = version;
    __threadfence_system();
    pdl_launch_dependents();
}
