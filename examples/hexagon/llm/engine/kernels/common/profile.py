"""W8A8 prefill phases and per-worker counters."""

from tilelang.hexagon import language as T

PHASES = ("operator norm", "conv or QKV", "attention", "operator quant", "out + residual", "FFN norm", "gate/up", "down + residual")

COUNTERS = (
    "weight submit",
    "weight wait",
    "prepare",
    "GEMM",
    "epilogue",
    "I/O wait",
    "quantize",
    "FP16 chunks",
    "FP32 chunks",
    "gate map",
    "hidden peak",
    "hidden submit",
    "gate slot wait",
    "QK GEMM",
    "softmax",
    "PV GEMM",
    "attention wait",
)
WEIGHT_SUBMIT, WEIGHT_WAIT, PREPARE, GEMM, EPILOGUE, IO_WAIT, QUANTIZE = range(7)
FAST_CHUNKS, FALLBACK_CHUNKS, GATE_MAP, HIDDEN_PEAK, HIDDEN_SUBMIT, GATE_WAIT = range(7, 13)

PROFILE_WORDS = len(PHASES) + 1 + len(PHASES) * len(COUNTERS)


@T.macro
def start(bf, slot: int):
    if bf.profile:
        bf.start[slot] = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))


@T.macro
def finish(bf, slot: int, counter: int):
    if bf.profile:
        end = T.Cast("int64", T.call_extern("uint64", "HAP_perf_get_pcycles"))
        bf.cycles[counter] += end - bf.start[slot]


@T.macro
def wait(bf, pending: int = 0, counter: int = IO_WAIT):
    start(bf, 1)
    T.dma_wait(pending)
    finish(bf, 1, counter)


def profile_batches(n, tb, adaptive):
    """Capacity for any prefill of up to n tokens, including two short batches."""
    count = -(-n // tb)
    return max(count, -(-min(n, 1023) // 512)) if adaptive else count
