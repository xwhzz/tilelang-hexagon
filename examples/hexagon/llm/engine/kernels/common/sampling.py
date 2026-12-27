"""Gumbel sampling for decode."""

from tilelang.hexagon import language as T

# The round keys of the sampling noise's hash: the digits of pi.
NOISE_KEYS = (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344, 0xA4093822, 0x299F31D0, 0x082EFA98, 0xEC4E6C89)


@T.macro
def add_gumbel(logit, scale, seed, pos, first, hx, hy):
    """logit = logit * scale + Gumbel noise -log(-log(u)) for vocabulary entries
    first + j at position pos: u is uniform in (0, 1), from a hash of (seed,
    pos, index) in rounds of add, rotate and xor (Speck's round function).
    hexagon-clang 19 miscompiles a vector product shifted right, so the hash
    multiplies nothing; its state hx, hy goes through memory between rounds,
    as an expression of them all would double with each round."""
    # Keep the low 16 seed bits in the position word. Key the first round
    # with the upper eight, preserving every existing low-seed stream.
    seed_word = T.Cast("uint32", seed)
    for i, j in T.Parallel(1, logit.shape[1]):
        hx[i, j] = T.Cast("uint32", first + j)
        hy[i, j] = T.Cast("uint32", pos) ^ (seed_word << T.uint32(16))
    for r in list(range(len(NOISE_KEYS))):
        key = T.uint32(NOISE_KEYS[r]) ^ (seed_word >> T.uint32(16)) if r == 0 else T.uint32(NOISE_KEYS[r])
        for i, j in T.Parallel(1, logit.shape[1]):
            hx[i, j] = (((hx[i, j] >> T.uint32(8)) | (hx[i, j] << T.uint32(24))) + hy[i, j]) ^ key
        for i, j in T.Parallel(1, logit.shape[1]):
            hy[i, j] = ((hy[i, j] << T.uint32(3)) | (hy[i, j] >> T.uint32(29))) ^ hx[i, j]
    # Across a wide row clang 19 can spill logit * scale as qfloat while
    # evaluating the logs on v79. Reuse the finished hash's storage so the
    # product and subtraction run together after the logs.
    split = int(logit.shape[1]) > 64
    log_log = T.view(hx, dtype="float32")
    for i, j in T.Parallel(1, logit.shape[1]):
        # 24 bits, through int32: an unsigned conversion to float is not safe
        # on HVX (hexagon-clang 19 selects IEEE instructions v79 does not run).
        u = (T.Cast("float32", T.Cast("int32", hy[i, j] >> T.uint32(8))) + T.float32(0.5)) * T.float32(1.0 / (1 << 24))
        # The last bin midpoint rounds to 1 in fp32. Keep both logs finite.
        u = T.min(u, T.float32(1.0 - 2.0**-24))
        if split:
            log_log[i, j] = T.log(-T.log(u))
        else:
            logit[i, j] = logit[i, j] * scale + -T.log(-T.log(u))
    if split:
        for i, j in T.Parallel(1, logit.shape[1]):
            logit[i, j] = logit[i, j] * scale - log_log[i, j]
