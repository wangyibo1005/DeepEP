"""Validate EP8 backward MTE tile transfers."""

TILE_BYTES = 16 * 1024
WORLD = 8
SLOTS = 32
WINDOWS = ("middle", "tail")


def check_receive(rank, counts, received):
    """Compare every remote slot, including the unwritten portion after the last tile."""
    if len(counts) != WORLD or len(received) != WORLD * SLOTS * TILE_BYTES:
        return False
    pattern = bytes(range(256)) * (TILE_BYTES // 256 + 1)
    expected = bytearray(len(received))
    for src, pair in enumerate(counts):
        if len(pair) != 2 or any(not 0 <= n <= 64 for n in pair):
            return False
        # Self slots were seeded once before this call. Other sources send
        # tile 0 to their seven successors, followed by tile 1, etc.
        for slot in range(SLOTS):
            ordinal = slot * 7 + (rank - src - 1) % WORLD
            if rank == src or ordinal < sum(pair):
                start = (src * SLOTS + slot) * TILE_BYTES
                seed = (1 + src * SLOTS + slot) % 256
                expected[start : start + TILE_BYTES] = pattern[seed : seed + TILE_BYTES]
    return received == expected


def valid_pair(pair, mode, cap):
    return len(pair) == 2 and all(
        type(n) is int and 0 <= n <= (cap if mode in (window, "both") else 0) for window, n in zip(WINDOWS, pair)
    )
