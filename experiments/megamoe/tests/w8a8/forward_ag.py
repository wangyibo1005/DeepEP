"""Validate EP8 forward UDMA tile transfers."""

import argparse

TILE = 16 * 1024
FRAGMENTS = 4
SITES = ("shared_gate_up", "gmm1", "aiv0_tail", "gmm2_tail", "shared_down")
WORLD = 8


def parse_sites(text):
    if text == "off":
        return 0
    values = text.split(",")
    if len(set(values)) != len(values) or any(x not in ("1", "2", "3", "4", "5") for x in values):
        raise argparse.ArgumentTypeError("expected distinct site numbers 1..5, e.g. 2,5")
    return sum(1 << (int(value) - 1) for value in values)


def valid_counts(counts, mask, limit):
    if len(counts) != len(SITES) or not 1 <= limit <= 7 * FRAGMENTS:
        return False
    for site, count in enumerate(counts):
        cap = 1 if site == 2 else limit
        if type(count) is not int or not 0 <= count <= (cap if mask & (1 << site) else 0):
            return False
    return True


def check_receive(rank, sent, received, mask, limit):
    """The immutable test input is arange over [source, site, fragment, word]."""
    import numpy as np

    if len(sent) != WORLD or any(not valid_counts(row, mask, limit) for row in sent):
        return False
    expected = np.full((WORLD, len(SITES), FRAGMENTS, TILE // 4), -1, dtype=np.int32)
    if received.shape != expected.shape or received.dtype != expected.dtype:
        return False
    for src, counts in enumerate(sent):
        for site, count in enumerate(counts):
            for index in range(count):
                if (src + 1 + index % 7) % WORLD != rank:
                    continue
                fragment = index // 7
                offset = ((src * len(SITES) + site) * FRAGMENTS + fragment) * (TILE // 4)
                expected[src, site, fragment] = np.arange(offset, offset + TILE // 4, dtype=np.int32)
    return bool(np.array_equal(received, expected))
