# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Derive static per-layer E4M3 Q/K/V scales for GrugMoE FP8 KV caches.

1. Serve the checkpoint with a BF16 KV cache, --enforce-eager and
   --additional-config '{"grugmoe": {"kv_stats_dir": "<dir>"}}', and send it a
   representative workload. Each worker writes kvstats.<host>.<pid>.json.
2. python tools/grugmoe_kv_scales.py --expect-ranks N <dir>/kvstats.*.json \\
       > scales.json
3. Serve with --kv-cache-dtype fp8 and
   --additional-config '{"grugmoe": {"match_xsa_v": true, "kv_scales":
   {"path": "scales.json", "sha256": "<sha256sum scales.json>"}}}'.

Each scale is the power of two at or above absmax / 224: one bit of headroom
over the largest value seen (E4M3's maximum is 448). Power-of-two scales also
keep the rescaling exact in BF16 when the cache is dequantized.
"""

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path

KINDS = ("q", "k", "v")


def calibrate(
    stats: Iterable[dict], expected_ranks: int | None = None
) -> dict[str, dict[str, float]]:
    """Per-layer scales from per-worker dumps (layer -> {"<kind>_absmax"}).

    Keys starting with "_" are counters. With expected_ranks, exactly that
    many dumps must hold layers, and all of them the same layers (DP ranks
    see every layer; a dump from a worker that saw no traffic is skipped)."""
    maxima: dict[str, dict[str, float]] = {}
    layers_by_rank = []
    for rank in stats:
        layer_names = {name for name in rank if not name.startswith("_")}
        if layer_names:
            layers_by_rank.append(layer_names)
        for name in layer_names:
            layer = maxima.setdefault(name, dict.fromkeys(KINDS, 0.0))
            for kind in KINDS:
                value = rank[name][f"{kind}_absmax"]
                if not math.isfinite(value) or value < 0:
                    raise ValueError(
                        f"Invalid {kind} absolute maximum for {name}: {value}"
                    )
                layer[kind] = max(layer[kind], value)
    if expected_ranks is not None:
        if len(layers_by_rank) != expected_ranks:
            raise ValueError(
                f"Expected {expected_ranks} nonempty worker dumps, "
                f"found {len(layers_by_rank)}"
            )
        if any(layers != maxima.keys() for layers in layers_by_rank):
            raise ValueError("Incomplete attention layer coverage across worker dumps")
    if not maxima:
        raise ValueError("No attention statistics found")
    return {
        name: {
            kind: 2.0 ** math.ceil(math.log2(value / 224)) if value else 1.0
            for kind, value in layer.items()
        }
        for name, layer in maxima.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--expect-ranks",
        type=int,
        help="require this many nonempty worker dumps with matching layers",
    )
    parser.add_argument("stats", nargs="+", type=Path)
    args = parser.parse_args()
    ranks = (json.loads(path.read_text()) for path in args.stats)
    print(json.dumps(calibrate(ranks, args.expect_ranks), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
