#!/usr/bin/env python3
import gzip
import json
import os
import struct
import sys
import numpy as np

NUM_STAGES = 60
STAGE_STRIDE = 167265
TOTAL_WEIGHTS = NUM_STAGES * STAGE_STRIDE  # 10,035,900


def pack_weights(bin_path: str, gz_path: str, meta_path: str):
    with open(bin_path, "rb") as f:
        bias = list(struct.unpack(f"<{NUM_STAGES}f", f.read(NUM_STAGES * 4)))
        mob_w = list(struct.unpack(f"<{NUM_STAGES}f", f.read(NUM_STAGES * 4)))
        parity_w = list(struct.unpack(f"<{NUM_STAGES}f", f.read(NUM_STAGES * 4)))
        w = np.frombuffer(f.read(TOTAL_WEIGHTS * 4), dtype="<f4").copy()

    assert len(w) == TOTAL_WEIGHTS, f"Expected {TOTAL_WEIGHTS}, got {len(w)}"
    max_abs = float(np.max(np.abs(w)))
    scale = 32767.0 / max_abs if max_abs > 0 else 1.0

    q = np.clip(np.rint(w * scale), -32767, 32767).astype("<i2")
    deq = q.astype(np.float64) / scale
    err = np.abs(w.astype(np.float64) - deq)
    q_rmse = float(np.sqrt(np.mean(err * err)))
    q_max_err = float(np.max(err))
    nonzero = int(np.count_nonzero(q))

    raw_bytes = q.tobytes()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    with open(gz_path, "wb") as f:
        f.write(gz_bytes)

    # Round-trip integrity check
    with open(gz_path, "rb") as f:
        dec = np.frombuffer(gzip.decompress(f.read()), dtype="<i2")
    assert np.array_equal(q, dec), "Round-trip quantization check failed!"

    gz_file_bytes = os.path.getsize(gz_path)
    assert gz_file_bytes == len(gz_bytes)

    meta = {
        "version": "v7-60stage",
        "num_stages": NUM_STAGES,
        "stage_stride": STAGE_STRIDE,
        "total_weights": TOTAL_WEIGHTS,
        "bias": [round(x, 6) for x in bias],
        "mob_w": [round(x, 6) for x in mob_w],
        "parity_w": [round(x, 6) for x in parity_w],
        "scale": round(scale, 6),
        "max_abs": round(max_abs, 6),
        "weights_file": os.path.basename(gz_path),
        "weights_gz_bytes": gz_file_bytes,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, separators=(",", ":"))

    meta_bytes = os.path.getsize(meta_path)
    print(f"Packed {bin_path} -> {gz_path} + {meta_path}")
    print(f"  version={meta['version']}, num_stages={NUM_STAGES}, stage_stride={STAGE_STRIDE}, total_weights={TOTAL_WEIGHTS:,}")
    print(f"  max_abs={max_abs:.6f}, scale={scale:.6f}, nonzero_i16={nonzero:,}/{TOTAL_WEIGHTS:,} ({100.0*nonzero/TOTAL_WEIGHTS:.2f}%)")
    print(f"  quant_rmse={q_rmse:.6f}, quant_max_err={q_max_err:.6f}")
    print(f"  raw_i16_bytes={len(raw_bytes):,} ({len(raw_bytes)/1048576:.2f} MB)")
    print(f"  weights_gz_bytes={gz_file_bytes:,} ({gz_file_bytes/1048576:.2f} MB)")
    print(f"  meta_json_bytes={meta_bytes:,} ({meta_bytes/1024:.2f} KB)")


if __name__ == "__main__":
    bin_in = sys.argv[1] if len(sys.argv) > 1 else "weights_v7_60s.bin"
    gz_out = sys.argv[2] if len(sys.argv) > 2 else "weights_v7_60s.bin.gz"
    meta_out = sys.argv[3] if len(sys.argv) > 3 else "model_meta_v7.json"
    pack_weights(bin_in, gz_out, meta_out)
