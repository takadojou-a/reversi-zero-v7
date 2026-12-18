#!/usr/bin/env python3
"""Pack float32 trainer weights into Int16 gzip + model_meta.json.

Standard library only (no numpy), so it runs on a bare GitHub Actions
runner without pip installs.
"""
import array
import gzip
import hashlib
import json
import math
import os
import struct
import sys

NUM_STAGES = 60
STAGE_STRIDE = 167265
TOTAL_WEIGHTS = NUM_STAGES * STAGE_STRIDE  # 10,035,900


def pack_weights(bin_path: str, gz_path: str, meta_path: str):
    with open(bin_path, "rb") as f:
        bias = list(struct.unpack(f"<{NUM_STAGES}f", f.read(NUM_STAGES * 4)))
        mob_w = list(struct.unpack(f"<{NUM_STAGES}f", f.read(NUM_STAGES * 4)))
        parity_w = list(struct.unpack(f"<{NUM_STAGES}f", f.read(NUM_STAGES * 4)))
        w = array.array("f")
        w.frombytes(f.read(TOTAL_WEIGHTS * 4))
    if sys.byteorder == "big":
        w.byteswap()

    assert len(w) == TOTAL_WEIGHTS, f"Expected {TOTAL_WEIGHTS}, got {len(w)}"

    max_abs = max(max(w), -min(w)) if w else 0.0
    scale = 32767.0 / max_abs if max_abs > 0 else 1.0

    q = array.array(
        "h",
        (max(-32767, min(32767, round(x * scale))) for x in w),
    )
    if sys.byteorder == "big":
        q.byteswap()
    raw_bytes = q.tobytes()

    inv_scale = 1.0 / scale
    sq_err = 0.0
    max_err = 0.0
    nonzero = 0
    for x, qi in zip(w, q):
        err = x - qi * inv_scale
        sq_err += err * err
        if abs(err) > max_err:
            max_err = abs(err)
        if qi:
            nonzero += 1
    q_rmse = math.sqrt(sq_err / len(w))

    gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    with open(gz_path, "wb") as f:
        f.write(gz_bytes)

    with open(gz_path, "rb") as f:
        dec = gzip.decompress(f.read())
    assert dec == raw_bytes, "Round-trip quantization check failed!"

    gz_file_bytes = os.path.getsize(gz_path)
    assert gz_file_bytes == len(gz_bytes)

    weights_sha256 = hashlib.sha256(raw_bytes).hexdigest()[:12]
    meta = {
        # Content hash in the version makes the browser IndexedDB cache
        # key change whenever the weights change, even if scale is equal.
        "version": f"v7-60stage-{weights_sha256[:8]}",
        "weights_sha256": weights_sha256,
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
        json.dump(meta, f, separators=(",", ":"), allow_nan=False)

    meta_bytes = os.path.getsize(meta_path)
    print(f"Packed {bin_path} -> {gz_path} + {meta_path}")
    print(f"  version={meta['version']}, num_stages={NUM_STAGES}, stage_stride={STAGE_STRIDE}, total_weights={TOTAL_WEIGHTS:,}")
    print(f"  max_abs={max_abs:.6f}, scale={scale:.6f}, nonzero_i16={nonzero:,}/{TOTAL_WEIGHTS:,} ({100.0*nonzero/TOTAL_WEIGHTS:.2f}%)")
    print(f"  quant_rmse={q_rmse:.6f}, quant_max_err={max_err:.6f}")
    print(f"  raw_i16_bytes={len(raw_bytes):,} ({len(raw_bytes)/1048576:.2f} MB)")
    print(f"  weights_gz_bytes={gz_file_bytes:,} ({gz_file_bytes/1048576:.2f} MB)")
    print(f"  meta_json_bytes={meta_bytes:,} ({meta_bytes/1024:.2f} KB)")


if __name__ == "__main__":
    bin_in = sys.argv[1] if len(sys.argv) > 1 else "weights_v7_60s.bin"
    gz_out = sys.argv[2] if len(sys.argv) > 2 else "weights_v7_60s.bin.gz"
    meta_out = sys.argv[3] if len(sys.argv) > 3 else "model_meta_v7.json"
    pack_weights(bin_in, gz_out, meta_out)
