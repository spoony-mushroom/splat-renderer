#!/usr/bin/env python3
"""Generate a small synthetic 3DGS PLY file for testing (no numpy needed)."""

import struct
import random
import math
import sys

def main():
    random.seed(42)
    n = 5000

    SH_C0 = 0.28209479177387814

    properties = ["x", "y", "z", "nx", "ny", "nz"]
    properties += [f"f_dc_{i}" for i in range(3)]
    properties += [f"f_rest_{i}" for i in range(45)]
    properties += ["opacity"]
    properties += [f"scale_{i}" for i in range(3)]
    properties += [f"rot_{i}" for i in range(4)]

    out = sys.argv[1] if len(sys.argv) > 1 else "test_scene.ply"

    with open(out, "wb") as f:
        header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
        for p in properties:
            header += f"property float {p}\n"
        header += "end_header\n"
        f.write(header.encode("ascii"))

        for _ in range(n):
            # Random point in sphere (radius 2)
            theta = random.uniform(0, 2 * math.pi)
            phi = random.uniform(-math.pi / 2, math.pi / 2)
            r = random.uniform(0, 1) ** (1/3) * 2.0
            x = r * math.cos(phi) * math.cos(theta)
            y = r * math.cos(phi) * math.sin(theta)
            z = r * math.sin(phi)

            # SH DC color coefficients
            cr = (random.uniform(0.2, 1.0) - 0.5) / SH_C0
            cg = (random.uniform(0.2, 1.0) - 0.5) / SH_C0
            cb = (random.uniform(0.2, 1.0) - 0.5) / SH_C0

            values = [x, y, z, 0.0, 0.0, 0.0, cr, cg, cb]
            values += [0.0] * 45  # f_rest
            values += [2.0]  # opacity (logit)
            values += [-5.0, -5.0, -5.0]  # scale (log)
            values += [1.0, 0.0, 0.0, 0.0]  # rotation (identity quat)
            f.write(struct.pack(f"<{len(values)}f", *values))

    print(f"Wrote {n} Gaussians to {out}")
    print(f"Properties: {len(properties)}")

if __name__ == "__main__":
    main()
