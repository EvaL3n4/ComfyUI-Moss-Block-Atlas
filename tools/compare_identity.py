"""Compare two renders for the identity gate.

    python compare_identity.py probe.png baseline.png

The probe at ``%default=1.0`` registers no patches, so the two images should be
byte-identical. If they are not, this prints how far apart they are and where:
the identity gate has failed and no atlas cell downstream of it is trustworthy.

Exit code is 0 when identical, 1 when different. That is deliberate: a gate
that only prints is a gate people stop reading.
"""

import argparse
import hashlib
import sys

import numpy as np
from PIL import Image


def load(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def describe(path, array):
    digest = hashlib.sha256(array.tobytes()).hexdigest()[:16]
    return f"{path}: {array.shape[1]}x{array.shape[0]} sha256:{digest}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", help="render through MOSSBlockProbe")
    parser.add_argument("baseline", help="render without the probe")
    parser.add_argument("--quiet", action="store_true", help="only print the verdict")
    args = parser.parse_args(argv)

    probe = load(args.probe)
    baseline = load(args.baseline)
    if probe.shape != baseline.shape:
        print(
            f"FAIL: shape mismatch {probe.shape} vs {baseline.shape}",
            file=sys.stderr,
        )
        return 1

    diff = np.abs(probe - baseline)
    changed = int((diff.max(axis=2) > 0).sum())
    verdict = "PASS" if changed == 0 else "FAIL"

    if not args.quiet:
        print(describe(args.probe, probe))
        print(describe(args.baseline, baseline))
        print(f"changed pixels: {changed} / {probe.shape[0] * probe.shape[1]}")
        print(f"max abs diff:   {int(diff.max())}")
        print(f"mean abs diff:  {float(diff.mean()):.6f}")
    print(f"{verdict}: identity gate")
    return 0 if changed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
