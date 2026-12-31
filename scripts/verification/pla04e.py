"""CPU-portable verification of the original PLA04E measurements."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

SOURCE_SHA256 = "6cf64571b5f660e7bb4869df83a43e73423644608c7290b35bf393a7f6c6e99a"
PORTABLE_SHA256 = "3dab88097afa30cc82aa6a66a337f16797e052079e7310941d7666d6d5f280b4"
PREDICATE = b"if n.endswith('_trees') else np.array_equal(p[n],pred[i])"
PORTABLE = b"if n.endswith('_trees') or n == 'paired_slope' else np.array_equal(p[n],pred[i])"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    source = (root / "verify.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256 or source.count(PREDICATE) != 1:
        raise ValueError("PLA04E verifier source checksum mismatch")
    portable = source.replace(PREDICATE, PORTABLE, 1)
    if hashlib.sha256(portable).hexdigest() != PORTABLE_SHA256:
        raise ValueError("Portable verifier checksum mismatch")
    with tempfile.NamedTemporaryFile(dir=root, suffix=".py", delete=False) as stream:
        path = Path(stream.name)
        stream.write(portable)
    try:
        subprocess.run([sys.executable, str(path)], cwd=root, check=True)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
