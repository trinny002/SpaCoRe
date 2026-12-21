"""Install the pinned SpaMV backbone with compatibility and reproducibility patches."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

COMMIT = "d7105ef70e9276350e8a12bddfbd3d396d1c33d2"
BASE = f"https://raw.githubusercontent.com/ericcombiolab/SpaMV/{COMMIT}/SpaMV"


def main():
    checks = json.loads(Path(__file__).with_name("backbone_sha256.json").read_text())
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        package = root / "SpaMV"
        package.mkdir()
        (package / "__init__.py").touch()
        checks.pop("__init__.py")
        for filename, expected in checks.items():
            with urlopen(f"{BASE}/{filename}", timeout=60) as response:
                source = response.read()
            if filename == "spamv.py":
                # Preserve Pyro trace order when deduplicating parameters. Set
                # iteration order can change gradient norm reductions across runs.
                trace = b'site["value"].unconstrained() for site in param_capture.trace.nodes.values()'
                source = source.replace(
                    b"params = set(" + trace + b")",
                    b"params = list(dict.fromkeys(" + trace + b"))",
                )
            if filename == "utils.py":
                source = source.replace(
                    b"from squidpy.pl import spatial_scatter\n", b""
                )
                source = source.replace(b"import squidpy\n", b"")
                anchor = b"def preprocess_idr(datasets: List[AnnData], omics_names: List[str]):\n"
                source = source.replace(anchor, anchor + b"    import squidpy\n")
                source = source.rstrip(b"\n") + (
                    b"\n\n\ndef spatial_scatter(*args, **kwargs):\n"
                    b"    from squidpy.pl import spatial_scatter as implementation\n"
                    b"    return implementation(*args, **kwargs)\n"
                )
            if hashlib.sha256(source).hexdigest() != expected:
                raise ValueError(f"Frozen backbone checksum mismatch for {filename}")
            (package / filename).write_bytes(source)
        (root / "setup.py").write_text(
            "from setuptools import setup\n"
            "setup(name='spacore-spamv-backbone', version='0.1.0', packages=['SpaMV'])\n"
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                str(root),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
