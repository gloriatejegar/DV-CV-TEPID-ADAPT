"""Render the paper figures from the tabulated results."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import shutil
import subprocess
import matplotlib

matplotlib.use("Agg")
from plots import correlations, cutoffs, otoc, screening, thermal

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "build/figures")
    parser.add_argument("--diagrams-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.diagrams_only:
        for module in (screening, thermal, correlations, otoc, cutoffs):
            with matplotlib.rc_context():
                module.draw(args.data, args.out)
    with TemporaryDirectory() as tmp:
        for tex in sorted((ROOT / "plots/diagrams").glob("*.tex")):
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", str(tex)],
                cwd=tmp,
                stdout=subprocess.PIPE,
            )
            if result.returncode:
                raise RuntimeError(result.stdout.decode(errors="replace")[-1800:])
            shutil.copyfile(
                Path(tmp) / tex.with_suffix(".pdf").name, args.out / tex.with_suffix(".pdf").name
            )
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
