"""Rebuilds the whole project from the raw data, in order.

    python src/rebuild.py                  (notebooks 01 to 08, then the app files)
    python src/rebuild.py --app-only       (only the app files, when data/processed/ is already there)
    python src/rebuild.py --skip 07        (leaves out notebook 07, the PyTorch try, about 1 hour)

Needs the raw data in data/raw/ (see the README) and the packages of requirements.txt.
The notebooks are run in place, so their outputs are refreshed too.
Each step stops the script if it fails, so a later step never runs on stale files.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAGS_PATH = ROOT / "data/raw/lastfm-tags/artist_tags.jsonl"


def run(step, command, cwd=ROOT):
    print(f"\n== {step}", flush=True)
    start = time.perf_counter()
    subprocess.run(command, cwd=cwd, check=True)
    print(f"   done in {time.perf_counter() - start:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--app-only", action="store_true", help="skip the notebooks")
    parser.add_argument("--skip", nargs="*", default=[], help="notebook numbers to leave out, like 07")
    args = parser.parse_args()

    if not args.app_only:
        for notebook in sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb")):
            if notebook.name[:2] in args.skip:
                print(f"\n== {notebook.name}: skipped")
                continue
            run(notebook.name, [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                                "--inplace", "--ExecutePreprocessor.timeout=-1", notebook.name], cwd=ROOT / "notebooks")

    # the genre tags of the cover wall come from the Last.fm API (a key in .env), collected once
    if not TAGS_PATH.exists():
        run("collect_artist_tags.py", [sys.executable, "src/collect_artist_tags.py"])
    run("build_app_data.py", [sys.executable, "src/build_app_data.py"])
    run("build_for_you_data.py", [sys.executable, "src/build_for_you_data.py"])
    run("tests", [sys.executable, "-m", "pytest", "-q"])
    print("\nEverything is rebuilt. app/model_info.json describes the model the app now uses.")


if __name__ == "__main__":
    main()
