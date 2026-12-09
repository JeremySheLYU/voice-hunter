"""Restore the original Mandarin FLEURS evaluation bank."""
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))
from prepare_fleurs import prepare


if __name__ == "__main__":
    prepare(FOLDER, language="cmn-Hans-CN", manifest_filename="inventory.csv",
            archive_sha="09d19ad18f5d7e91076880807e866cd16abd924c7052b55f71cdae91714fc166",
            index_sha="5734461648f816181d7dab5fc79204b18c4b9bc2cd5138225b25c72d18385d21")
