"""Restore the original Cantonese FLEURS evaluation bank."""
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent))
from prepare_fleurs import prepare


if __name__ == "__main__":
    prepare(FOLDER, language="yue-Hant-HK", manifest_filename="sources.csv",
            archive_sha="6b0b4c9c75d7bf27b5ac45ad3d86016e0f5a6a0d0d40516df3f6ad2c3febe940",
            index_sha="09fc75866119abbdd233fe83dcf9d4499bf55b6333dc0106e83639e112dc621c")
