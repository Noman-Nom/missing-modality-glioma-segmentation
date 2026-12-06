"""The second test look of the complete input cost study (spec 0009, AC-12, AC-23, AC-25).

For now this file holds only the v2 seal: PREREG_V2, SEALED_V2 and compare_hash_v2(), which
compare_v2.py --fold val stores and every later step checks (AC-12). The test gate, --open-test and
--proof are build step 5 and land here later. Until then this file reads no case and scores nothing.
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.evaluation import SEALED_FILES

REPO = Path(__file__).resolve().parents[2]
PREREG_V2 = "prereg-v2"  # the tag of AC-10, made by the human before seeds 43 and 44 start
HERE = "experiments/0010-complete-cost"
SEALED_V2 = (f"{HERE}/hooks.py", f"{HERE}/train.py", f"{HERE}/select.py",
             f"{HERE}/compare_v2.py", f"{HERE}/open_test.py", "experiments/common/training.py")


def compare_hash_v2(repo=REPO):
    """sha256 over the bytes of SEALED_FILES, then SEALED_V2, in that order (AC-12)."""
    h = hashlib.sha256()
    for name in (*SEALED_FILES, *SEALED_V2):
        h.update((Path(repo) / name).read_bytes())
    return h.hexdigest()
