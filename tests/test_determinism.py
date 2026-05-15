"""Locks the seed → output contract. If this breaks, re-runs are no longer reproducible."""
import filecmp
import subprocess
import sys


def test_seed_determinism_full_pipeline(tmp_path):
    cache = tmp_path / "cache"
    for d in ("a", "b"):
        out = tmp_path / d
        subprocess.run(
            [sys.executable, "-m", "prospectiq", "generate",
             "--seed", "42", "--companies", "3",
             "--industries", "saas,healthcare",
             "--out", str(out), "--cache-dir", str(cache), "--quiet"],
            check=True,
        )
    cmp = filecmp.dircmp(tmp_path / "a", tmp_path / "b")
    diff = [f for f in cmp.common_files if f in cmp.diff_files]
    assert diff == [], f"non-deterministic files: {diff}"
