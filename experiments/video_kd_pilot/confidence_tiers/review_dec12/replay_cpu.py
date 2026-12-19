"""One-command CPU replay of the post hoc audit. Recreates only tables in this directory."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def run(script, target=None, extra=()):
    cmd = [sys.executable, "-B", str(HERE / script)]
    if target is not None:
        cmd.extend(["--repo", str(REPO)])
        if target:
            cmd.extend(["--out", str(HERE / target)])
    print("Running", script, flush=True)
    subprocess.run([*cmd, *extra], cwd=REPO, check=True)


if __name__ == "__main__":
    run("ce_baselines.py")
    run("pair_stability.py")
    run("tier_resolution.py")
    run("target_audit/target_structure.py", "target_audit")
    run("target_audit/hybrid_targets.py", "target_audit")
    run("target_audit/compare_hybrids.py", "")
    run("matched/matched_donor.py", "matched/results", ("--verify-existing",))
    run("bridge/shared_pair_bridge.py", "bridge/results")
    run("plot_evidence.py")
    print("CPU audit finished. No student training was requested.")
