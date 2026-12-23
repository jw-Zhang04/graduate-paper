"""Run the order-only comparison, reusing the paired joint training stream."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fit_joint import SOFT, projected, teacher_parts, run
from ordered import projected_order


def labels(e, frame, w, seed, h):
    p2, _, ls, _ = projected(teacher_parts(e, frame), frame, w)
    q, stats = projected_order(e, frame, w, p2, ls, SOFT)
    return q, p2, stats


if __name__ == "__main__":
    run(HERE, labels)
