"""Write a job list for run_lane.sbatch.

python make_list.py <group> [<file>]     (groups: cloud/jobs.py)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jobs  # noqa: E402

names = jobs.GROUPS[sys.argv[1]]
out = sys.argv[2] if len(sys.argv) > 2 else f"{sys.argv[1]}.txt"
open(out, "w").write("\n".join(names) + "\n")
print(f"{len(names)} jobs -> {out}")
