"""cluster/ops/inflight.py local_units(): a LOCAL unit counts once, even after its process forks a worker."""
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cluster.ops.inflight import local_units  # noqa: E402

FORK = "import os, time; os.fork(); time.sleep(30)"


def test_forked_worker_is_not_a_second_copy():
    argv = [sys.executable, "-c", FORK, "midian.run", "--grid", "g_test", "--methods", "m", "--only", "beta=0",
            "--seeds", "7"]
    p = subprocess.Popen(argv, start_new_session=True)  # own process group: parent + forked child
    try:
        for _ in range(50):  # wait until the child exists, so the check is not vacuous
            if open(f"/proc/{p.pid}/task/{p.pid}/children").read().strip():
                break
            time.sleep(0.1)
        assert local_units()[("g_test", "m", "beta=0", "7")] == [(str(p.pid), "LOCAL")]
    finally:
        os.killpg(p.pid, signal.SIGKILL)

