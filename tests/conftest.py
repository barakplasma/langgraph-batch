import subprocess
import time
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def aimock_url(tmp_path_factory):
    script = Path(__file__).with_name("aimock.mjs")
    log_path = tmp_path_factory.mktemp("aimock") / "server.log"
    with (
        log_path.open("wb") as log,
        subprocess.Popen(
            ["node", str(script)], stdout=log, stderr=subprocess.STDOUT
        ) as server,
    ):
        try:
            deadline = time.monotonic() + 15
            while server.poll() is None and time.monotonic() < deadline:
                for line in log_path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("http://") and line.endswith("/v1"):
                        yield line
                        return
                time.sleep(0.05)
            pytest.fail(
                f"AIMock failed to start. Run npm ci --prefix tests.\n{log_path.read_text()}"
            )
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
