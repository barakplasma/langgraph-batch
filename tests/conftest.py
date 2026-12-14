import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import httpx
import pytest


@pytest.fixture(scope="session")
def mockagents_url(tmp_path_factory):
    binary = os.environ.get("MOCKAGENTS_BIN") or shutil.which("mockagents")
    if binary is None:
        pytest.skip("Install MockAgents v0.5.0 or set MOCKAGENTS_BIN")

    directory = tmp_path_factory.mktemp("mockagents")
    agents = Path(__file__).resolve().parent / "agents"
    with socket.socket() as candidate:
        candidate.bind(("127.0.0.1", 0))
        port = candidate.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    log_path = directory / "server.log"
    with (
        log_path.open("wb") as log,
        subprocess.Popen(
            [
                os.path.abspath(binary),
                "start",
                "--agents-dir",
                str(agents),
                "--port",
                str(port),
            ],
            cwd=directory,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as server,
    ):
        try:
            deadline = time.monotonic() + 10
            with httpx.Client(timeout=0.5, trust_env=False) as client:
                while server.poll() is None and time.monotonic() < deadline:
                    try:
                        if client.get(f"{origin}/api/v1/health").is_success:
                            break
                    except httpx.RequestError:
                        pass
                    time.sleep(0.05)
                else:
                    pytest.fail(f"MockAgents failed to start\n{log_path.read_text()}")
            yield f"{origin}/v1"
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
