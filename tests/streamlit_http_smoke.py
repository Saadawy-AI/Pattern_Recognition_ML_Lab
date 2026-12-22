"""Boot the actual Streamlit server and verify its HTTP health + entry page."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "streamlit_app.py"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    port = free_port()
    env = os.environ.copy()
    env["FORESTIQ_SMOKE_TEST"] = "1"
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
        env[name] = "1"

    command = [
        sys.executable, "-m", "streamlit", "run", str(ENTRYPOINT),
        f"--server.address=127.0.0.1",
        f"--server.port={port}",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
    ]
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 60
    health_ok = False
    page_ok = False
    last_error = "server did not become ready"

    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                output = process.communicate()[0]
                raise RuntimeError(
                    f"Streamlit exited early with code {process.returncode}.\n{output[-12000:]}"
                )
            try:
                with urlopen(base_url + "/_stcore/health", timeout=2) as response:
                    health_ok = response.status == 200 and response.read(64).strip() == b"ok"
                if health_ok:
                    with urlopen(base_url + "/", timeout=5) as response:
                        html = response.read(250_000).decode("utf-8", errors="replace")
                        page_ok = response.status == 200 and "Streamlit" in html
                if health_ok and page_ok:
                    break
            except (URLError, TimeoutError, OSError) as exc:
                last_error = repr(exc)
            time.sleep(0.5)

        if not health_ok or not page_ok:
            try:
                output = process.communicate(timeout=2)[0] if process.poll() is not None else ""
            except subprocess.TimeoutExpired:
                output = ""
            raise RuntimeError(
                f"Streamlit HTTP smoke failed (health={health_ok}, page={page_ok}, "
                f"last_error={last_error}).\n{output[-12000:]}"
            )

        print("Streamlit HTTP health endpoint: PASS", flush=True)
        print("Streamlit HTTP entry page: PASS", flush=True)
        print("LIVE_STREAMLIT_HTTP_SMOKE_PASS", flush=True)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    main()
