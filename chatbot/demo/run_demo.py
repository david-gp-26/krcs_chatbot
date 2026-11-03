"""Start the local demo: mock Frappe (port 8800) + retrieval service (port 8810).

    .venv/Scripts/python demo/run_demo.py          # Windows
    .venv/bin/python demo/run_demo.py              # Linux / macOS

Then open http://127.0.0.1:8800. Ctrl+C stops both servers.
The retrieval service is configured exactly as in production (KRCS_SOURCE=frappe, service
token), except that it points at the mock Frappe instead of the real site.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SERVICE_TOKEN = "demo-service-token"
API_KEY, API_SECRET = "demo-key", "demo-secret"


def port_in_use(port: int) -> bool:
    """True if anything accepts connections on the port over IPv4 or IPv6 ("localhost" may resolve to either)."""
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            try:
                if s.connect_ex((host, port)) == 0:
                    return True
            except OSError:
                pass
    return False


def wait_for(url: str, seconds: float = 30) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the KRCS chatbot local demo")
    parser.add_argument("--frappe-port", type=int, default=8800)
    parser.add_argument("--service-port", type=int, default=8810)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--retriever",
        default="lexical",
        choices=["lexical", "chroma", "qdrant"],
        help='retrieval tier (chroma/qdrant need: pip install -e ".[hybrid]")',
    )
    parser.add_argument("--embedding-model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--reranker", default="", help='e.g. "Qwen/Qwen3-Reranker-0.6B"; empty = none')
    args = parser.parse_args()

    busy = [p for p in (args.frappe_port, args.service_port) if port_in_use(p)]
    if busy:
        print(f"Port(s) {busy} already in use. Pick others with --frappe-port / --service-port.", file=sys.stderr)
        return 1

    frappe_url = f"http://127.0.0.1:{args.frappe_port}"
    service_url = f"http://127.0.0.1:{args.service_port}"
    env = os.environ.copy()
    env |= {
        "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO / "demo"), env.get("PYTHONPATH", "")]),
        # mock Frappe
        "DEMO_SERVICE_URL": service_url,
        "DEMO_SERVICE_TOKEN": SERVICE_TOKEN,
        "DEMO_FRAPPE_API_KEY": API_KEY,
        "DEMO_FRAPPE_API_SECRET": API_SECRET,
        # retrieval service
        "KRCS_SOURCE": "frappe",
        "KRCS_FRAPPE_URL": frappe_url,
        "KRCS_FRAPPE_API_KEY": API_KEY,
        "KRCS_FRAPPE_API_SECRET": API_SECRET,
        "KRCS_SERVICE_TOKEN": SERVICE_TOKEN,
        "KRCS_REFRESH_SECONDS": "60",
        "KRCS_RETRIEVER": args.retriever,
        "KRCS_EMBEDDING_MODEL": args.embedding_model,
        "KRCS_RERANKER_MODEL": args.reranker,
    }
    uvicorn = [sys.executable, "-m", "uvicorn", "--log-level", "warning"]
    procs = []
    try:
        procs.append(
            subprocess.Popen([*uvicorn, "mock_frappe:app", "--port", str(args.frappe_port)], cwd=REPO, env=env)
        )
        if not wait_for(f"{frappe_url}/health"):
            print("mock Frappe did not start", file=sys.stderr)
            return 1
        procs.append(
            subprocess.Popen([*uvicorn, "krcs_chatbot.api:app", "--port", str(args.service_port)], cwd=REPO, env=env)
        )
        # Loading embedding/reranker models takes a while on first start (and downloads them once).
        if not wait_for(
            f"{service_url}/ready", seconds=30 if args.retriever == "lexical" and not args.reranker else 600
        ):
            print("retrieval service did not become ready", file=sys.stderr)
            return 1
        # Record the initial sync in the mock's Chatbot Settings, as Frappe would after setup.
        urllib.request.urlopen(urllib.request.Request(f"{frappe_url}/demo/sync", method="POST"), timeout=10).read()

        print(f"\n  KRCS chatbot demo is running: {frappe_url}\n")
        print(f"  mock Frappe        {frappe_url}   (Frappe side of docs/frappe_interface.md)")
        print(f"  retrieval service  {service_url}   (docs: {service_url}/docs, bearer token '{SERVICE_TOKEN}')")
        models = f"{args.embedding_model}" + (f" + {args.reranker}" if args.reranker else "")
        print(
            f"  retriever          {args.retriever}"
            + (f" ({models})" if args.retriever != "lexical" else (f" + {args.reranker}" if args.reranker else ""))
        )
        print("\n  Ctrl+C to stop.\n")
        if not args.no_browser:
            webbrowser.open(frappe_url)
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    sys.exit(main())
