"""Local convenience launcher. python app.py works without opening a browser."""
import argparse
import http.client
from pathlib import Path
import socket
import subprocess
import sys
import time
import webbrowser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port from 1 to 65535.")
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", args.port))
        except OSError as error:
            parser.error(f"Port {args.port} is unavailable. Try --port {min(args.port + 1, 65535)}. {error}")
    home = Path(__file__).resolve().parent
    cmd = [sys.executable, "-B", "app.py", "--port", str(args.port)]
    url = f"http://127.0.0.1:{args.port}/"
    with subprocess.Popen(cmd, cwd=home) as server:
        try:
            for _ in range(90):
                if server.poll() is not None:
                    return server.returncode
                time.sleep(0.12)
                conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=1)
                try:
                    conn.request("GET", "/api/health")
                    ready = conn.getresponse().status == 200
                except (OSError, http.client.HTTPException):
                    continue
                finally:
                    conn.close()
                if ready and server.poll() is None:
                    print(f"Open {url} — Ctrl+C to stop.", flush=True)
                    if not args.no_browser:
                        webbrowser.open(url)
                    return server.wait()
            print("Local server did not start in time.", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 0
        finally:
            if server.poll() is None:
                server.terminate()


if __name__ == "__main__":
    sys.exit(main())
