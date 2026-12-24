"""Serve the local gesture prototype over HTTPS for phone camera access.

Browsers only allow getUserMedia on localhost or HTTPS. This script creates a
self-signed certificate (if needed) and serves the current directory over TLS.

Run:  python serve_local.py
Then open https://<printed-lan-ip>:8443 on your phone and accept the warning.
"""

from __future__ import annotations

import argparse
import functools
import os
import socket
import ssl
import subprocess
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_CERT_DIR = Path.home() / ".cache" / "jjk-gesture-lab" / "tls"


class QuietHandler(SimpleHTTPRequestHandler):
    """Serve files with a short, readable access log."""

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def ensure_cert(cert_dir: Path, hostname: str) -> tuple[Path, Path]:
    cert = cert_dir / "cert.pem"
    key = cert_dir / "key.pem"
    if cert.is_file() and key.is_file():
        return cert, key
    cert_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(key), "-out", str(cert), "-days", "365",
        "-subj", "/CN=Local Gesture Lab",
        "-addext", f"subjectAltName=DNS:localhost,IP:127.0.0.1,IP:{hostname}",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Could not create a self-signed certificate: {exc}") from exc
    os.chmod(key, 0o600)
    return cert, key


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="HTTPS server for the local gesture prototype.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8443, help="HTTPS port (default: 8443).")
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory to serve (default: this script's folder).")
    parser.add_argument("--cert-dir", type=Path, default=DEFAULT_CERT_DIR,
                        help="Where cert.pem and key.pem live or should be created.")
    args = parser.parse_args()

    ip = lan_ip()
    cert, key = ensure_cert(args.cert_dir, ip)
    handler = functools.partial(QuietHandler, directory=str(args.directory.resolve()))
    server = Server((args.host, args.port), handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert), str(key))
    # Complete TLS negotiation in worker threads so a slow phone cannot block others.
    server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)

    print(f"Gesture Lab: https://{ip}:{args.port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
