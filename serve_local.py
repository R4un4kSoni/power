"""Serve the local gesture prototype over HTTPS for phone camera access."""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import ssl


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


server = Server(("0.0.0.0", 8443), SimpleHTTPRequestHandler)
context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
context.load_cert_chain(
    "/tmp/mediapipe-local-tls/cert.pem",
    "/tmp/mediapipe-local-tls/key.pem",
)
# Complete TLS negotiation in a worker thread so a slow or abandoned phone
# connection cannot block other browsers from loading the page.
server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
print("Gesture Lab: https://<computer-lan-ip>:8443", flush=True)
server.serve_forever()
