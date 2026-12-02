"""`python -m app`: bind the first free port from AT_PORT upward, then serve on that socket.

Binding the socket here (instead of probing and letting uvicorn re-bind) avoids the race
where another process grabs the port in between.
"""
import socket
import sys

import uvicorn

from .config import settings


def bind(host: str, start: int, tries: int = 20) -> socket.socket:
    for port in range(start, start + tries):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, port))
            s.listen(128)
            return s
        except OSError:
            s.close()
    sys.exit(f"No free port in {start}-{start + tries - 1}")


def main() -> None:
    sock = bind(settings.host, settings.port)
    port = sock.getsockname()[1]
    if port != settings.port:
        print(f"⚠ Port {settings.port} is busy; using {port} instead.")
    print(f"AudoTranscriber → http://{settings.host}:{port}", flush=True)
    config = uvicorn.Config("app.main:app", access_log=False, log_level="info")
    uvicorn.Server(config).run(sockets=[sock])


if __name__ == "__main__":
    main()
