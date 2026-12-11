"""The server keeps each browser connection open for the next request (HTTP/1.1), and a browser
only opens six to it. So every reply has to leave its connection in step: the request's body read
exactly once, and a stream's connection closed when the stream ends. One that doesn't leaves the
browser waiting on that connection for good, and after six of them nothing on the page loads."""
import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from wetlabsim.server import Handler


class _H(Handler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/stream":          # a camera stream that ends early (the camera timed out)
            self._streaming()
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            self.wfile.write(b"--frame\r\n")
            return None
        return self._json({"ok": True, "path": self.path})

    def do_POST(self):
        if self.path == "/early":           # an error found from the URL alone: the body isn't looked at
            return self._err("no such session", 404)
        if self.path == "/twice":
            self._body()
            return self._json({"ok": True, "got": self._body()})
        return self._json({"ok": True, "got": self._body()})


@pytest.fixture
def port():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _next_ok(c):
    c.request("GET", "/after")
    r = c.getresponse()
    return r.status, json.loads(r.read())


@pytest.mark.parametrize("path", ["/early", "/twice", "/plain"])
def test_next_request_on_the_connection_gets_its_answer(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", path, json.dumps({"aspect": 0.837}).encode(), {"Content-Type": "application/json"})
    r = c.getresponse()
    out = json.loads(r.read())
    if path != "/early":
        assert out["got"] == {"aspect": 0.837}
    assert _next_ok(c) == (200, {"ok": True, "path": "/after"})


def test_stream_that_ends_closes_its_connection(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/stream")
    r = c.getresponse()
    assert r.read() == b"--frame\r\n"      # reads to the end: the server closed it (else this times out)
