"""A download keeps its name in any alphabet. A header takes Latin-1 only, so a dataset or a render named in Japanese or
Russian broke the connection: UnicodeEncodeError in send_header, nothing arrived."""
import http.server
import threading
import urllib.request
from urllib.parse import quote

import pytest

from fizgig.web import server


@pytest.mark.parametrize("name", ["cat_dataset.zip", "\u732b_dataset.zip", "\u043a\u043e\u0442 (1).zip"])
def test_a_download_keeps_its_name(tmp_path, name):
    p = tmp_path / "file.zip"
    p.write_bytes(b"data")

    class H(server.Handler):
        def do_GET(self):
            self._stream(str(p), filename=name)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/", timeout=5) as r:
            assert r.read() == b"data"
            assert f"filename*=UTF-8''{quote(name, safe='')}" in r.headers["Content-Disposition"]
    finally:
        srv.shutdown()
        srv.server_close()
