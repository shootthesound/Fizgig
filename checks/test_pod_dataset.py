"""To-do #13 (#308): a training folder downloaded onto a pod from a link - which links it takes, the disk check, and a
zip fetched over HTTP (resumed from a half-downloaded .part), unpacked and removed. CPU only, a local web server."""
import functools
import http.server
import os
import subprocess
import sys
import threading
import zipfile

import pytest

from fizgig.scripts import fetch_dataset
from fizgig.scripts.fetch_dataset import parse
from fizgig.web.pod_dataset import _name, disk_problem


def test_links():
    assert parse("https://huggingface.co/datasets/org/set") == ("hf", ("org/set", ""))
    assert parse("https://huggingface.co/datasets/org/set/tree/main/photos/a") == ("hf", ("org/set", "photos/a"))
    assert parse("hf:org/set/photos") == ("hf", ("org/set", "photos"))
    assert parse("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing") == ("drive", "1AbCdEfGhIjKlMnOp")
    assert parse("https://example.com/data/faces.tar.gz?x=1") == ("url", "https://example.com/data/faces.tar.gz?x=1")
    with pytest.raises(ValueError, match="zip the folder"):
        parse("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOp")
    with pytest.raises(ValueError):
        parse("not a link")
    assert _name("https://example.com/data/faces.tar.gz") == "faces"
    assert _name("https://huggingface.co/datasets/org/set/tree/main/photos") == "photos"
    assert _name("hf:org/set") == "set"


def test_disk_check():
    assert disk_problem(10e9, False, 20e9) == ""
    assert "unpacking it takes as much again" in disk_problem(10e9, True, 15e9)
    assert disk_problem(None, True, 1) == ""          # unknown size (Drive): no refusal


def test_zip_over_http_resumes_and_unpacks(tmp_path):
    src = tmp_path / "srv"
    src.mkdir()
    with zipfile.ZipFile(src / "set.zip", "w") as z:
        for i in range(3):
            z.writestr(f"set/pic{i}.txt", f"caption {i}" * 200)
    data = (src / "set.zip").read_bytes()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(src))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        dest = tmp_path / "dest"
        dest.mkdir()
        (dest / "set.zip.part").write_bytes(data[:100])   # a download that stopped part way
        url = f"http://127.0.0.1:{srv.server_address[1]}/set.zip"
        r = subprocess.run([sys.executable, "-m", "fizgig.scripts.fetch_dataset", url, str(dest)],
                           capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.path.abspath("src")})
        assert r.returncode == 0, r.stdout + r.stderr
        assert sorted(os.listdir(dest)) == ["pic0.txt", "pic1.txt", "pic2.txt"]   # one top folder: its contents
        assert (dest / "pic2.txt").read_text() == "caption 2" * 200
    finally:
        srv.shutdown()


def test_a_file_the_server_names_carries_on_where_it_stopped(tmp_path):
    """Its .part is under the name the server gives, which a second try only learns from the reply: the whole file was
    then added after the part that was there."""
    data, asked = os.urandom(3 << 20), []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            asked.append(self.headers.get("Range"))
            at = int(asked[-1][6:-1]) if asked[-1] else 0
            self.send_response(206 if at else 200)
            self.send_header("Content-Disposition", 'attachment; filename="set.tar.gz"')
            self.send_header("Content-Length", str(len(data) - at))
            self.end_headers()
            try:
                self.wfile.write(data[at:])
            except OSError:
                pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        (tmp_path / "set.tar.gz.part").write_bytes(data[:1 << 20])
        assert fetch_dataset.http_file(f"http://127.0.0.1:{srv.server_address[1]}/get/123", str(tmp_path)) == "set.tar.gz"
        assert (tmp_path / "set.tar.gz").read_bytes() == data and asked == [None, f"bytes={1 << 20}-"]
        assert os.listdir(tmp_path) == ["set.tar.gz"]
    finally:
        srv.shutdown()


def _tree(d):
    return sorted(os.path.relpath(os.path.join(a, f), d).replace(os.sep, "/") for a, _, fs in os.walk(d) for f in fs)


@pytest.mark.parametrize("names,want", [
    (["photos/a.jpg", "photos/a.txt", "__MACOSX/photos/._a.jpg", "__MACOSX/._photos"], ["a.jpg", "a.txt"]),    # a Mac's
    (["a.jpg", "._a.jpg"], ["a.jpg"]),                                                           # a Mac's tar, unpacked
    (["photos/photos/a.jpg"], ["a.jpg"]),                             # failed: "Destination path ... already exists"
    (["my set/photos/a.jpg"], ["a.jpg"]),
    (["photos/a.jpg", "photos/red/b.jpg"], ["a.jpg", "red/b.jpg"]),
    (["one/a.jpg", "two/b.jpg"], ["one/a.jpg", "two/b.jpg"]),
])
def test_an_archives_pictures_end_up_in_the_folder(tmp_path, names, want):
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        for n in names:
            z.writestr(n, n)
    fetch_dataset.unpack(str(tmp_path))
    assert _tree(tmp_path) == want
    assert all((tmp_path / w).read_text().endswith(w) for w in want)
