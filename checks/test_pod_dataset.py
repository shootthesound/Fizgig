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


@pytest.mark.parametrize("link,sub,want", [
    ("resolve/main/photos.zip?download=true", "photos.zip", ["photos.zip"]),         # Copy download link: found nothing
    ("blob/main/zips/photos.zip", "zips/photos.zip", ["photos.zip"]),                # the file's page: got the whole repo
    ("tree/main/my%20photos", "my photos", ["a.jpg", "red/b.jpg"]),                  # the address bar's: found nothing
    ("tree/main/sets/red", "sets/red", ["c.jpg", "red/d.jpg"]),
    ("tree/main/set%20%5B1%5D", "set [1]", ["e.jpg"]),
    ("tree/main", "", ["README.md", "my photos/a.jpg", "my photos/red/b.jpg", "photos.zip", "set [1]/e.jpg",
                       "sets/red/c.jpg", "sets/red/red/d.jpg", "zips/photos.zip"]),
])
def test_a_hugging_face_link_to_a_file_or_folder(tmp_path, monkeypatch, link, sub, want):
    import huggingface_hub
    from huggingface_hub.utils import filter_repo_objects
    from types import SimpleNamespace
    from fizgig.web import pod_dataset
    repo = ["README.md", "photos.zip", "zips/photos.zip", "my photos/a.jpg", "my photos/red/b.jpg", "sets/red/c.jpg",
            "sets/red/red/d.jpg", "set [1]/e.jpg"]

    def snapshot(repo_id, repo_type, local_dir, allow_patterns=None, token=None, revision=None):
        for f in filter_repo_objects(repo, allow_patterns=allow_patterns):
            os.makedirs(os.path.dirname(os.path.join(local_dir, f)), exist_ok=True)
            open(os.path.join(local_dir, f), "w").write(f)

    class Api:
        def dataset_info(self, *a, **k):
            return SimpleNamespace(siblings=[SimpleNamespace(rfilename=f, size=1) for f in repo])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    link = "https://huggingface.co/datasets/org/set/" + link
    assert parse(link) == ("hf", ("org/set", sub))
    fetch_dataset.hf_dataset("org/set", sub, str(tmp_path))
    assert _tree(tmp_path) == want and pod_dataset.size_of(link)[0] == len(want)
    if sub:
        with pytest.raises(RuntimeError, match="has no gone"):
            fetch_dataset.hf_dataset("org/set", "gone", str(tmp_path / "x"))


@pytest.mark.parametrize("link,want", [
    ("tree/v2/photos", "v2"), ("resolve/v2/photos.zip?download=true", "v2"), ("blob/refs%2Fpr%2F3/a.jpg", "refs/pr/3"),
    ("tree/main/photos", "main"), ("", None),
])
def test_a_link_to_another_version_downloads_that_version(tmp_path, monkeypatch, link, want):
    """huggingface.co/datasets/org/set/tree/v2/photos fetched the main version's photos, and measured the main
    version's size."""
    import huggingface_hub
    from types import SimpleNamespace
    from fizgig.web import pod_dataset
    asked = []

    def snapshot(repo_id, repo_type, local_dir, allow_patterns=None, token=None, revision=None):
        asked.append(revision)
        for n in ("photos/a.jpg", "photos.zip", "a.jpg"):
            os.makedirs(os.path.dirname(os.path.join(local_dir, n)), exist_ok=True)
            open(os.path.join(local_dir, n), "w").close()

    class Api:
        def dataset_info(self, repo, revision=None, **k):
            asked.append(revision)
            return SimpleNamespace(siblings=[])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(fetch_dataset, "unpack", lambda folder: None)
    link = "https://huggingface.co/datasets/org/set/" + link
    monkeypatch.setattr(sys, "argv", ["fetch_dataset", link, str(tmp_path / "out")])
    fetch_dataset.main()
    pod_dataset.size_of(link)
    assert asked == [want, want]


def test_two_links_with_one_name_get_a_folder_each(tmp_path, monkeypatch):
    """Both went into datasets/images, and the run trained on the two mixed together."""
    from types import SimpleNamespace
    from fizgig.web import pod_dataset as pd
    monkeypatch.setattr(pd, "root", lambda: str(tmp_path))
    monkeypatch.setattr(pd, "size_of", lambda link: (10, False))
    monkeypatch.setattr(pd.subprocess, "Popen", lambda *a, **k: SimpleNamespace(poll=lambda: 0, returncode=0))
    monkeypatch.setattr(pd, "_job", dict(pd._job))
    hf = "https://huggingface.co/datasets/"

    def go(link, name=""):
        folder = pd.start(link, name)["folder"]
        open(os.path.join(folder, "a.jpg"), "w").close()
        return os.path.basename(folder)
    assert go(hf + "ann/people/tree/main/images") == "images"
    assert go(hf + "bob/cars/tree/main/images") == "images_2"
    assert go(hf + "ann/people/tree/main/images") == "images" and go(hf + "bob/cars/tree/main/images") == "images_2"
    assert go(hf + "ann/people/tree/main/images", "people") == "people"                # your own name, as you typed it
    assert go(hf + "ann/a", "\u4eba\u7269") == "\u4eba\u7269" and go(hf + "ann/b", "\u670d") == "\u670d"
    (tmp_path / "cars").mkdir()
    assert go(hf + "bob/cars") == "cars"                                                # empty: nothing to mix with
    (tmp_path / "set").mkdir()
    (tmp_path / "set" / "mine.jpg").write_text("x")
    assert go(hf + "org/set") == "set_2"                                                 # a folder you put there
