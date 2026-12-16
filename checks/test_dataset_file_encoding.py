"""A dataset file written by hand loads in the encodings Windows tools write.

The command line takes a dataset .toml the user writes (docs/CLI.md). Saved by Notepad as "UTF-8 with BOM", by
PowerShell 5.1's `>` (UTF-16) or by Set-Content (the ANSI code page), it failed to load: "Found invalid character in
key name: '['" for the first, a UnicodeDecodeError for the others."""
import pytest

from fizgig.dataset.config import load_user_config

TEXT = '[general]\nresolution = [512, 512]\n\n[[datasets]]\nimage_directory = "C:/data/caf\u00e9"\n'


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_a_dataset_file_loads_in_every_windows_encoding(tmp_path, encoding):
    p = tmp_path / "my_dataset.toml"
    p.write_bytes(TEXT.replace("\n", "\r\n").encode(encoding))
    config = load_user_config(str(p))
    assert config["general"]["resolution"] == [512, 512]
    assert config["datasets"][0]["image_directory"] == "C:/data/caf\u00e9"
