"""A --sample_prompts file is read the way caption files are, whatever wrote it.

The command line takes a prompts file the user writes (docs/CLI.md). On Windows that file often isn't plain UTF-8:
PowerShell 5.1's `>` and Out-File write UTF-16 with a byte-order mark, `Out-File -Encoding utf8` writes UTF-8 with
one, and Set-Content writes the ANSI code page. The trainer read it as strict UTF-8, so a UTF-16 or ANSI file stopped
the run with a UnicodeDecodeError before it started, and a UTF-8 file with a mark put that mark in front of the first
prompt's trigger word."""
import pytest

from fizgig.families.train import _read_prompts_file

LINES = "zwxem, a woman in a garden\n# a note\n\nzwxem at dusk, café lights\n"
WANT = ["zwxem, a woman in a garden", "zwxem at dusk, café lights"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_a_prompts_file_reads_the_same_in_every_windows_encoding(tmp_path, encoding):
    p = tmp_path / "sample_prompts.txt"
    p.write_bytes(LINES.replace("\n", "\r\n").encode(encoding))
    assert _read_prompts_file(str(p)) == WANT


def test_the_old_read_is_what_went_wrong(tmp_path):
    p = tmp_path / "sample_prompts.txt"
    p.write_bytes(LINES.encode("utf-8-sig"))
    with open(p, encoding="utf-8") as f:                        # how the trainer read it
        assert f.readline().startswith("﻿")                 # the mark, in front of the trigger word
    p.write_bytes(LINES.encode("utf-16"))
    with pytest.raises(UnicodeDecodeError):
        open(p, encoding="utf-8").read()
