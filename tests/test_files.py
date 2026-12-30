from pathlib import Path

from tennis_elo.files import atomic_write


def test_atomic_write_creates_the_file_and_leaves_nothing_else(tmp_path):
    atomic_write(tmp_path / "a.csv", b"x")

    assert (tmp_path / "a.csv").read_bytes() == b"x"
    assert [p.name for p in tmp_path.iterdir()] == ["a.csv"]


def test_two_overlapping_writes_of_the_same_file_both_succeed(tmp_path, monkeypatch):
    target = tmp_path / "a.csv"
    real_replace = Path.replace
    calls = []

    def replace_after_another_writer(source, destination):
        calls.append(source)
        if len(calls) == 1:  # a second writer runs just before the first rename
            atomic_write(target, b"second")
        return real_replace(source, destination)

    monkeypatch.setattr(Path, "replace", replace_after_another_writer)
    atomic_write(target, b"first")

    assert target.read_bytes() == b"first"
    assert [p.name for p in tmp_path.iterdir()] == ["a.csv"]
