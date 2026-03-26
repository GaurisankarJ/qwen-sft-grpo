import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import data_preprocessing.utils as dp_utils  # noqa: E402


class FakeResponse:
    def __init__(self, content=b"abc", chunks=None):
        self.content = content
        self._chunks = chunks or [b"a", b"b"]

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=8192):
        del chunk_size
        for chunk in self._chunks:
            yield chunk


def test_download_data_writes_file(monkeypatch, tmp_path):
    monkeypatch.setattr(dp_utils, "DATA_PATH", f"{tmp_path}/")
    monkeypatch.setattr(
        dp_utils.requests, "get", lambda _url, timeout=30: FakeResponse(content=b"xyz")
    )
    dp_utils.download_data("https://example.com/file.bin", "file.bin")
    assert (tmp_path / "file.bin").read_bytes() == b"xyz"


def test_download_data_stream_skips_existing(monkeypatch, tmp_path):
    existing = tmp_path / "a.bin"
    existing.write_bytes(b"old")
    monkeypatch.setattr(dp_utils, "DATA_PATH", f"{tmp_path}/")

    called = {"count": 0}

    def fake_get(_url, stream=True, timeout=60):
        del stream, timeout
        called["count"] += 1
        return FakeResponse(chunks=[b"new"])

    monkeypatch.setattr(dp_utils.requests, "get", fake_get)
    dp_utils.download_data_stream("https://example.com/a.bin", "a.bin")
    assert called["count"] == 0
    assert existing.read_bytes() == b"old"


def test_read_write_json_and_read_text_and_tsv(monkeypatch, tmp_path):
    monkeypatch.setattr(dp_utils, "DATA_PATH", f"{tmp_path}/")
    (tmp_path / "sample.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "sample.tsv").write_text("a\tb\n1\t2\n", encoding="utf-8")

    assert dp_utils.read_file("sample.txt") == "hello"
    assert list(dp_utils.read_tsv("sample.tsv").columns) == ["a", "b"]

    payload = [{"x": "1"}]
    dp_utils.save_json(payload, "d.json")
    assert dp_utils.read_json("d.json") == payload


def test_unzip_and_rename(monkeypatch, tmp_path):
    import zipfile

    monkeypatch.setattr(dp_utils, "DATA_PATH", f"{tmp_path}/")
    src = tmp_path / "source.txt"
    src.write_text("content", encoding="utf-8")
    archive = tmp_path / "src.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(src, arcname="inside.txt")

    dp_utils.unzip_file("src.zip")
    assert (tmp_path / "inside.txt").exists()

    (tmp_path / "a.tsv").write_text("x\ty\n", encoding="utf-8")
    dp_utils.rename_tsv("a.tsv", "renamed")
    assert (tmp_path / "renamed.tsv").exists()


def test_download_and_save_dataset(monkeypatch, tmp_path):
    class FakeDataset:
        def __init__(self):
            self.saved_path = None

        def save_to_disk(self, path):
            self.saved_path = path

    fake_dataset = FakeDataset()
    monkeypatch.setattr(dp_utils, "DATA_PATH", "data/")
    monkeypatch.setattr(dp_utils.datasets, "load_dataset", lambda name, *args: fake_dataset)
    module_path = tmp_path / "pkg" / "utils.py"
    module_path.parent.mkdir(parents=True, exist_ok=True)
    module_path.write_text("# stub", encoding="utf-8")
    monkeypatch.setattr(dp_utils, "__file__", str(module_path))

    out = dp_utils.download_and_save_dataset("my_ds")
    assert out is fake_dataset
    assert fake_dataset.saved_path.endswith("data/my_ds.json")
