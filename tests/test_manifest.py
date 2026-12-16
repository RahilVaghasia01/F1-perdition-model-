import pytest

from apex.ingest import manifest


@pytest.fixture(autouse=True)
def tmp_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(manifest, "MANIFEST", tmp_path / "manifest.parquet")


def test_empty_manifest_has_nothing_done():
    m = manifest.load()
    assert not manifest.is_done(m, 2023, 1, "R")


def test_record_then_is_done():
    m = manifest.load()
    m = manifest.record(m, 2023, 1, "R", "ok")
    assert manifest.is_done(m, 2023, 1, "R")
    assert manifest.MANIFEST.exists()


def test_missing_status_is_not_done():
    m = manifest.load()
    m = manifest.record(m, 2023, 1, "S", "missing")
    assert not manifest.is_done(m, 2023, 1, "S")


def test_record_overwrites_not_duplicates():
    m = manifest.load()
    m = manifest.record(m, 2023, 1, "R", "missing")
    m = manifest.record(m, 2023, 1, "R", "ok")
    assert len(m) == 1
    assert manifest.is_done(m, 2023, 1, "R")


def test_saved_manifest_can_be_loaded():
    manifest.record(manifest.load(), 2023, 1, "R", "ok")

    loaded = manifest.load()

    assert manifest.is_done(loaded, 2023, 1, "R")