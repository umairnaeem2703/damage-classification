import shutil

import numpy as np
import pytest

from qugs import config, data
from synthetic import make_signals, write_dataset, write_recording

N = 1024


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """The text files of a short synthetic Dataset A and B, written once."""
    folder = tmp_path_factory.mktemp("raw")
    signals = make_signals(N)
    for dataset in "AB":
        write_dataset(folder, dataset, signals)
    return folder, signals


@pytest.fixture
def small(monkeypatch, tmp_path, written):
    """A private copy of those files, so a test may damage one."""
    monkeypatch.setattr(config, "N_SAMPLES", N)
    shutil.copytree(written[0], tmp_path / "raw")
    return tmp_path, written[1]


def test_file_names():
    assert data.file_name("A", 0) == "zzzAU.TXT"
    assert data.file_name("B", 17) == "zzzBD17.TXT"


def test_parse_file_with_header_and_trailing_tab(tmp_path):
    signals = make_signals(64)[0]
    path = tmp_path / "zzzAU.TXT"
    write_recording(path, signals)
    time, parsed = data.parse_file(path)
    assert parsed.shape == (30, 64) and parsed.dtype == np.float32
    assert np.allclose(parsed, signals, rtol=1e-5)
    assert np.isclose(time[1] - time[0], 1 / 1024, rtol=1e-4)
    assert len(data.read_header(path)) == 11


def test_cache_round_trip(small):
    tmp_path, signals = small
    report = data.build_cache("A", tmp_path / "raw", tmp_path / "cache")
    assert all(all(c.values()) for c in report["checks"].values()) and len(report["checks"]) == 31
    assert np.array(report["stats"]["std"]).shape == (31, 30)
    cached = data.load_signals("A", tmp_path / "cache")
    assert cached.shape == (31, 30, N)
    assert np.allclose(cached, signals, rtol=1e-5)
    assert data.cache_report("A", tmp_path / "cache") is not None


def test_dataset_b_report_has_no_statistics(small):
    tmp_path, _ = small
    report = data.build_cache("B", tmp_path / "raw", tmp_path / "cache")
    assert "stats" not in report


@pytest.mark.parametrize("damage", ["short", "nan"])
def test_bad_recording_leaves_no_cache(small, damage):
    tmp_path, signals = small
    bad = signals[3].copy()
    if damage == "short":
        bad = bad[:, :-1]
    else:
        bad[5, 100] = np.nan
    write_recording(data.raw_path("A", 3, tmp_path / "raw"), bad)
    with pytest.raises(ValueError, match="zzzAD3"):
        data.build_cache("A", tmp_path / "raw", tmp_path / "cache")
    assert data.cache_report("A", tmp_path / "cache") is None
    assert not list((tmp_path / "cache").glob("*.npy"))


def test_present_files_are_not_downloaded_again(small):
    tmp_path, _ = small
    data.download_dataset("A", tmp_path / "raw")  # would need the network if anything were missing
    assert data.missing_files("A", tmp_path / "raw") == []


def test_dataset_b_guard(small):
    tmp_path, _ = small
    cache, log = tmp_path / "cache", tmp_path / "access.jsonl"
    data.build_cache("B", tmp_path / "raw", cache)
    model = tmp_path / "model.pt"

    with pytest.raises(data.DatasetBGuardError):
        data.load_signals("B", cache)
    with pytest.raises(data.DatasetBGuardError, match="List the final model"):
        data.load_dataset_b([], cache_dir=cache, log_path=log)
    with pytest.raises(data.DatasetBGuardError, match="missing"):
        data.load_dataset_b([model], cache_dir=cache, log_path=log)
    assert data.access_log(log) == []

    model.write_bytes(b"weights")
    assert data.load_dataset_b([model], cache_dir=cache, log_path=log).shape == (31, 30, N)
    for reason in (None, "  "):
        with pytest.raises(data.DatasetBGuardError, match="already opened"):
            data.load_dataset_b([model], reason=reason, cache_dir=cache, log_path=log)
    data.load_dataset_b([model], reason="figure was cut off", cache_dir=cache, log_path=log)
    assert [e["reason"] for e in data.access_log(log)] == ["first and only test run", "figure was cut off"]


def test_colab_reads_a_local_copy_of_the_drive_cache(small, monkeypatch):
    tmp_path, signals = small
    drive = tmp_path / "drive"
    data.build_cache("A", tmp_path / "raw", drive / "cache")
    monkeypatch.setattr(config, "DRIVE", drive)
    monkeypatch.setattr(config, "COLAB_CACHE_DIR", tmp_path / "local")
    data.load_signals("A", drive / "cache")
    assert not (tmp_path / "local").exists()  # not on Colab: nothing is copied
    monkeypatch.setattr(config, "DRIVE_MOUNTED", True)
    loaded = data.load_signals("A", drive / "cache")
    assert (tmp_path / "local" / "A.npy").is_file()
    assert np.allclose(loaded, signals, rtol=1e-5)


def test_tables_of_earlier_notebooks(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "ROOT", tmp_path / "repo")
    assert config.find_table("02_x.csv") is None
    with pytest.raises(FileNotFoundError, match="notebook 02"):
        config.require_table("02_x.csv")
    for folder in ("repo/results", "results"):  # this machine's own copy wins
        (tmp_path / folder / "tables").mkdir(parents=True)
        (tmp_path / folder / "tables" / "02_x.csv").write_text("a")
        assert config.require_table("02_x.csv") == tmp_path / folder / "tables" / "02_x.csv"
