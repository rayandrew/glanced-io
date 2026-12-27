import h5py
import numpy as np
import pytest
import torch

from glanced_io.config import ConfigError, load_run
from glanced_io.data import make
from glanced_io.data.dataset import OptimizedDataset, OriginalDataset
from glanced_io.data.era5 import GRIDS, TRAINING_VARIABLES


def sample(kind, workspace, layout, index=3):
    overrides = {"data_dir": str(workspace / "data" / layout), "layout": layout}
    dataset = kind(load_run("sfno-sm", "optimized", "local", overrides=overrides).train_config(workspace))
    np.random.seed(7)
    return dataset, dataset[index]


@pytest.fixture
def same_fields(workspace):
    """Copy the fields of the 'variables' files into the 'single' files."""
    for path in (workspace / "data" / "variables" / "train").glob("*.h5"):
        with (
            h5py.File(path) as source,
            h5py.File(workspace / "data" / "single" / "train" / path.name, "r+") as to,
        ):
            to["data"][:] = np.stack([source[name][:] for name in TRAINING_VARIABLES])
    return workspace


def test_all_pipelines_give_the_model_the_same_numbers(same_fields):
    _, original = sample(OriginalDataset, same_fields, "variables")
    inputs, difference, _, _, interval, _ = OriginalDataset.collate([original])
    expected = inputs, difference[:, 0], interval[:, 0]
    for layout in ("variables", "single"):
        _, batch = sample(OptimizedDataset, same_fields, layout)
        for actual, wanted in zip(batch, expected, strict=True):
            assert actual.shape == wanted.shape
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


def test_random_data_is_normalized(workspace):
    _, (inputs, difference, _) = sample(OptimizedDataset, workspace, "variables")
    for tensor in (inputs, difference):
        assert abs(tensor.mean()) < 0.02
        assert abs(tensor.std() - 1) < 0.02


def test_target_file_moves_to_the_next_year(workspace, tmp_path):
    dataset, _ = sample(OptimizedDataset, workspace, "variables")
    names = ["1979_1456.h5", "1979_1457.h5", "1980_0000.h5", "1980_0001.h5", "1980_0002.h5"]
    for name in names:
        (tmp_path / name).touch()
    dataset.train_dir = tmp_path
    targets = [dataset.target_file(str(tmp_path / names[0]), hours) for hours in (6, 12, 24)]
    assert targets == [str(tmp_path / names[steps]) for steps in (1, 2, 4)]


@pytest.mark.parametrize(("getname_status", "stripes"), [(0, True), (25, False)])
def test_only_lustre_folders_are_striped(tmp_path, monkeypatch, getname_status, stripes):
    lfs = tmp_path / "lfs"
    lfs.write_text(
        f'#!/bin/sh\necho "$@" >> "{tmp_path}/calls"\n[ "$1" = getname ] && exit {getname_status}\nexit 0\n'
    )
    lfs.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    make.create_train_dir(tmp_path / "data", stripe="2x128")
    assert ("setstripe -c 2 -S 128M" in (tmp_path / "calls").read_text()) == stripes


def test_a_stripe_can_use_all_targets():
    assert make.stripe_options("allx64") == ["-c", "-1", "-S", "64M"]
    with pytest.raises(ConfigError, match="such as 2x128"):
        make.stripe_options("128")


def test_leap_years_have_four_more_files():
    assert len(GRIDS["lg"].file_names([1980])) == 1464
    assert len(GRIDS["lg"].file_names([1981])) == 1460
