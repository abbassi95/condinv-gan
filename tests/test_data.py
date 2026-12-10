import numpy as np
import pytest

from condinv import data as D

PROCESSED = D.data_dir() / "processed"
needs_data = pytest.mark.skipif(not (PROCESSED / "images.npy").exists(), reason="run scripts/prepare_data.py")


def test_index_roundtrip():
    tid = np.arange(D.N_TUPLES)
    for hue in (0, 3, 9):
        idx = D.image_index(tid, hue)
        t2, h2 = D.tuple_of_index(idx)
        assert np.array_equal(t2, tid) and np.all(h2 == hue)
    all_idx = D.image_index(tid[:, None], np.arange(D.N_HUES)[None, :])
    assert np.array_equal(np.sort(all_idx.ravel()), np.arange(D.N_IMAGES))


def test_image_index_sets_only_object_hue():
    tid = np.arange(0, D.N_TUPLES, 37)
    f0 = D.factor_indices(D.image_index(tid, 0))
    f7 = D.factor_indices(D.image_index(tid, 7))
    assert np.all(f0[:, 2] == 0) and np.all(f7[:, 2] == 7)
    assert np.array_equal(np.delete(f0, 2, axis=1), np.delete(f7, 2, axis=1))


def test_hue_vector():
    v = D.hue_vector(np.arange(D.N_HUES))
    assert np.allclose(np.linalg.norm(v, axis=1), 1)
    assert np.allclose(v[0], [1, 0])
    assert len(np.unique(v.round(6), axis=0)) == D.N_HUES


def test_splits():
    s = D.make_splits(0)
    sizes = {k: len(v) for k, v in s.items()}
    assert sizes == {"train": 38400, "val": 4800, "test": 4800}
    allt = np.concatenate(list(s.values()))
    assert np.array_equal(np.sort(allt), np.arange(D.N_TUPLES))
    s2 = D.make_splits(0)
    assert all(np.array_equal(s[k], s2[k]) for k in s)


def test_dilate():
    m = np.zeros((1, 9, 9), bool)
    m[0, 4, 4] = True
    assert D.dilate(m, 2).sum() == 25
    m[0, 0, 0] = True  # corner: no wrap-around to the opposite side
    assert not D.dilate(m, 1)[0, 8, 8]


@needs_data
def test_processed_matches_hdf5():
    import h5py

    raw = D.data_dir() / "raw" / "3dshapes.h5"
    images = np.load(PROCESSED / "images.npy", mmap_mode="r")
    idx = np.sort(np.random.default_rng(0).choice(D.N_IMAGES, 50, replace=False))
    with h5py.File(raw, "r") as f:
        assert np.array_equal(images[idx], f["images"][idx])
        lab = f["labels"][idx]
    fi = D.factor_indices(idx)
    assert np.allclose(lab[:, 2], fi[:, 2] / 10)  # object hue values are 0.0, 0.1, ..., 0.9
    assert np.allclose(lab[:, 0], fi[:, 0] / 10)


@needs_data
def test_split_file_matches_seed():
    with np.load(PROCESSED / "splits.npz") as s:
        ref = D.make_splits(int(s["seed"]))
        for k in ref:
            assert np.array_equal(s[k], ref[k])


@needs_data
def test_background_identical_across_hues():
    ds = D.ShapesData("test")
    tid = ds.tids[:200]
    bg = ds.mask_background(tid)
    imgs = np.stack([ds.image(tid, h) for h in range(D.N_HUES)])  # (10, N, 64, 64, 3)
    diff = (imgs.max(0).astype(int) - imgs.min(0)).max(-1)
    assert np.all(diff[bg] == 0)
    assert bg.mean() > 0.6


@needs_data
def test_object_changes_inside_core():
    ds = D.ShapesData("val")
    tid = ds.tids[:200]
    core = ds.mask_core(tid)
    assert np.all(core.reshape(len(tid), -1).sum(1) >= 200)
    a = ds.source(tid).astype(int)
    b = ds.image(tid, np.full(len(tid), 5)).astype(int)
    per_px = np.abs(a - b).max(-1)
    assert np.all(per_px[core] > D.CORE_THRESHOLD // 2)


@needs_data
def test_batch_read_order():
    ds = D.ShapesData("train")
    tid = ds.tids[[500, 3, 20000, 3]]
    hue = np.array([2, 0, 9, 4])
    batch = ds.image(tid, hue)
    for i in range(4):
        assert np.array_equal(batch[i], ds.images[D.image_index(tid[i], hue[i])])
    assert ds.image(tid[0], hue[0]).shape == (64, 64, 3)
