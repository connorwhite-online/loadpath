"""The compiled distance transform is scipy's, exactly."""
import numpy as np
from scipy import ndimage

from loadpath import edtjit


def test_distance_equals_scipy_on_random_sets():
    rng = np.random.default_rng(3)
    for shape, p in (((23, 17, 31), 0.01), ((9, 40, 12), 0.2), ((15, 15, 15), 0.0005)):
        s = rng.random(shape) < p
        s[0, 0, 0] = True
        assert np.abs(edtjit.distance(s) - ndimage.distance_transform_edt(~s)).max() < 1e-9


def test_no_source_is_infinite_and_a_full_set_is_zero():
    assert np.isinf(edtjit.distance(np.zeros((4, 5, 6), bool))).all()
    assert not edtjit.distance(np.ones((4, 5, 6), bool)).any()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
