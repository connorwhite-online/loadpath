"""SIGTERM on `loadpath run` left its multiprocessing workers computing: the handler
exits with os._exit, which skips the pools' shutdown (reported from a clean-machine
test of 0.1.9). `_stop_children` ends them first."""
import multiprocessing as mp
import time


def _spin():
    while True:
        time.sleep(0.05)


def test_stop_children_ends_pool_workers():
    from loadpath.__main__ import _stop_children

    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_spin) for _ in range(2)]
    for p in ps:
        p.start()
    assert all(p.is_alive() for p in ps)
    _stop_children()
    for p in ps:
        p.join(10)
    assert not any(p.is_alive() for p in ps)


if __name__ == "__main__":
    test_stop_children_ends_pool_workers()
    print("all 1 passed")
