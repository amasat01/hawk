"""Checks of the binding's placement calls, run from test_binding.py on the opened cpu library.

`door_serving` answers which library serves a memory, `door_at` the door of one library for a
place, and `doors_made` the doors made so far. The binding keeps a door with its library.
"""

import gc

import _osprey as o


def run(done, raises, not_run, backends):
    """Run every row; `backends` holds two opened handles of the cpu library, `second` and `cpu`."""
    library, other = backends["second"], backends["cpu"]
    assert o.doors_made(library) == (), "no door is made by asking"
    host = o.door_serving([library], None)
    assert host.ctx_info()["device"] == -1 and o.door_serving([library], None) is host
    assert o.door_at(library) is host and o.door_at(library, None) is host
    done.append(
        "door_serving: host memory gives the host library's door, the same object on a second ask"
    )
    assert o.doors_made(library) == (host,) and o.doors_made(other) == ()
    done.append("doors_made: lists exactly the doors made from that library")
    error = raises(
        (o.NotWritten, o.BadRequest, o.Fault),
        lambda: o.door_serving([library], (2, 0)),
        "door_serving: a device no library serves is refused",
    )
    assert isinstance(error, o.BadRequest), type(error)
    assert str(error).startswith("no library serves the DLPack device (2, 0): library 0: "), str(
        error
    )
    assert o.doors_made(library) == (host,), "a refused ask leaves no door behind"
    done.append("door_serving: the refusal names the device and each library's reason")
    error = raises(o.BadRequest, lambda: o.door_serving([], None), "door_serving: no library given")
    assert str(error) == "no library serves host memory: no library was given", str(error)
    libraries = [library]
    kept = o.door_serving(libraries, None)
    del libraries
    gc.collect()
    assert kept.ctx_info()["device"] == -1 and o.door_serving([library], None) is kept
    done.append(
        "door_serving: a door stays usable and kept once the caller drops its list of libraries"
    )
    not_run.append(
        "door_serving: a device pair a library serves, and a device of another type: needs a device"
    )
