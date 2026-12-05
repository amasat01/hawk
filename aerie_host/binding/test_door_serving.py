"""Checks of the binding's placement calls, run from test_binding.py on the opened cpu library.

`door_serving` answers which library serves a memory, `door_at` the door of one library for a
place, and `doors_made` the doors made so far. The binding keeps a door with its library.
"""

import gc

import _aerie as o
from test_door import device_door


def check_device_serving(library, device_library, done, raises):
    """A device memory is served by the device library: `library` (the cpu one) refuses it.

    DLPack device type 2 is CUDA memory, 10 is ROCm memory.
    """
    served = o.door_serving([library, device_library], (2, 0))
    info = served.ctx_info()
    assert (info["device_type"], info["device"]) == (2, 0), info
    assert o.door_serving([device_library], (2, 0)) is served
    assert served in o.doors_made(device_library) and served is not o.door_serving([library], None)
    done.append(
        "door_serving: a device pair gives the device library's door, the same object again"
    )
    made = o.doors_made(device_library)
    for device, reason in (((10, 0), "its device 0 is of another type"), ((2, 99), "device 99")):
        error = raises(
            o.BadRequest,
            lambda: o.door_serving([device_library], device),
            f"door_serving: the device {device} is refused",
        )
        asked = f"no library serves the DLPack device {device}: cuda: "
        assert str(error).startswith(asked) and reason in str(error), str(error)
    assert o.doors_made(device_library) == made, "a refused ask leaves no door behind"
    done.append("door_serving: another memory type and an absent ordinal are refused by name")


def run(done, raises, not_run, backends):
    """Run every row; `backends` holds two opened handles of the cpu library, `second` and `cpu`,
    and the device library's as `cuda` when given.
    """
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
    assert str(error).startswith("no library serves the DLPack device (2, 0): cpu: "), str(error)
    assert o.doors_made(library) == (host,), "a refused ask leaves no door behind"
    done.append("door_serving: the refusal names the device and each library's reason")
    fresh = backends["cpu"]
    error = raises(
        o.BadRequest,
        lambda: o.door_serving([fresh, fresh], (10, 3)),
        "door_serving: a device type no library states is refused",
    )
    assert str(error).count("cpu: its device 3 is of another type (it serves type 1)") == 2, str(
        error
    )
    assert o.doors_made(fresh) == (), "a library of another device type gets no door"
    done.append("door_serving: libraries are named by their stated name and get no door")
    facts = o.library_info(library)
    assert facts["name"] == "cpu" and facts["device_type"] == 1, facts
    states = host.ctx_info()
    assert (facts["abi_major"], facts["abi_minor"]) == (states["abi_major"], states["abi_minor"])
    assert set(facts) == {"name", "abi_major", "abi_minor", "device_type"}, facts
    done.append("library_info: the cpu library states its name, device type and door version")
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
    if "cuda" in backends and device_door(backends["cuda"]) is not None:
        check_device_serving(library, backends["cuda"], done, raises)
    else:
        not_run.append("door_serving: the device rows: no device library with a runtime is given")
