#!/usr/bin/env python

from pytest import raises, mark
from msgpack import packb, unpackb, Unpacker, FormatError, StackError, OutOfData, ExtType

import datetime
import gc
import sys


class DummyException(Exception):
    pass


def raise_dummy(obj):
    raise DummyException


def test_raise_on_find_unsupported_value():
    with raises(TypeError):
        packb(datetime.datetime.now())


def test_raise_from_object_hook():
    def hook(obj):
        raise DummyException

    raises(DummyException, unpackb, packb({}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_pairs_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": {"buzz": "spam"}}), object_hook=hook)
    raises(
        DummyException,
        unpackb,
        packb({"fizz": {"buzz": "spam"}}),
        object_pairs_hook=hook,
    )

    up = Unpacker(object_hook=hook)

    def up_unpack(x):
        up.feed(x)
        return up.unpack()

    raises(DummyException, up_unpack, packb({}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": {"buzz": "spam"}}))
    raises(
        DummyException,
        up_unpack,
        packb({"fizz": {"buzz": "spam"}}),
    )


def test_invalidvalue():
    incomplete = b"\xd9\x97#DL_"  # raw8 - length=0x97
    with raises(ValueError):
        unpackb(incomplete)

    with raises(OutOfData):
        unpacker = Unpacker()
        unpacker.feed(incomplete)
        unpacker.unpack()

    with raises(FormatError):
        unpackb(b"\xc1")  # (undefined tag)

    with raises(FormatError):
        unpackb(b"\x91\xc1")  # fixarray(len=1) [ (undefined tag) ]

    with raises(StackError):
        unpackb(b"\x91" * 3000)  # nested fixarray(len=1)


def test_strict_map_key():
    valid = {"unicode": 1, b"bytes": 2}
    packed = packb(valid, use_bin_type=True)
    assert valid == unpackb(packed, raw=False, strict_map_key=True)

    invalid = {42: 1}
    packed = packb(invalid, use_bin_type=True)
    with raises(ValueError):
        unpackb(packed, raw=False, strict_map_key=True)


def test_unpacker_should_not_crash_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    try:
        up.unpack()  # ValueError: int is not allowed for map key ...
    except Exception:
        pass
    up.skip()  # SIGSEGV (resumes from a corrupt parser context)


@mark.parametrize("method", ["unpack", "skip"])
@mark.parametrize(
    "payload, kwargs, exc",
    [
        # fixmap(3): int key (rejected by strict_map_key) + empty bin8
        (b"\x83\x73\xc4\x00", {}, ValueError),
        # fixmap(1): {"k": empty str8}, object_hook raises
        (b"\x81\xa1k\xd9\x00", {"object_hook": raise_dummy}, DummyException),
        # fixarray(1): [empty bin16], list_hook raises
        (b"\x91\xc5\x00\x00", {"list_hook": raise_dummy}, DummyException),
    ],
    ids=["strict_map_key", "object_hook", "list_hook"],
)
def test_unpacker_reuse_after_error_on_empty_value(payload, kwargs, exc, method):
    up = Unpacker(**kwargs)
    up.feed(payload)
    with raises(exc):
        up.unpack()

    # The failed parse must not be resumed with its zero-length trail.
    up.feed(packb("sentinel"))
    results = []
    while True:
        try:
            results.append(getattr(up, method)())
        except OutOfData:
            break
    assert results
    if method == "unpack":
        assert results[-1] == "sentinel"


@mark.skipif(
    "not hasattr(sys, 'getrefcount') == True",
    reason="sys.getrefcount() is needed to pass this test",
)
def test_unpacker_reuse_after_object_hook_error():
    marker = object()
    failed = []

    def ext_hook(code, data):
        return marker

    def object_hook(obj):
        if not failed:
            failed.append(True)
            raise DummyException
        return obj

    up = Unpacker(ext_hook=ext_hook, object_hook=object_hook, strict_map_key=False)
    basecnt = sys.getrefcount(marker)

    # {marker: 1}: the map has already taken the key when object_hook raises.
    packed = packb({ExtType(1, b"k"): 1})
    up.feed(packed)
    try:
        up.unpack()
    except DummyException:
        pass
    else:
        raise AssertionError("object_hook did not raise")
    gc.collect()
    # The failed map and its key are released exactly once.
    assert sys.getrefcount(marker) == basecnt

    # Reuse must not hand the consumed key to the failed map again.
    up.feed(packed)
    results = list(up)
    assert results[-1] == {marker: 1}
    del results
    gc.collect()
    assert sys.getrefcount(marker) == basecnt


@mark.skipif(
    "not hasattr(sys, 'getrefcount') == True",
    reason="sys.getrefcount() is needed to pass this test",
)
def test_unpacker_reuse_after_list_hook_error():
    marker = object()

    def ext_hook(code, data):
        return marker

    up = Unpacker(ext_hook=ext_hook, list_hook=raise_dummy)
    basecnt = sys.getrefcount(marker)

    # [[marker], 5]: the inner array is already full when list_hook raises.
    up.feed(packb([[ExtType(1, b"m")], 5]))
    try:
        up.unpack()
    except DummyException:
        pass
    else:
        raise AssertionError("list_hook did not raise")
    gc.collect()
    assert sys.getrefcount(marker) == basecnt

    # Items fed after the error must not be stored past the end of the
    # failed inner array.
    up.feed(b"\x00" * 10000)
    results = list(up)
    assert results[-10001:] == [5] + [0] * 10000


@mark.skipif(
    "not hasattr(sys, 'getrefcount') == True",
    reason="sys.getrefcount() is needed to pass this test",
)
@mark.parametrize(
    "tail, exc",
    [
        (b"\xc1", FormatError),  # (undefined tag)
        (b"\x91" * 3000, StackError),  # nested fixarray(len=1)
    ],
    ids=["FormatError", "StackError"],
)
def test_unpacker_released_after_format_or_stack_error(tail, exc):
    marker = object()

    def ext_hook(code, data):
        return marker

    up = Unpacker(ext_hook=ext_hook)
    basecnt = sys.getrefcount(marker)

    # fixarray(2) [marker, <tail>]
    up.feed(b"\x92" + packb(ExtType(1, b"m")) + tail)
    try:
        up.unpack()
    except exc:
        pass
    else:
        raise AssertionError("%s was not raised" % exc.__name__)
    gc.collect()
    assert sys.getrefcount(marker) == basecnt


@mark.skipif(
    "not hasattr(sys, 'getrefcount') == True",
    reason="sys.getrefcount() is needed to pass this test",
)
@mark.parametrize(
    "bad",
    [
        b"\x91\x91\xc1",  # fixarray(1) [fixarray(1) [(undefined tag)]]
        b"\x91\x81\x90\xc1",  # fixarray(1) [fixmap(1) {[]: (undefined tag)}]
    ],
    ids=["nested_array", "empty_array_key"],
)
def test_unpacker_skip_error_after_nested_unpack(bad):
    up = Unpacker()
    up.feed(packb([[[1]]]))
    outer = up.unpack()
    assert outer == [[[1]]]
    middle = outer[0]
    inner = middle[0]
    basecnt = (sys.getrefcount(middle), sys.getrefcount(inner))

    # skip() builds no objects, so a failed skip must not release the
    # objects left over from the previous unpack().
    up.feed(bad)
    with raises(FormatError):
        up.skip()
    gc.collect()
    assert (sys.getrefcount(middle), sys.getrefcount(inner)) == basecnt
    assert outer == [[[1]]]
