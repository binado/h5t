"""Write-side attribute serialization and validation."""

from __future__ import annotations

import dataclasses
import json
from enum import Enum
from pathlib import Path
from typing import Annotated

import h5py
import numpy as np
import pytest

import h5t


def test_json_converter_and_serializer_round_trip(tmp_path: Path) -> None:
    @h5t.dataset(data="data")
    @dataclasses.dataclass
    class Measurement:
        data: np.ndarray
        config: Annotated[
            dict[str, list[int]],
            h5t.Attr(converter=json.loads, serializer=json.dumps),
        ]

    @h5t.group()
    @dataclasses.dataclass
    class Schema:
        payload: Annotated[
            dict[str, list[int]],
            h5t.Name("stored-payload"),
            h5t.Attr(converter=json.loads, serializer=json.dumps),
        ]
        measurement: Measurement

    path = tmp_path / "json.h5"
    config = {"numbers": [1, 2]}
    h5t.dump(Schema(config, Measurement(np.arange(3), config)), path, root="/group")
    with h5py.File(path, "r") as file:
        group = file["/group"]
        assert json.loads(group.attrs["stored-payload"]) == config
        assert json.loads(group["measurement"].attrs["config"]) == config

    loaded = h5t.load(Schema, path, root="/group")
    assert loaded.payload == config
    assert loaded.measurement.config == config
    np.testing.assert_array_equal(loaded.measurement.data, np.arange(3))


def test_serializer_failure_is_public_chained_and_path_aware(tmp_path: Path) -> None:
    def broken(value: str) -> str:
        raise RuntimeError(f"cannot encode {value}")

    @h5t.group()
    @dataclasses.dataclass
    class Schema:
        value: Annotated[str, h5t.Name("stored"), h5t.Attr(serializer=broken)]

    with pytest.raises(h5t.ConversionError, match="cannot encode") as caught:
        h5t.dump(Schema("bad"), tmp_path / "failure.h5", root="/group")
    assert caught.value.path == "/group@stored"
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_write_validates_before_serializing(tmp_path: Path) -> None:
    calls: list[int] = []

    def serialize(value: int) -> str:
        calls.append(value)
        return str(value)

    @h5t.group()
    @dataclasses.dataclass
    class Schema:
        value: Annotated[int, h5t.Attr(serializer=serialize)]
        optional: Annotated[int | None, h5t.Attr(serializer=serialize)] = None

    path = tmp_path / "valid.h5"
    h5t.dump(Schema("3"), path)
    with h5py.File(path, "r") as file:
        assert file.attrs["value"] == "3"
        assert "optional" not in file.attrs

    with pytest.raises(h5t.ValidationError) as caught:
        h5t.dump(Schema("not-an-int"), tmp_path / "validation.h5", root="/group")
    assert caught.value.path == "/group@value"
    assert calls == [3]


def test_numpy_attributes_enums_and_scalars_are_hdf5_writable(tmp_path: Path) -> None:
    class Mode(Enum):
        FAST = "fast"

    @h5t.group()
    @dataclasses.dataclass
    class Schema:
        array: Annotated[np.ndarray, h5t.Attr()]
        mode: Mode
        count: int
        scalar: np.int64

    path = tmp_path / "native.h5"
    h5t.dump(Schema(np.arange(3), Mode.FAST, 3, np.int64(4)), path)
    with h5py.File(path, "r") as file:
        np.testing.assert_array_equal(file.attrs["array"], np.arange(3))
        assert file.attrs["mode"] == "fast"
        assert file.attrs["count"] == 3
        assert file.attrs["scalar"] == 4


def test_converter_is_not_used_as_an_implicit_serializer(tmp_path: Path) -> None:
    @h5t.group()
    @dataclasses.dataclass
    class Schema:
        payload: Annotated[dict[str, int], h5t.Attr(converter=json.loads)]

    with pytest.raises(h5t.ValidationError, match=r"Attr\(serializer") as caught:
        h5t.dump(Schema({"value": 1}), tmp_path / "one-way.h5", root="/group")
    assert caught.value.path == "/group@payload"


@pytest.mark.parametrize("argument", ["converter", "serializer"])
def test_attr_operations_must_be_callable(argument: str) -> None:
    with pytest.raises(h5t.SchemaError, match=rf"Attr\.{argument} must be callable"):

        @h5t.group()
        @dataclasses.dataclass
        class Invalid:
            value: Annotated[int, h5t.Attr(**{argument: 1})]  # type: ignore[arg-type]


def test_attr_marker_may_appear_only_once_with_serializers() -> None:
    with pytest.raises(h5t.SchemaError, match="Attr may appear only once"):

        @h5t.group()
        @dataclasses.dataclass
        class Invalid:
            value: Annotated[str, h5t.Attr(serializer=str), h5t.Attr(serializer=repr)]
