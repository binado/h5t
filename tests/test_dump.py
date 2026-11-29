import dataclasses
import json
from typing import Annotated, TypedDict

import h5py
import numpy as np
import pytest

import h5t


@h5t.group()
@dataclasses.dataclass
class Writable:
    required: int
    optional: str | None = None
    revision: int = 1
    generated: int = dataclasses.field(default_factory=lambda: 2)


def test_dump_omits_none_optional_and_materializes_defaults(tmp_path):
    path = tmp_path / "dump.h5"

    h5t.dump(Writable(required=3), path)

    with h5py.File(path) as file:
        assert dict(file.attrs) == {"required": 3, "revision": 1, "generated": 2}


def test_dumped_loaded_record_is_equivalent_not_presence_preserving(tmp_path):
    source = tmp_path / "source.h5"
    dumped = tmp_path / "dumped.h5"
    with h5py.File(source, "w") as file:
        file.attrs["required"] = 3

    original = h5t.load(Writable, source)
    h5t.dump(original, dumped)
    reloaded = h5t.load(Writable, dumped)

    assert reloaded == original
    with h5py.File(dumped) as file:
        assert "optional" not in file.attrs
        assert "revision" in file.attrs
        assert "generated" in file.attrs


def test_dump_rejects_none_or_unreadable_required_field_at_field_path(tmp_path):
    record = Writable(required=3)
    record.required = None  # type: ignore[assignment]
    try:
        h5t.dump(record, tmp_path / "none.h5")
    except h5t.ValidationError as exc:
        assert str(exc).startswith("/@required:")
    else:
        raise AssertionError("expected ValidationError")

    del record.required
    try:
        h5t.dump(record, tmp_path / "missing.h5")
    except h5t.ValidationError as exc:
        assert str(exc).startswith("/@required:")
    else:
        raise AssertionError("expected ValidationError")


def test_dump_serializes_group_and_dataset_attributes(tmp_path):
    config_type = Annotated[dict[str, int], h5t.Attr(converter=json.loads, serializer=json.dumps)]

    @h5t.dataset(data="data")
    @dataclasses.dataclass
    class Measurement:
        data: np.ndarray
        config: config_type

    @h5t.group()
    @dataclasses.dataclass
    class Result:
        sample: Measurement
        config: config_type

    path = tmp_path / "serialized.h5"
    h5t.dump(Result(Measurement(np.arange(2), {"count": 2}), {"count": 1}), path)

    with h5py.File(path) as file:
        assert json.loads(file.attrs["config"]) == {"count": 1}
        assert json.loads(file["sample"].attrs["config"]) == {"count": 2}
    loaded = h5t.load(Result, path)
    assert loaded.config == {"count": 1}
    assert loaded.sample.config == {"count": 2}


def test_dump_rejects_unwritable_converted_value_at_attribute_path(tmp_path):
    @h5t.group()
    @dataclasses.dataclass
    class Result:
        config: Annotated[dict[str, int], h5t.Attr(converter=json.loads)]

    with pytest.raises(h5t.ValidationError, match="define Attr\\(serializer=") as error:
        h5t.dump(Result({"count": 1}), tmp_path / "unwritable.h5")
    assert error.value.path == "/@config"


def test_dump_reports_serializer_failure_at_attribute_path(tmp_path):
    def fail(value):
        raise ValueError(f"cannot serialize {value}")

    @h5t.group()
    @dataclasses.dataclass
    class Result:
        count: Annotated[int, h5t.Attr(serializer=fail), h5t.Name("stored-count")]

    with pytest.raises(h5t.ConversionError, match="cannot serialize 3") as error:
        h5t.dump(Result(3), tmp_path / "failed.h5", root="/run")
    assert error.value.path == "/run@stored-count"


@pytest.mark.parametrize("lazy", [False, True])
def test_dump_rejects_wrong_dataset_record_payload_type(tmp_path, lazy):
    data_type = h5t.LazyArray if lazy else np.ndarray

    @h5t.dataset(data="data")
    @dataclasses.dataclass
    class Measurement:
        data: data_type

    @h5t.group()
    @dataclasses.dataclass
    class Result:
        sample: Measurement

    payload = np.arange(2) if lazy else [0, 1]
    path = tmp_path / "wrong-payload.h5"
    with pytest.raises(h5t.ValidationError, match="expected payload of type") as error:
        h5t.dump(Result(Measurement(payload)), path)
    assert error.value.path == "/sample"
    with h5py.File(path) as file:
        assert "sample" not in file


def test_dump_accepts_loaded_typed_dict_with_explicit_schema(tmp_path):
    @h5t.group()
    class Child(TypedDict):
        value: int

    @h5t.group()
    class Result(TypedDict):
        child: Child

    source = tmp_path / "source.h5"
    output = tmp_path / "copy.h5"
    with h5py.File(source, "w") as file:
        file.create_group("child").attrs["value"] = 3

    loaded = h5t.load(Result, source)
    h5t.dump(loaded, output, schema=Result)
    assert h5t.load(Result, output) == loaded == {"child": {"value": 3}}
