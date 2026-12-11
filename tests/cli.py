import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def gguf_string(text):
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def container(weights, metadata):
    # Build the header by hand to keep the reader test independent of GGML's writer.
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(weights), len(metadata)) + b"".join(metadata)
    payload = b""
    for name, dimensions, dtype, data in weights:
        header += (
            gguf_string(name)
            + struct.pack("<I", len(dimensions))
            + struct.pack("<" + "Q" * len(dimensions), *dimensions)
            + struct.pack("<IQ", dtype, len(payload))
        )
        payload += data + bytes(-len(data) % 32)
    return header + bytes(-len(header) % 32) + payload


def fixture():
    weights = [
        ("dense", (4, 2), 0, struct.pack("<8f", -1, 0, 1, 2, 0, 1, 2, 3)),
        ("fp16", (4,), 1, struct.pack("<4e", 0, 1, -2, math.nan)),
        ("bf16", (4,), 30, struct.pack("<4H", 0x8000, 0x3F80, 0xFF80, 0x7F80)),
        ("large", (32771,), 0, bytes(4 * 32770) + struct.pack("<f", 1.0)),
        ("all_nan", (2,), 0, struct.pack("<2f", math.nan, math.nan)),
    ]
    text = 'fixture "CPU"\nfrançais'
    metadata = [
        gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string(text),
        gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
        + gguf_string("a") + gguf_string("b"),
    ]
    return container(weights, metadata), text


def test_candidates(directory, run):
    weights = [
        ("matrix", (32, 2), 0, struct.pack("<64f", *[n / 13 for n in range(64)])),
        ("other", (1,), 0, struct.pack("<f", 1)),
    ]
    metadata = [gguf_string("general.type") + struct.pack("<I", 8) + gguf_string("imatrix")]
    model = directory / "model.gguf"
    imatrix = directory / "imatrix.gguf"
    model.write_bytes(container(weights, []))
    energies = ("matrix.in_sum2", (32,), 0, struct.pack("<32f", *[8] * 32))
    imatrix.write_bytes(container([energies, ("matrix.counts", (1,), 0, struct.pack("<f", 8))], metadata))
    result, = run("candidates", model, imatrix)
    assert result["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert result["imatrix_sha256"] == hashlib.sha256(imatrix.read_bytes()).hexdigest()
    profiled, missing = result["tensors"]
    assert profiled["observations"] == 8
    assert {q["type"] for q in profiled["candidates"]} == {"q4_0", "iq4_nl", "q4_1", "q5_0", "q5_1", "q8_0"}
    for option in profiled["candidates"]:
        assert option["relative_activation_l2"] == option["relative_l2"]
    assert missing["observations"] == 0 and not missing["candidates"]
    imatrix.write_bytes(container([energies, ("matrix.counts", (1,), 0, struct.pack("<f", 0))], metadata))
    run("candidates", model, imatrix, expected=1)
    short_energy = ("matrix.in_sum2", (31,), 0, struct.pack("<31f", *[8] * 31))
    count = ("matrix.counts", (1,), 0, struct.pack("<f", 8))
    imatrix.write_bytes(container([short_energy, count], metadata))
    run("candidates", model, imatrix, expected=1)
    run("candidates", model, model, expected=1)


def main():
    executable = sys.argv[1]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "fixture.gguf"
        content, architecture = fixture()
        path.write_bytes(content)

        def run(*args, expected=0):
            result = subprocess.run(
                [executable, *map(str, args)], capture_output=True, text=True, check=False
            )
            assert result.returncode == expected, (args, result.stderr, result.returncode)
            return [json.loads(line) for line in result.stdout.splitlines()]

        info, = run("inspect", path)
        assert info["version"] == 3 and info["file_bytes"] == len(content)
        assert info["metadata"][0]["value"] == architecture
        assert info["metadata"][1]["value"]["count"] == 2
        assert info["tensors"][0]["shape"] == [4, 2]
        assert info["tensors"][0]["offset"] == info["data_offset"]
        valid, = run("validate", path)
        assert valid == {"structural_validation": True, "tensors": 5}

        header, dense, fp16, bf16, large, all_nan, complete = run("profile", path)
        assert header["sha256"] == hashlib.sha256(content).hexdigest()
        assert header["tensor_count"] == 5 and header["record"] == "header"
        assert complete == {"record": "complete", "tensor_count": 5}
        assert dense["weights"]["zeros"] == 2
        assert dense["weights"]["mean"] == 1
        assert abs(dense["weights"]["population_variance"] - 1.5) < 1e-14
        assert dense["stored_exponents"][127] == 3
        assert fp16["weights"]["nan"] == 1
        assert fp16["stored_exponents"][31] == 1
        assert bf16["weights"]["positive_infinity"] == bf16["weights"]["negative_infinity"] == 1
        assert bf16["stored_exponents"][255] == 2
        assert large["weights"]["zeros"] == 32770 and large["weights"]["outliers"] == 1
        assert all_nan["weights"]["mean"] is None and all_nan["weights"]["finite"] == 0
        selected = run("profile", path, "dense")
        assert selected[1] == dense and selected[0]["tensor_count"] == 1
        assert selected[0]["file_tensor_count"] == 5

        probe, = run("probe", path, "dense", 2)
        assert probe["max_abs_error"] < 1e-6
        hardware, = run("hardware")
        assert isinstance(hardware["avx2"], bool)
        assert not hardware["avx_vnni"] or hardware["avx"]
        run("probe", path, "dense", 0, expected=1)
        run("probe", path, "dense", 999999, expected=1)
        run("probe", path, "missing", expected=1)
        run("profile", path, "missing", expected=1)
        run("score", path, "dense", expected=1)
        path.write_bytes(content[: info["tensors"][-1]["offset"] + 4])
        run("validate", path, expected=1)
        path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
        empty, = run("validate", path)
        assert empty == {"structural_validation": True, "tensors": 0}
        header_only, end = run("profile", path)
        assert header_only["tensor_count"] == end["tensor_count"] == 0
        path.write_bytes(b"bad")
        run("inspect", path, expected=1)
        test_candidates(Path(directory), run)


if __name__ == "__main__":
    main()
