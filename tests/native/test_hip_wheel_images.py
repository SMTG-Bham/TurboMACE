"""Check every device image in a linked wheel, without a ROCm dependency on the CPU jobs."""
import hashlib
import json
import struct
import zipfile

import pytest

from build_tools import inspect_hip_wheel as audit


def bundle(*targets):
    items = [("host-x86_64-unknown-linux--", b"")]
    items.extend((audit.HIP + arch, arch.encode()) for arch in targets)
    directory = audit.MAGIC + struct.pack("<Q", len(items))
    size = len(directory) + sum(24 + len(label) for label, _ in items)
    payload = b""
    for label, image in items:
        directory += struct.pack("<QQQ", size + len(payload), len(image), len(label)) + label.encode()
        payload += image
    return directory + payload


DUAL = bundle("gfx90a", "gfx1100")
TARGETS = ["gfx1100", "gfx90a"]
HOST = """ (NEEDED)   Shared library: [libc.so.6]
    Name: GLIBC_2.38  Flags: none
    Name: GLIBC_2.9  Flags: none
    Name: GLIBCXX_3.4.32  Flags: none"""
DEVICE = HOST + """
    (NEEDED)   Shared library: [libamdhip64.so.6]
    (NEEDED)   Shared library: [libhipblas.so.2]"""


def llvm(tool, data, *args):
    if tool.name == "llvm-readelf":
        return (HOST if data == b"cpu" else DEVICE).encode()
    if tool.name == "llvm-objcopy":
        assert ".hip_fatbin=-" in args
        return data
    assert tool.name == "llvm-readobj"
    return b"Type: SharedObject EM_AMDGPU AMDGPU_HSA EF_AMDGPU_MACH_AMDGCN_" + data.upper()


@pytest.fixture
def fake_tools(monkeypatch):
    monkeypatch.setattr(audit, "llvm", llvm)


def test_llvm_passes_binary_data_and_reports_failure(monkeypatch):
    def run(argv, *, input, capture_output, timeout):
        assert argv == ["llvm-readobj", "--file-headers", "-"]
        assert capture_output and timeout > 0
        return audit.subprocess.CompletedProcess(argv, int(input == b"bad"), input, b"unreadable ELF")

    monkeypatch.setattr(audit.subprocess, "run", run)
    assert audit.llvm("llvm-readobj", b"\xff", "--file-headers", "-") == b"\xff"
    with pytest.raises(ValueError, match="unreadable ELF"):
        audit.llvm("llvm-readobj", b"bad", "--file-headers", "-")


def test_multiple_linked_objects(tmp_path, fake_tools):
    wheel = tmp_path / "audit.whl"
    output = tmp_path / "result.json"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("turbomace/_core.test.so", b"cpu")
        z.writestr("turbomace/_hip.test.so", DUAL + bytes(25) + bundle(*TARGETS) + bytes(3))
        z.writestr("turbomace/libturbomace_lammps.so", b"cpu")
        z.writestr("turbomace/libturbomace_lammps_hip.so", DUAL)
    args = [str(wheel), "--targets", *TARGETS, "--system-libraries", "--output", str(output)]
    audit.main(args)
    report = json.loads(output.read_text())
    assert report["sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert report["targets"] == sorted(TARGETS)
    assert report["system_libraries_checked"] is True
    libs = report["libraries"]
    assert libs["turbomace/_core.test.so"]["required_versions"] == {"GLIBC": "2.38", "GLIBCXX": "3.4.32"}
    images = libs["turbomace/_hip.test.so"]["bundles"]
    assert [i["offset"] for i in images] == [0, len(DUAL) + 25]
    assert images[0]["image_sha256"] == images[1]["image_sha256"]
    assert images[0]["image_sha256"]["gfx90a"] == hashlib.sha256(b"gfx90a").hexdigest()
    assert len(libs["turbomace/libturbomace_lammps_hip.so"]["bundles"]) == 1
    with pytest.raises(SystemExit):
        audit.main(args)
    for targets in (["gfx942"], ["gfx90a", "gfx90a"], ["native"]):
        with pytest.raises(SystemExit):
            audit.main([str(wheel), "--targets", *targets, "--output", str(tmp_path / "other.json")])
        assert not (tmp_path / "other.json").exists()


@pytest.mark.parametrize("later,reason", [
    (bundle("gfx90a"), "expected"),
    (bundle("gfx90a", "gfx1100", "gfx942"), "expected"),
    (bundle("gfx1100", "gfx1100"), "duplicate"),
    (bundle(), "missing HIP"),
    (DUAL[:35], "truncated"),
    (DUAL[:-1], "invalid extent"),
    (DUAL.replace(b"gfx90agfx1100", b"gfx942gfx1100"), "device ELF"),
    (DUAL.replace(b"hipv4", b"other", 1), "unexpected image"),
    (b"CCOB", "uncompressed"),
])
def test_bad_later_object_fails_the_whole_wheel(later, reason, tmp_path, fake_tools):
    with pytest.raises(ValueError, match=reason):
        audit.inspect_images(DUAL + bytes(4) + later, TARGETS, tmp_path)


def test_cannot_reuse_one_image_or_read_from_the_directory(tmp_path):
    entry = DUAL.index((audit.HIP + "gfx1100").encode()) - 24
    for offset in [1, len(DUAL) - 13]:
        corrupt = DUAL[:entry] + struct.pack("<Q", offset) + DUAL[entry + 8:]
        with pytest.raises(ValueError, match="invalid extent"):
            audit.inspect_images(corrupt, TARGETS, tmp_path)
    with pytest.raises(ValueError, match="empty"):
        audit.inspect_images(b"", TARGETS, tmp_path)


def test_missing_wheel_members_fail_before_inspection(tmp_path):
    wheel = tmp_path / "bad.whl"
    with zipfile.ZipFile(wheel, "w"):
        pass
    with pytest.raises(ValueError, match="expected one"):
        audit.inspect(wheel, TARGETS, tmp_path)


@pytest.mark.parametrize("listing,gpu", [(DEVICE, False), (HOST, True), (HOST + " .hip_fatbin", False), ("", False)])
def test_host_and_device_libraries_are_separate(listing, gpu):
    with pytest.raises(ValueError):
        audit.dependencies(listing, gpu)


@pytest.mark.parametrize("listing,gpu", [(DEVICE, True), (HOST, False)])
@pytest.mark.parametrize("tag", ["RPATH", "RUNPATH"])
def test_system_library_check_rejects_embedded_paths(listing, gpu, tag):
    path = f"({tag})      Library {tag.lower()}: [/build/rocm/lib]"
    listing += "\n   " + path
    assert audit.dependencies(listing, gpu)["runtime_paths"] == [path]
    with pytest.raises(ValueError, match="embedded runtime search path.*rocm"):
        audit.dependencies(listing, gpu, system_libraries=True)


@pytest.mark.parametrize("name", ["/build/openblas/libopenblas.so.0", "../lib/libopenblas.so.0"])
def test_system_library_check_rejects_paths_in_needed_entries(name):
    listing = HOST + f"\n(NEEDED)  Shared library: [{name}]"
    assert name in audit.dependencies(listing, False)["needed"]
    with pytest.raises(ValueError, match="bare dependency names"):
        audit.dependencies(listing, False, system_libraries=True)


@pytest.mark.parametrize("change", ["last_byte", "append", "missing", "python", "extra", "split"])
def test_install_matches_selected_wheel(tmp_path, monkeypatch, change):
    """The same version and target list can refer to different builds."""
    from types import SimpleNamespace
    from build_tools import check_hip_wheel as check

    path = tmp_path / "selected.whl"
    files = {"turbomace/__init__.py": b"# python", "turbomace/_hip.test.so": b"x" * (1024 * 1024) + b"a",
             "turbomace_doctor/__init__.py": b"# doctor", "turbomace_doctor/info.py": b"# info"}
    with zipfile.ZipFile(path, "w") as wheel:
        for name, data in files.items():
            wheel.writestr(name, data)
            dest = tmp_path / name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(data)
    specs = {name: SimpleNamespace(submodule_search_locations=[str(tmp_path / name)])
             for name in ("turbomace", "turbomace_doctor")}
    monkeypatch.setattr(check.importlib.util, "find_spec", specs.get)
    monkeypatch.setattr(check.sys, "prefix", str(tmp_path))
    check.check_installation(path)

    core = tmp_path / "turbomace/_hip.test.so"
    if change == "last_byte":
        core.write_bytes(core.read_bytes()[:-1] + b"b")
    elif change == "append":
        core.write_bytes(core.read_bytes() + b"b")
    elif change == "missing":
        core.unlink()
    elif change == "python":
        (tmp_path / "turbomace_doctor/info.py").write_bytes(b"# stale")
    elif change == "extra":
        (core.parent / "_core_v3.test.so").write_bytes(b"unused")
    else:
        specs["turbomace"].submodule_search_locations.append("other")
    with pytest.raises(RuntimeError, match="differs from wheel|wheel mismatch|one installed"):
        check.check_installation(path)
