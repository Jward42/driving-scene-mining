"""The side environments (envs/accel, envs/gen) must not drift from the main one."""

import tomllib
from pathlib import Path

import pytest

MAIN = Path("uv.lock")
ACCEL = Path("envs/accel")
GEN = Path("envs/gen")

#: What each side environment adds. A package that appears here by accident would be a
#: package whose version nobody chose.
ADDED_BY_GEN = {"accelerate", "diffusers", "dsm-gen", "opencv-python-headless"}
ADDED = {
    "dsm-accel",
    "flatbuffers",
    "ml-dtypes",
    "nvidia-curand",
    "onnx",
    "onnx-ir",
    "onnxruntime-gpu",
    "onnxscript",
    "tensorrt-cu13",
    "tensorrt-cu13-bindings",
    "tensorrt-cu13-libs",
}


def versions(lock: Path) -> dict[str, str]:
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    found: dict[str, str] = {}
    for package in packages:
        if "version" in package:
            # One name at two versions (for two platforms, say) would make "the version
            # of a package" ambiguous, and every comparison below with it.
            assert package["name"] not in found, f"{package['name']} is locked twice in {lock}"
            found[package["name"]] = package["version"]
    return found


def sources(lock: Path) -> dict[str, str]:
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    return {p["name"]: str(sorted(p.get("source", {}).items())) for p in packages}


@pytest.mark.parametrize("env", [ACCEL, GEN])
def test_shared_packages_have_the_same_version_in_both_locks(env: Path) -> None:
    main, side = versions(MAIN), versions(env / "uv.lock")
    shared = set(main) & set(side)
    assert {"torch", "torchvision", "open-clip-torch", "numpy", "pillow"} <= shared
    assert {name: (main[name], side[name]) for name in shared if main[name] != side[name]} == {}
    # The same version from another index would be another build of the package.
    main_from, side_from = sources(MAIN), sources(env / "uv.lock")
    moved = {name for name in shared - {"dsm"} if main_from[name] != side_from[name]}
    assert moved == set()


@pytest.mark.parametrize(("env", "added"), [(ACCEL, ADDED), (GEN, ADDED_BY_GEN)])
def test_a_side_environment_adds_only_the_named_packages(env: Path, added: set[str]) -> None:
    main, side = versions(MAIN), versions(env / "uv.lock")
    assert set(side) - set(main) == added


@pytest.mark.parametrize("env", [ACCEL, GEN])
def test_the_pins_are_those_of_the_main_lock(env: Path) -> None:
    project = tomllib.loads((env / "pyproject.toml").read_text(encoding="utf-8"))
    pins = set(project["tool"]["uv"]["constraint-dependencies"])
    expected = {f"{name}=={version}" for name, version in versions(MAIN).items() if name != "dsm"}
    assert pins == expected


def test_the_pin_script_agrees_and_refuses_a_package_locked_twice(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("pin_accel_env", "scripts/pin_accel_env.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text = (ACCEL / "pyproject.toml").read_text(encoding="utf-8")
    assert module.rewrite(text, module.constraints(MAIN)) == text
    twice = tmp_path / "uv.lock"
    twice.write_text(
        '[[package]]\nname = "a"\nversion = "1"\n\n[[package]]\nname = "a"\nversion = "2"\n'
    )
    with pytest.raises(SystemExit, match="more than once"):
        module.constraints(twice)
