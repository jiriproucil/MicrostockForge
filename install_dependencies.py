"""First-run dependency installer for MicrostockForge v3.

Run this script only from the private virtual environment created by Start.bat
or Start.command or Start.sh. Model weights are intentionally downloaded later, when the
user selects a model for the first time.
"""

from __future__ import annotations

import importlib
import hashlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from metadata_runtime import ensure_tool


APP_DIR = Path(__file__).resolve().parent
READY_MARKER = APP_DIR / "venv" / ".microstockforge-3-runtime-ready"
REQUIREMENTS = APP_DIR / "requirements.txt"
MIN_PYTHON = (3, 10)
MAX_PYTHON = (3, 13)


def runtime_signature() -> str:
    """Rebuild after venv creation, interpreter changes or a new dependency list."""
    config = READY_MARKER.parent / "pyvenv.cfg"
    return "\n".join((str(Path(sys.prefix).resolve()), platform.python_version(),
                      str(config.stat().st_mtime_ns), hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()))


def runtime_ready() -> bool:
    try:
        return (Path(sys.prefix).resolve() == READY_MARKER.parent.resolve()
                and READY_MARKER.read_text(encoding="utf-8") == runtime_signature())
    except (OSError, UnicodeError):
        return False


def can_adopt_existing_runtime() -> bool:
    """Migrate the old app-wide marker only after checking this venv's packages."""
    if READY_MARKER.exists() or not (APP_DIR / READY_MARKER.name).is_file():
        return False
    try:
        from importlib.metadata import version
        from packaging.requirements import Requirement
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
            line = line.partition("#")[0].strip()
            if not line:
                continue
            package = Requirement(line)
            if package.marker and not package.marker.evaluate():
                continue
            if not package.specifier.contains(version(package.name), prereleases=True):
                return False
        return True
    except (ImportError, OSError, ValueError):
        return False


def run_pip(*arguments: str) -> None:
    command = [sys.executable, "-m", "pip", *arguments]
    print("\n>", " ".join(command))
    subprocess.run(command, cwd=APP_DIR, check=True)


def has_nvidia_gpu() -> bool:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return False
    return subprocess.run(
        [executable, "--query-gpu=name", "--format=csv,noheader"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def install_pytorch() -> None:
    system = platform.system()
    if system in {"Windows", "Linux"} and has_nvidia_gpu():
        print("NVIDIA GPU detected. Installing the CUDA 12.8 PyTorch build...")
        try:
            run_pip(
                "install", "--upgrade", "torch", "torchvision",
                "--index-url", "https://download.pytorch.org/whl/cu128",
            )
            return
        except subprocess.CalledProcessError:
            print("CUDA wheel installation failed; trying the standard PyPI build.")
    elif system == "Linux":
        print("No usable NVIDIA driver detected. Installing CPU-only PyTorch...")
        run_pip(
            "install", "--upgrade", "torch", "torchvision",
            "--index-url", "https://download.pytorch.org/whl/cpu",
        )
        return
    else:
        print("Installing the standard PyTorch build (Apple MPS or CPU)...")
    run_pip("install", "--upgrade", "torch", "torchvision")


def verify_runtime() -> str:
    # Ensure setuptools provides distutils for Python 3.12+
    try:
        import setuptools
    except Exception:
        pass
    # BasicSR still imports torchvision's former functional_tensor module.
    # Newer torchvision exposes the same functions from functional.
    try:
        from torchvision.transforms import functional

        sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
    except Exception:
        pass
    required_imports = {
        "Tk GUI (Linux: install python3-tk)": "tkinter",
        "customtkinter": "customtkinter",
        "numpy": "numpy",
        "torch": "torch",
        "torchvision": "torchvision",
        "Pillow": "PIL",
        "HEIF decoder": "pi_heif",
        "Real-ESRGAN": "realesrgan",
        "BasicSR": "basicsr",
        "GFPGAN": "gfpgan",
        "requests": "requests",
        "Diffusers": "diffusers",
        "Transformers": "transformers",
        "Accelerate": "accelerate",
    }
    failures = []
    for label, module_name in required_imports.items():
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # importing ML libraries can raise non-ImportError failures
            failures.append(f"{label}: {exc}")
    if failures:
        raise RuntimeError("Dependency check failed:\n  - " + "\n  - ".join(failures))

    import torch

    if torch.cuda.is_available():
        return f"CUDA — {torch.cuda.get_device_name(0)}"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "MPS — Apple GPU"
    return "CPU — compatible but slow for AI generation"


def main() -> int:
    if "--ensure" in sys.argv and runtime_ready():
        return 0
    print("MicrostockForge v3 — first-run setup")
    if sys.version_info < MIN_PYTHON or sys.version_info >= MAX_PYTHON:
        print(
            "ERROR: Python 3.10, 3.11 or 3.12 is required. "
            f"Detected {platform.python_version()}."
        )
        return 2
    if not REQUIREMENTS.exists():
        print(f"ERROR: Missing dependency list: {REQUIREMENTS.name}")
        return 2
    if "--ensure" in sys.argv and can_adopt_existing_runtime():
        try:
            verify_runtime()
            READY_MARKER.write_text(runtime_signature(), encoding="utf-8")
            return 0
        except (OSError, RuntimeError):
            pass
    try:
        READY_MARKER.unlink(missing_ok=True)
        signature = runtime_signature()
        run_pip("install", "--upgrade", "pip", "setuptools", "wheel")
        install_pytorch()
        run_pip("install", "-r", str(REQUIREMENTS))
        ensure_tool()
        backend = verify_runtime()
        READY_MARKER.write_text(signature, encoding="utf-8")
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        READY_MARKER.unlink(missing_ok=True)
        print(f"\nSETUP FAILED: {exc}")
        print("Check your internet connection, free disk space and NVIDIA driver, then run Start again.")
        return 1

    print(f"\nSetup complete. Selected hardware: {backend}")
    print("Model files will be downloaded only when each model is used for the first time.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

