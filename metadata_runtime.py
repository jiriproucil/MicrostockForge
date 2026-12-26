"""Provision the standalone ExifTool program independently of the Python AI runtime."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

VERSION = "13.65"
WINDOWS = os.name == "nt"
TOOLS = Path(__file__).resolve().parent / ".metadata-tools"
INSTALL = TOOLS / VERSION
ARCHIVE, SHA256, ENTRY = (
    ("https://registry.npmjs.org/exiftool-vendored.exe/-/exiftool-vendored.exe-13.65.0.tgz",
     "f89f8aca0326f65d5bda255f476a424cdd108a560e558b641ecb18b47203a12e", "package/bin/exiftool.exe")
    if WINDOWS else
    ("https://cpan.metacpan.org/authors/id/E/EX/EXIFTOOL/Image-ExifTool-13.65.tar.gz",
     "bf3b7b3ab7da81a22245f53b77929cddcb1c5d22aeb9d77bb55905e265338b01", "Image-ExifTool-13.65/exiftool")
)


def tool_command():
    executable = INSTALL / ENTRY
    if executable.is_file():
        if WINDOWS:
            return [str(executable)]
        perl = shutil.which("perl")
        if perl:
            return [perl, str(executable)]
        raise RuntimeError("ExifTool requires Perl. / Pro ExifTool nainstalujte Perl.")
    raise RuntimeError("ExifTool is missing. Run the Start launcher. / Chybí ExifTool. Spusťte aplikaci přes Start.")


def ensure_tool():
    try:
        command = tool_command()
    except RuntimeError:
        if not WINDOWS and not shutil.which("perl"):
            raise
        TOOLS.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TOOLS) as temp:
            archive = Path(temp) / "download.tgz"
            with urllib.request.urlopen(ARCHIVE, timeout=60) as response, archive.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
                raise RuntimeError("ExifTool download checksum mismatch.")
            payload = Path(temp) / "runtime"
            with tarfile.open(archive, "r:gz") as bundle:
                for member in bundle:
                    target = (payload / member.name).resolve()
                    if not target.is_relative_to(payload.resolve()):
                        raise RuntimeError("Unexpected ExifTool archive path.")
                    if member.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with bundle.extractfile(member) as source, target.open("wb") as out:
                            shutil.copyfileobj(source, out)
            if not (payload / ENTRY).is_file():
                raise RuntimeError("Incomplete ExifTool archive.")
            try:
                payload.rename(INSTALL)
            except OSError:
                if not (INSTALL / ENTRY).is_file():
                    raise
        command = tool_command()
    subprocess.run([*command, "-config", "", "-ver"], check=True, timeout=30,
                   stdout=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


if __name__ == "__main__":
    # Upgrade only the small image dependencies in an existing v3 environment.
    # A missing ML runtime remains the responsibility of install_dependencies.py.
    import sys
    from importlib.metadata import PackageNotFoundError, version
    try:
        decoder = version("pi-heif")
    except PackageNotFoundError:
        decoder = None
    if decoder != "1.4.0":
        subprocess.run([sys.executable, "-m", "pip", "install", "pi-heif==1.4.0"], check=True)
    ensure_tool()
