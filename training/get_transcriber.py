"""Download public binary wheels only and verify against PyPI over system TLS."""

import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

WH = Path(__file__).resolve().parent / "local/wheels"
VERSIONS = {
    "basic-pitch": "0.4.0",
    "onnxruntime": "1.23.2",
    "flatbuffers": "25.9.23",
    "protobuf": "6.33.2",
    "coloredlogs": "15.0.1",
    "humanfriendly": "10.0",
}


def get(url):
    if urlparse(url).scheme != "https" or urlparse(url).netloc not in (
        "pypi.org",
        "files.pythonhosted.org",
    ):
        raise ValueError("not from PyPI")
    return subprocess.check_output(
        [
            "/usr/bin/curl",
            "--fail",
            "--silent",
            "--show-error",
            "--retry",
            "2",
            "--connect-timeout",
            "10",
            "--max-time",
            "120",
            url,
        ]
    )


def fetch():
    WH.mkdir(exist_ok=True, parents=True)
    tags = set(sys_tags())
    for name, ver in VERSIONS.items():
        index = WH / ("pypi-" + name + ".json")
        if not index.exists():
            index.write_bytes(get(f"https://pypi.org/pypi/{name}/{ver}/json"))
        info = json.loads(index.read_bytes())
        for meta in info["urls"]:
            filename = meta["filename"]
            if (
                meta["packagetype"] != "bdist_wheel"
                or meta["yanked"]
                or Path(filename).name != filename
            ):
                continue
            p, v, b, compat = parse_wheel_filename(filename)
            if p != canonicalize_name(name) or v != Version(ver) or not tags.intersection(compat):
                continue
            dest = WH / filename
            raw = dest.read_bytes() if dest.exists() else get(meta["url"])
            digest = hashlib.sha256(raw).hexdigest()
            if digest != meta["digests"]["sha256"]:
                raise ValueError("digest mismatch")
            dest.write_bytes(raw)
            print(filename, digest, flush=True)
            break
        else:
            raise ValueError("no wheel for " + name)


if __name__ == "__main__":
    fetch()
