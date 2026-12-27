"""Finds the open-source EDA tools, which often live in an OSS CAD Suite that is not on PATH."""
from __future__ import annotations

import os
import shutil
from pathlib import Path


class MissingTool(Exception):
    pass


def compiler_env() -> dict:
    """Environment for building Verilator models. Their FST writer needs the LZ4 headers, which
    compilers do not look for in a Homebrew prefix."""
    env = dict(os.environ)
    for prefix in ("/opt/homebrew", "/usr/local"):
        if Path(prefix, "include", "lz4.h").is_file():
            for name, directory in (("CPATH", "include"), ("LIBRARY_PATH", "lib")):
                env[name] = os.pathsep.join(filter(None, [env.get(name), f"{prefix}/{directory}"]))
            break
    return env


def activate() -> None:
    """Put the OSS CAD Suite on PATH, after anything the user already has there."""
    for root in (os.environ.get("OSS_CAD_SUITE"), Path.home() / "oss-cad-suite", "/opt/oss-cad-suite"):
        if root and (Path(root) / "bin").is_dir():
            path = os.environ.get("PATH", "")
            if str(Path(root) / "bin") not in path.split(os.pathsep):
                os.environ["PATH"] = f"{path}{os.pathsep}{Path(root) / 'bin'}"
            return


def tool(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        activate()
        found = shutil.which(name)
    if found is None:
        raise MissingTool(f"{name} not found: put it on PATH or set OSS_CAD_SUITE to an OSS CAD Suite directory")
    return found
