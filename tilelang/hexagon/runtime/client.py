"""Builds a package's executable: the Session agent and its C client in one program.

``src/tl_templates/hexagon/host`` holds the client (``session_client.h``) and
the command-line tool ``tl_package``. This module generates the header with the
wire protocol's constants, which come from :mod:`.session`, and compiles the
client with the package's agent for the device's OS.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import build, fastrpc, sequence, session
from .device import DSP_LIBRARY_DIRS, DSP_LIBRARY_VARIABLES
from .env import HexagonSDK

WIRE_HEADER = "tl_session_wire.h"
CLIENT_SOURCES = {"android": ("session_client.c", "json.c"), "linux": ("session_client.c", "json.c", "glibc_compat.c")}
TOOL_SOURCE = "package_main.c"
_CXX = (".cc", ".cpp", ".cxx")


@dataclass(frozen=True)
class Executable:
    """A program to build into a package.

    ``sources`` are C and C++ files with a ``main`` that uses
    ``session_client.h``, compiled with ``include_dirs``. Without sources it is
    the command-line tool ``tl_package``. C is compiled as gnu11 and C++ as
    gnu++17, with the C++ runtime linked statically.
    """

    name: str = "tl_package"
    sources: Sequence[str | os.PathLike] = ()
    include_dirs: Sequence[str | os.PathLike] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", self.name):
            raise ValueError(f"{self.name!r} is not a file name for an executable")
        for field in ("sources", "include_dirs"):
            paths = getattr(self, field)
            if isinstance(paths, (str, bytes, os.PathLike)):
                raise ValueError(f"an executable's {field} must be a list of paths")
            object.__setattr__(self, field, tuple(os.path.abspath(os.fspath(path)) for path in paths))
        for path in self.sources:
            if not path.endswith((".c", *_CXX)) or not os.path.isfile(path):
                raise ValueError(f"{path} is not a C or C++ source file")
        for path in self.include_dirs:
            if not os.path.isdir(path):
                raise ValueError(f"{path} is not an include directory")
        for path in (*self.sources, *self.include_dirs):
            if re.search(r'[;"$\\]', path):
                raise ValueError(f"the build cannot take the characters in {path}")


def template_dir() -> str:
    """The directory of the client's sources."""
    from tilelang.env import TILELANG_TEMPLATE_PATH

    path = os.path.join(TILELANG_TEMPLATE_PATH or "", "tl_templates", "hexagon", "host")
    if not os.path.isfile(os.path.join(path, "session_client.h")):
        raise RuntimeError(f"tilelang's package client not found in {path}. Set TL_TEMPLATE_PATH to the directory containing tl_templates")
    return path


def gen_wire_header(iface: str, hlos: str, arch: str) -> str:
    """The constants the client shares with :mod:`.session` and :mod:`.package`."""
    from . import package

    page = session._SchedulePage
    strings = {
        "IFACE": iface,
        "HLOS": hlos,
        "ARCH": arch,
        "MANIFEST": package.MANIFEST,
        "SETUP": package.SETUP,
        "REQUESTS": package.REQUESTS,
        "LIBRARY_DIRS": ";".join(DSP_LIBRARY_DIRS[hlos]),
    }
    numbers = {
        "FORMAT": package.FORMAT,
        "MAX_PATH": package._MAX_PATH,
        "MAX_BUFFERS": session._MAX_BUFFERS,
        "PROCESSES_PER_DOMAIN": session._PROCESSES_PER_DOMAIN,
        "MAX_OPERATIONS": sequence.MAX_OPERATIONS,
        "CALL_TIMEOUT_MS": math.ceil(session.CALL_TIMEOUT * 1000),
        "EVENT_CAPACITY": page.CAPACITY,
        "EVENT_BYTES": page.RECORD_BYTES,
        "RECYCLE_IOVA": session._RECYCLE_IOVA,
        "DYNAMIC": session._DYNAMIC,
        "TURN_TIMEOUT": session._TURN_TIMEOUT,
        "STREAM_ERROR": session._STREAM_ERROR,
        "KERNEL_STATUS_BASE": fastrpc.KERNEL_STATUS_BASE,
        "AGENT_IN_USE": session.AGENT_IN_USE,
        "AGENT_UNUSABLE": session.AGENT_UNUSABLE,
        "OP_SEQUENCE": sequence.OP_SEQUENCE,
        "OP_BATCH": session._OP_BATCH,
        "MAX_BATCH_ITEMS": session._MAX_BATCH_ITEMS,
        "MAX_BATCH_BYTES": session._MAX_BATCH_BYTES,
    }
    for op in (
        *("RUN", "SHUTDOWN", "ALLOC", "FREE", "WRITE", "READ", "LOAD", "TIMING", "PIPELINE", "WORKER_CAPACITY", "STREAM", "STAGES"),
        *("PROCESS_CAPACITY", "EDGES", "IOVA_STREAM", "FREE_STREAM", "CLOSE_STREAM", "CANCEL", "FILL", "INSPECT", "DMA_ALLOC"),
    ):
        numbers[f"OP_{op}"] = getattr(session, f"_OP_{op}")
    lines = [f"#define TL_WIRE_{name} {json.dumps(value)}" for name, value in strings.items()]
    lines += [f"#define TL_WIRE_{name} {value}" for name, value in numbers.items()]
    # Initializers of arrays.
    variables = ", ".join(json.dumps(name) for name in DSP_LIBRARY_VARIABLES[hlos])
    statuses = ", ".join(f"{{{status}, {json.dumps(text)}}}" for status, text in fastrpc.KERNEL_STATUS.items())
    lines += [f"#define TL_WIRE_LIBRARY_VARIABLES {variables}", f"#define TL_WIRE_KERNEL_STATUS {statuses}"]
    guard = "TL_SESSION_WIRE_H_"
    return "\n".join(
        ["// Generated by tilelang.hexagon.runtime.client.", f"#ifndef {guard}", f"#define {guard}", *lines, f"#endif  // {guard}", ""]
    )


def _sources(executable: Executable, hlos: str) -> list[str]:
    host = template_dir()
    client = [os.path.join(host, name) for name in CLIENT_SOURCES[hlos]]
    return client + list(executable.sources or (os.path.join(host, TOOL_SOURCE),))


def _gen_cmake(iface: str, executable: Executable) -> str:
    """The Android build, by the SDK's rules for the agent (fastrpc.gen_cmake)."""
    target = f"{iface}_client"
    sources = "\n    ".join(f'"{path}"' for path in _sources(executable, "android"))
    includes = "\n    ".join(f'"{path}"' for path in (template_dir(), *executable.include_dirs))
    return f"""cmake_minimum_required(VERSION 3.14.3)
project({target} C CXX)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
include(${{HEXAGON_SDK_ROOT}}/build/cmake/hexagon_fun.cmake)
# The SDK configures the NDK without a C++ library.
string(REPLACE "-nostdinc++" "" CMAKE_CXX_FLAGS "${{CMAKE_CXX_FLAGS}}")
string(REPLACE "-nostdlib++" "" CMAKE_EXE_LINKER_FLAGS "${{CMAKE_EXE_LINKER_FLAGS}}")
include_directories(
    ${{CMAKE_CURRENT_SOURCE_DIR}}
    ${{CMAKE_CURRENT_BINARY_DIR}}
    ${{HEXAGON_SDK_ROOT}}/incs/
    ${{HEXAGON_SDK_ROOT}}/incs/stddef/
    ${{HEXAGON_SDK_ROOT}}/utils/examples/
)
add_executable({target}
    ${{CMAKE_CURRENT_BINARY_DIR}}/{iface}_stub.c
    ${{HEXAGON_SDK_ROOT}}/utils/examples/dsp_capabilities_utils.c
    ${{CMAKE_CURRENT_SOURCE_DIR}}/{iface}_agent.c
    {sources}
)
target_include_directories({target} PRIVATE
    {includes}
)
set_source_files_properties(${{CMAKE_CURRENT_SOURCE_DIR}}/{iface}_agent.c PROPERTIES COMPILE_DEFINITIONS TL_AGENT_EMBEDDED)
build_idl({iface}.idl {target})
set_common_compile_and_link_options({target})
# The SDK adds -Werror, which is not for the sources of others.
target_compile_options({target} PRIVATE -O2 -Wno-error)
target_link_options({target} PRIVATE -static-libstdc++)
target_link_libraries({target} log dl m)
choose_dsprpc(${{DSP_TYPE}} dsprpc)
link_custom_library({target} ${{dsprpc}})
"""


def build_executable(
    executable: Executable, agent_project: str, workdir: str, iface: str, *, sdk: HexagonSDK, arch: str, hlos: str, verbose: bool = False
) -> str:
    """Build ``executable`` for the skel project ``agent_project`` in the new
    directory ``workdir``. Returns the program's path, in the build cache or
    in ``workdir``."""
    os.makedirs(workdir)
    for suffix in ("_agent.c", ".idl"):
        shutil.copyfile(os.path.join(agent_project, iface + suffix), os.path.join(workdir, iface + suffix))
    Path(workdir, WIRE_HEADER).write_text(gen_wire_header(iface, hlos, arch))
    # Also describes a Linux build in the cache key.
    Path(workdir, "CMakeLists.txt").write_text(_gen_cmake(iface, executable))
    name = f"{iface}_client"
    return build.build_cached_executable(
        workdir, name, _sources(executable, hlos), lambda: _build(executable, workdir, iface, sdk, hlos, verbose), sdk, hlos, verbose
    )


def _build(executable: Executable, workdir: str, iface: str, sdk: HexagonSDK, hlos: str, verbose: bool) -> str:
    if hlos == "linux":
        from .linux_build import build_linux_client

        includes = [workdir, template_dir(), *executable.include_dirs]
        return build_linux_client(workdir, iface, _sources(executable, hlos), includes, sdk, sdk.environ, verbose)
    build._run([sdk.build_cmake, "android"], cwd=workdir, env=sdk.environ, verbose=verbose)
    path = build._find_one([os.path.join(workdir, "android_*_aarch64", "**", f"{iface}_client")])
    if not path:
        raise build.HexagonBuildError(f"{iface}_client not found after build in {workdir}")
    check_android_executable(path, sdk)
    return path


# What the platform gives a program outside an app, and the vendor's FastRPC.
_ANDROID_LIBRARIES = {"libc.so", "libm.so", "libdl.so", "liblog.so", "libcdsprpc.so"}


def check_android_executable(path: str, sdk: HexagonSDK) -> None:
    """Reject a program the phone cannot load."""
    from .linux_build import _check

    (readelf,) = Path(sdk.ndk_root).glob("toolchains/llvm/prebuilt/*/bin/llvm-readelf")
    output = _check([str(readelf), "-h", "-l", "-d", path], cwd=os.path.dirname(path), env=sdk.environ, verbose=False)
    if "AArch64" not in output or "/system/bin/linker64" not in output:
        raise RuntimeError(f"Expected an ARM64 Android executable: {path}")
    foreign = set(re.findall(r"\(NEEDED\).*\[(.*?)\]", output)) - _ANDROID_LIBRARIES
    if foreign:
        raise RuntimeError(f"{path} needs libraries that the device may lack: {sorted(foreign)}")
