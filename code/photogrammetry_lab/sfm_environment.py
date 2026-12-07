"""Inspect the computing environment and run isolated stage 08 backend probes."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

OPENMVS_EXECUTABLES = ("InterfaceCOLMAP", "DensifyPointCloud")
INTERFACE_OPTIONS = (
    "--input-file",
    "--output-file",
    "--image-folder",
    "--binary",
    "--normalize",
)
GIB = 1024**3
PROBE = Path(__file__).resolve().with_name("pycolmap_probe.py")


@dataclass(frozen=True)
class CondaSettings:
    """Names of the separate Conda environments and optional executable override."""

    main: str = "photogrammetry"
    colmap: str = "colmap-test"
    openmvs: str = "openmvs-test"
    executable: str | None = None

    def resolve(self) -> str | None:
        """Prefer the explicit executable, then CONDA_EXE, then PATH."""
        if self.executable is not None:
            return shutil.which(str(Path(self.executable).expanduser()))
        return shutil.which(os.environ.get("CONDA_EXE") or "conda") or shutil.which(
            "conda"
        )


@dataclass(frozen=True)
class CommandResult:
    """Captured output and status for a local command."""

    args: tuple[str, ...]
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def unavailable(self) -> bool:
        return self.error in {
            "Conda executable not found",
            "Executable not found",
        } or any(
            marker in self.stderr
            for marker in (
                "EnvironmentLocationNotFound",
                "EnvironmentNameNotFound",
                "Could not find conda environment",
                "command not found",
            )
        )

    def diagnostic(self, *, include_stdout: bool = False) -> dict[str, Any]:
        """Return command metadata without capturing the process environment."""
        record = {
            "args": list(self.args),
            "returncode": self.returncode,
            "stderr": self.stderr,
            "error": self.error,
        }
        if include_stdout:
            record["stdout"] = self.stdout
        return record

    def json_output(self) -> Any:
        """Read structured output from a successful command, if available."""
        if self.ok:
            try:
                return json.loads(self.stdout)
            except json.JSONDecodeError:
                pass
        return None


def _safe_output(output: str) -> str:
    # Conda can attach a dump of its environment to an internal error report.
    return re.split(r"(?m)^[^\n]*>{10,}\s*ERROR REPORT", output, maxsplit=1)[0]


def run_command(
    args: list[str], *, cwd: Path | None = None, timeout: int = 30
) -> CommandResult:
    """Run an argument list with a timeout, capturing failures and exit codes."""
    try:
        result = subprocess.run(
            args,
            cwd=cwd,
            timeout=timeout,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "LC_ALL": "C", "CONDA_REPORT_ERRORS": "false"},
            check=False,
        )
    except FileNotFoundError:
        return CommandResult(tuple(args), error="Executable not found")
    except subprocess.TimeoutExpired as error:
        return CommandResult(tuple(args), error=f"Timed out after {error.timeout} s")
    except OSError as error:
        return CommandResult(tuple(args), error=str(error))
    return CommandResult(
        tuple(args),
        result.returncode,
        _safe_output(result.stdout),
        _safe_output(result.stderr),
    )


def conda_command(
    settings: CondaSettings,
    args: list[str],
    *,
    environment: str | None = None,
    cwd: Path | None = None,
    timeout: int = 30,
) -> CommandResult:
    """Run Conda itself or a command with the requested activation."""
    executable = settings.resolve()
    args = ["run", "-n", environment, *args] if environment is not None else args
    if not executable:
        return CommandResult(("conda", *args), error="Conda executable not found")
    return run_command([executable, *args], cwd=cwd, timeout=timeout)


def software_versions(*packages: str) -> dict[str, str | None]:
    """Get Python and the versions of packages in the current kernel."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _memory_gib() -> dict[str, float]:
    """Return Linux memory and swap counters, if exposed by the operating system."""
    try:
        meminfo = Path("/proc/meminfo").read_text().splitlines()
    except OSError:
        return {}
    counters = {}
    for line in meminfo:
        key, _, values = line.partition(":")
        fields = values.split()
        if (
            key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
            and len(fields) == 2
        ):
            if fields[0].isdigit() and fields[1] == "kB":
                counters[key] = int(fields[0]) * 1024 / GIB
    return counters


def hardware_inventory(workspace: Path) -> tuple[list[dict], dict]:
    """Read hardware facts with optional Linux probes and cross-platform fallbacks."""
    cpu = run_command(["lscpu", "--json"])
    gpu = run_command(["lspci", "-mm"])
    info = {
        item["field"].rstrip(":"): item.get("data") or ""
        for item in (cpu.json_output() or {}).get("lscpu", [])
    }
    sockets, cores = (
        info.get(field, "") for field in ("Socket(s)", "Core(s) per socket")
    )
    physical = (
        int(sockets) * int(cores) if sockets.isdigit() and cores.isdigit() else None
    )
    graphics = [
        line
        for line in gpu.stdout.splitlines()
        if any(
            label in line
            for label in (
                '"VGA compatible controller"',
                '"3D controller"',
                '"Display controller"',
            )
        )
    ]
    memory = _memory_gib()
    try:
        logical_available = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        logical_available = None
    flags = set(info.get("Flags", "").split())
    rows = [
        ("operating_system", f"{platform.system()} {platform.release()}", "platform"),
        ("architecture", platform.machine(), "platform"),
        (
            "cpu_model",
            info.get("Model name") or platform.processor(),
            "lscpu / platform",
        ),
        ("physical_cpu_cores", physical, "lscpu"),
        ("logical_cpus", os.cpu_count(), "os.cpu_count"),
        ("logical_cpus_available", logical_available, "os.sched_getaffinity"),
        ("ram_total_gib", memory.get("MemTotal"), "/proc/meminfo"),
        ("ram_available_gib", memory.get("MemAvailable"), "/proc/meminfo"),
        ("swap_total_gib", memory.get("SwapTotal"), "/proc/meminfo"),
        ("swap_free_gib", memory.get("SwapFree"), "/proc/meminfo"),
        (
            "workspace_free_disk_gib",
            shutil.disk_usage(workspace).free / GIB,
            "shutil.disk_usage",
        ),
        ("gpu", " | ".join(graphics), "lspci"),
        (
            "cpu_vector_extensions",
            " ".join(
                sorted(
                    flags & {"sse2", "sse4_1", "sse4_2", "avx", "avx2", "fma", "asimd"}
                )
            ),
            "lscpu",
        ),
    ]
    inventory = [
        {
            "resource": resource,
            "value": value,
            "source": source,
            "origin": "detected",
            "status": (
                "available" if value is not None and value != "" else "unavailable"
            ),
        }
        for resource, value, source in rows
    ]
    return inventory, {"lscpu": cpu.diagnostic(), "lspci": gpu.diagnostic()}


def conda_inventory(settings: CondaSettings) -> tuple[list[dict], dict]:
    """Check the named environments and identify the active notebook kernel."""
    listing = conda_command(settings, ["env", "list", "--json"])
    output = listing.json_output() or {}
    named = {Path(prefix).name: prefix for prefix in output.get("envs", [])}
    named.update(
        {
            info["name"]: prefix
            for prefix, info in output.get("envs_details", {}).items()
            if info.get("name")
        }
    )
    rows = []
    for role in ("main", "colmap", "openmvs"):
        name = getattr(settings, role)
        prefix = named.get(name)
        rows.append(
            {
                "role": role,
                "environment": name,
                "prefix": prefix,
                "status": (
                    "found"
                    if prefix
                    else "missing" if listing.ok and output else "unknown"
                ),
                "notebook_kernel": bool(
                    prefix and Path(prefix).resolve() == Path(sys.prefix).resolve()
                ),
            }
        )
    return rows, listing.diagnostic()


def run_pycolmap(settings: CondaSettings, request: dict[str, Any]) -> dict[str, Any]:
    """Pass a JSON request to PyCOLMAP and collect its JSON response."""
    with TemporaryDirectory(prefix="sfm08-pycolmap-") as directory:
        work = Path(directory)
        input_path = work / "request.json"
        input_path.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        result = conda_command(
            settings,
            ["python", str(PROBE), input_path.name],
            environment=settings.colmap,
            cwd=work,
            timeout=90,
        )
    response = result.json_output()
    diagnostic = result.diagnostic()
    if not isinstance(response, dict):
        missing_module = any(
            f"ModuleNotFoundError: No module named '{module}'" in result.stderr
            for module in ("numpy", "pycolmap")
        )
        return {
            "status": "not_run" if result.unavailable or missing_module else "failed",
            "reason": result.error or "No structured PyCOLMAP response.",
            "command": diagnostic,
        }
    return {**response, "command": diagnostic}


def openmvs_reported_version(output: str) -> str | None:
    """Extract the version printed by an OpenMVS executable."""
    match = re.search(r"\bOpenMVS\s+(?:\w+\s+)?v([\d.]+)", output)
    return match.group(1) if match else None


def audit_openmvs(
    settings: CondaSettings, densify_options: list[str]
) -> tuple[dict, dict[str, str]]:
    """Record package provenance, binary paths, version banners and help flags."""
    listing = conda_command(
        settings, ["list", "-n", settings.openmvs, "^openmvs$", "--json"]
    )
    records = listing.json_output() or []
    package = next(
        (
            {
                key: row.get(key)
                for key in ("name", "version", "build_string", "platform")
            }
            | {
                "channel": re.fullmatch(r"[\w.-]+", row.get("channel") or "")
                and row["channel"]
            }
            for row in records
            if row["name"] == "openmvs"
        ),
        {},
    )
    paths_command = conda_command(
        settings,
        [
            sys.executable,
            "-c",
            "import sys, json, shutil; print(json.dumps({x: shutil.which(x) for x in sys.argv[1:]}))",
            *OPENMVS_EXECUTABLES,
        ],
        environment=settings.openmvs,
    )
    paths = paths_command.json_output() or {}
    diagnostics, help_texts = {}, {}
    with TemporaryDirectory(prefix="sfm08-openmvs-help-") as directory:
        for executable, options in zip(
            OPENMVS_EXECUTABLES, (INTERFACE_OPTIONS, densify_options), strict=True
        ):
            result = conda_command(
                settings,
                [executable, "--help"],
                environment=settings.openmvs,
                cwd=Path(directory),
            )
            help_text = (result.stdout + "\n" + result.stderr).strip()
            reported_version = openmvs_reported_version(help_text)
            options_found = set(re.findall(r"--[a-z][a-z-]*", help_text))
            help_available = bool(
                reported_version
                and "--help" in options_found
                and "--input-file" in options_found
            )
            diagnostics[executable] = {
                **result.diagnostic(),
                "resolved_path": paths.get(executable),
                "version_reported": reported_version,
                # These builds return 1 when --help is given without an input scene.
                "help_available": help_available,
                "options": {option: option in options_found for option in options},
            }
            help_texts[executable] = help_text or result.error or "No help output."
    interface = help_texts["InterfaceCOLMAP"]
    return {
        "executables": diagnostics,
        "package": package,
        "package_query": listing.diagnostic(),
        "path_query": paths_command.diagnostic(),
        "cpu_build": (
            package["build_string"].startswith("cpu_")
            if package.get("build_string")
            else None
        ),
        "interface_declares_pinhole": bool(
            re.search(r"only PINHOLE", interface, re.IGNORECASE)
        ),
    }, help_texts


def run_interface_colmap(workspace, args, *, settings):
    """Run the OpenMVS converter on an isolated working directory."""
    return conda_command(
        settings,
        ["InterfaceCOLMAP", "--max-threads", "1", *args],
        cwd=workspace,
        environment=settings.openmvs,
    )
