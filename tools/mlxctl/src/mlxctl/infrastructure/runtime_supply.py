"""Version-aware runtime discovery, installation, and launch preparation."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Protocol
from uuid import uuid4


class RuntimeSupplyError(ValueError):
    """A runtime supply operation cannot satisfy its contract."""


class UnsupportedLaunchOption(RuntimeSupplyError):
    """A launch option was not observed on an exact installation."""


@dataclass(frozen=True)
class OptionDefinition:
    """One semantic launch option and its runtime-specific flags."""

    name: str
    flag: str
    false_flag: str | None = None
    repeatable: bool = False


@dataclass(frozen=True)
class RuntimeDefinition:
    """Built-in knowledge about one supported runtime family."""

    key: str
    display_name: str
    package: str
    launcher: tuple[str, ...]
    options: Mapping[str, OptionDefinition]


@dataclass(frozen=True)
class TestedRuntimeBundle:
    """An exact, independently verified runtime lock supplied to mlxctl."""

    bundle_id: str
    runtime: str
    version: str
    python: str
    platform: str
    lock_path: str
    lock_sha256: str


@dataclass(frozen=True)
class RuntimeInstallation:
    """One exact runtime installation and its observed capabilities."""

    installation_id: str
    runtime: str
    version: str
    provenance: str
    root: Path
    launcher: tuple[str, ...]
    capabilities: frozenset[str]
    bundle_id: str | None = None


@dataclass(frozen=True)
class RuntimeProbeResult:
    """Version and launch surface observed inside one environment."""

    version: str
    launcher_relative: tuple[str, ...]
    supported_flags: frozenset[str]


class CommandRunner(Protocol):
    """Execute one argv without shell interpretation."""

    def run(self, argv: tuple[str, ...]) -> None: ...


class RuntimeProbe(Protocol):
    """Inspect an environment without relying on global PATH state."""

    def probe(
        self, definition: RuntimeDefinition, root: Path
    ) -> RuntimeProbeResult: ...

    def packages(self, root: Path) -> Mapping[str, str]:
        """Return the version of each package installed in the environment."""
        ...


class SubprocessCommandRunner:
    """Run an exact argv directly, never through a shell."""

    def run(self, argv: tuple[str, ...]) -> None:
        subprocess.run(argv, check=True, shell=False)


class SubprocessRuntimeProbe:
    """Probe version and help output inside one exact runtime environment."""

    def __init__(
        self,
        *,
        run: Callable[..., object] = subprocess.run,
        timeout_seconds: float = 15.0,
        max_output_bytes: int = 1024 * 1024,
    ) -> None:
        if timeout_seconds <= 0 or max_output_bytes <= 0:
            raise ValueError("runtime probe bounds must be positive")
        self._run = run
        self._timeout = timeout_seconds
        self._max_output = max_output_bytes

    def probe(self, definition: RuntimeDefinition, root: Path) -> RuntimeProbeResult:
        resolved_root = root.expanduser().resolve(strict=True)
        python = resolved_root / "bin/python"
        if not python.is_file():
            raise RuntimeSupplyError("runtime Python launcher is unavailable")
        runs_as_module = definition.key in {"mlx_lm", "mlx_vlm"}
        if runs_as_module:
            # Refuse an environment here if its launch would be refused later.
            locate_launcher(resolved_root, str(python))
        version_command = (
            str(python),
            "-c",
            (
                "import importlib.metadata; "
                f"print(importlib.metadata.version({definition.package!r}))"
            ),
        )
        version_result = self._execute(version_command)
        if getattr(version_result, "returncode", 1) != 0:
            raise RuntimeSupplyError(
                f"runtime version probe failed: {self._detail(version_result)}"
            )
        version = str(getattr(version_result, "stdout", "")).strip()
        if not version or len(version) > 128 or "\x00" in version:
            raise RuntimeSupplyError("runtime version probe returned invalid output")

        if runs_as_module:
            launcher_relative = ("bin/python", "-m", definition.launcher[0])
        else:
            console = (resolved_root / "bin" / definition.launcher[0]).resolve(
                strict=True
            )
            console.relative_to(resolved_root)
            if not console.is_file():
                raise RuntimeSupplyError("runtime console launcher is unavailable")
            launcher_relative = (
                f"bin/{definition.launcher[0]}",
                *definition.launcher[1:],
            )
        help_command = (
            str(resolved_root / launcher_relative[0]),
            *launcher_relative[1:],
            "--help",
        )
        help_result = self._execute(help_command)
        if getattr(help_result, "returncode", 1) != 0:
            raise RuntimeSupplyError(
                f"runtime help probe failed: {self._detail(help_result)}"
            )
        output = (
            str(getattr(help_result, "stdout", ""))
            + "\n"
            + str(getattr(help_result, "stderr", ""))
        )
        if len(output.encode()) > self._max_output:
            raise RuntimeSupplyError("runtime help probe output exceeds the size limit")
        return RuntimeProbeResult(
            version=version,
            launcher_relative=launcher_relative,
            supported_flags=frozenset(
                re.findall(r"--[A-Za-z0-9][A-Za-z0-9-]*", output)
            ),
        )

    def packages(self, root: Path) -> Mapping[str, str]:
        result = self._execute(
            (
                str(root / "bin/python"),
                "-c",
                (
                    "import importlib.metadata, json; "
                    "print(json.dumps([[item.metadata['Name'], item.version] "
                    "for item in importlib.metadata.distributions()]))"
                ),
            )
        )
        if getattr(result, "returncode", 1) != 0:
            raise RuntimeSupplyError(
                f"runtime package probe failed: {self._detail(result)}"
            )
        try:
            return {
                str(name): str(version)
                for name, version in json.loads(str(getattr(result, "stdout", "")))
            }
        except (TypeError, ValueError) as error:
            raise RuntimeSupplyError(
                "runtime package probe returned invalid output"
            ) from error

    def _execute(self, argv: tuple[str, ...]):
        try:
            return self._run(
                argv,
                check=False,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeSupplyError("runtime probe command failed") from error

    @staticmethod
    def _detail(result: object) -> str:
        detail = str(getattr(result, "stderr", "")).strip()
        return detail[-1000:] or "command returned a nonzero status"


@dataclass(frozen=True)
class RuntimeCatalogue:
    """Discoverable definitions plus an injected set of tested bundles."""

    definitions: tuple[RuntimeDefinition, ...]
    tested_bundles: tuple[TestedRuntimeBundle, ...] = ()

    @classmethod
    def load_builtin(
        cls, *, tested_bundles: tuple[TestedRuntimeBundle, ...] | None = None
    ) -> RuntimeCatalogue:
        resources = files("mlxctl.runtime_definitions")
        payload = json.loads(
            resources.joinpath("definitions.json").read_text(encoding="utf-8")
        )
        definitions = []
        for item in payload["runtimes"]:
            options = {
                option["name"]: OptionDefinition(
                    name=option["name"],
                    flag=option["flag"],
                    false_flag=option.get("false_flag"),
                    repeatable=option.get("repeatable", False),
                )
                for option in item["options"]
            }
            definitions.append(
                RuntimeDefinition(
                    key=item["key"],
                    display_name=item["display_name"],
                    package=item["package"],
                    launcher=tuple(item["launcher"]),
                    options=MappingProxyType(options),
                )
            )
        if tested_bundles is None:
            bundle_payload = json.loads(
                resources.joinpath("bundles.json").read_text(encoding="utf-8")
            )
            tested_bundles = tuple(
                TestedRuntimeBundle(
                    bundle_id=item["bundle_id"],
                    runtime=item["runtime"],
                    version=item["version"],
                    python=item["python"],
                    platform=item["platform"],
                    lock_path=str(resources.joinpath("locks").joinpath(item["lock"])),
                    lock_sha256=item["lock_sha256"],
                )
                for item in bundle_payload["bundles"]
            )
        return cls(tuple(definitions), tested_bundles)

    def definition(self, key: str) -> RuntimeDefinition:
        for definition in self.definitions:
            if definition.key == key:
                return definition
        raise KeyError(f"unknown runtime definition: {key}")

    def normalize_capabilities(
        self, runtime: str, supported_flags: set[str] | frozenset[str]
    ) -> frozenset[str]:
        definition = self.definition(runtime)
        return frozenset(
            name
            for name, option in definition.options.items()
            if option.flag in supported_flags
            or (option.false_flag is not None and option.false_flag in supported_flags)
        )


class RuntimeLaunchBuilder:
    """Build exact argv from capabilities probed on an installation."""

    def __init__(self, catalogue: RuntimeCatalogue) -> None:
        self._catalogue = catalogue

    def build(
        self,
        installation: RuntimeInstallation,
        *,
        model: str,
        host: str,
        port: int,
        options: Mapping[str, object] | None = None,
    ) -> tuple[str, ...]:
        definition = self._catalogue.definition(installation.runtime)
        requested: dict[str, object] = {
            "model": model,
            "host": host,
            "port": port,
            **dict(options or {}),
        }
        argv = list(installation.launcher)
        for name, value in requested.items():
            if name in {"max_context", "max_concurrent", "prompt_cache_bytes"} and (
                type(value) is not int or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
            if name not in definition.options:
                raise UnsupportedLaunchOption(
                    f"runtime '{installation.runtime}' does not define launch option "
                    f"'{name}'"
                )
            if name not in installation.capabilities:
                raise UnsupportedLaunchOption(
                    f"runtime installation '{installation.installation_id}' does not "
                    f"support launch option '{name}'"
                )
            _append_option(argv, definition.options[name], value)
        return tuple(argv)


class RuntimeManager:
    """Create immutable uv environments and adopt externally managed ones."""

    def __init__(
        self,
        catalogue: RuntimeCatalogue,
        *,
        runner: CommandRunner,
        probe: RuntimeProbe,
        staging_token: Callable[[], str] | None = None,
    ) -> None:
        self._catalogue = catalogue
        self._runner = runner
        self._probe = probe
        self._staging_token = staging_token or (lambda: uuid4().hex)

    def install_tested(
        self, bundle_id: str, installation_root: Path
    ) -> RuntimeInstallation:
        bundle = self._bundle(bundle_id)
        lock_path = Path(bundle.lock_path)
        _read_lock(bundle)
        return self._install(
            installation_id=bundle.bundle_id,
            runtime=bundle.runtime,
            expected_version=bundle.version,
            python=bundle.python,
            installation_root=installation_root,
            provenance="tested",
            bundle_id=bundle.bundle_id,
            install_argv=lambda stage: (
                "uv",
                "pip",
                "sync",
                "--python",
                str(stage / "bin/python"),
                str(lock_path),
            ),
        )

    def verify_tested(
        self, bundle_id: str, installation_root: Path
    ) -> RuntimeInstallation:
        """Probe an existing tested installation and compare it with its lock.

        This runs the installation's Python and launcher. It compares the names
        and versions of the installed packages, not the contents of their files.
        """

        bundle = self._bundle(bundle_id)
        locked = _locked_packages(_read_lock(bundle))
        root = installation_root.expanduser().resolve() / bundle.bundle_id
        if not root.is_dir():
            raise RuntimeSupplyError(f"its folder does not exist: {root}")
        result = self._probe.probe(self._catalogue.definition(bundle.runtime), root)
        found = {
            _normalized_name(name): _normalized_version(version)
            for name, version in self._probe.packages(root).items()
        }
        different = sorted(
            name
            for name in locked.keys() | found.keys()
            if locked.get(name) != found.get(name)
        )
        if different:
            raise RuntimeSupplyError(
                "its packages are not the ones in the tested lock: "
                + ", ".join(different[:5])
                + (f", and {len(different) - 5} more" if len(different) > 5 else "")
            )
        return self._installation(
            installation_id=bundle.bundle_id,
            runtime=bundle.runtime,
            expected_version=bundle.version,
            provenance="tested",
            bundle_id=bundle.bundle_id,
            root=root,
            result=result,
        )

    def install_custom(
        self,
        runtime: str,
        version: str,
        *,
        python: str,
        installation_root: Path,
    ) -> RuntimeInstallation:
        definition = self._catalogue.definition(runtime)
        _validate_component(version, "runtime version")
        installation_id = f"{runtime}-{version}-custom"
        return self._install(
            installation_id=installation_id,
            runtime=runtime,
            expected_version=version,
            python=python,
            installation_root=installation_root,
            provenance="custom",
            bundle_id=None,
            install_argv=lambda stage: (
                "uv",
                "pip",
                "install",
                "--python",
                str(stage / "bin/python"),
                f"{definition.package}=={version}",
            ),
        )

    def adopt_custom(self, runtime: str, root: Path) -> RuntimeInstallation:
        definition = self._catalogue.definition(runtime)
        resolved_root = root.expanduser().resolve()
        if not resolved_root.is_dir():
            raise FileNotFoundError(f"runtime environment does not exist: {root}")
        result = self._probe.probe(definition, resolved_root)
        _validate_component(result.version, "probed runtime version")
        return self._installation(
            installation_id=f"{runtime}-{result.version}-adopted",
            runtime=runtime,
            expected_version=result.version,
            provenance="adopted",
            bundle_id=None,
            root=resolved_root,
            result=result,
        )

    def _install(
        self,
        *,
        installation_id: str,
        runtime: str,
        expected_version: str,
        python: str,
        installation_root: Path,
        provenance: str,
        bundle_id: str | None,
        install_argv: Callable[[Path], tuple[str, ...]],
    ) -> RuntimeInstallation:
        _validate_component(installation_id, "installation ID")
        definition = self._catalogue.definition(runtime)
        root = installation_root.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        final = root / installation_id
        if final.exists():
            raise FileExistsError(f"immutable installation already exists: {final}")
        staging_token = self._staging_token()
        _validate_component(staging_token, "staging token")
        stage = root / f".{installation_id}.staging-{staging_token}"
        if stage.exists():
            raise FileExistsError(f"runtime staging path already exists: {stage}")
        created = stage
        try:
            # The environment is built in staging and renamed, so its console
            # scripts must not point at the staging path.
            self._runner.run(
                ("uv", "venv", "--relocatable", "--python", python, str(stage))
            )
            self._runner.run(install_argv(stage))
            stage.replace(final)
            created = final
            # Probe where the runtime will run from, not where it was built.
            result = self._probe.probe(definition, final)
            return self._installation(
                installation_id=installation_id,
                runtime=runtime,
                expected_version=expected_version,
                provenance=provenance,
                bundle_id=bundle_id,
                root=final,
                result=result,
            )
        except BaseException:
            if created.exists():
                shutil.rmtree(created)
            raise

    def _installation(
        self,
        *,
        installation_id: str,
        runtime: str,
        expected_version: str,
        provenance: str,
        bundle_id: str | None,
        root: Path,
        result: RuntimeProbeResult,
    ) -> RuntimeInstallation:
        if result.version != expected_version:
            raise RuntimeSupplyError(
                f"runtime probe reported version {result.version!r}; expected "
                f"{expected_version!r}"
            )
        if not result.launcher_relative:
            raise RuntimeSupplyError("runtime probe returned no launcher")
        relative = Path(result.launcher_relative[0])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeSupplyError("runtime probe returned an unsafe launcher path")
        definition = self._catalogue.definition(runtime)
        launcher = (str(root / relative), *result.launcher_relative[1:])
        return RuntimeInstallation(
            installation_id=installation_id,
            runtime=runtime,
            version=result.version,
            provenance=provenance,
            root=root,
            launcher=launcher,
            capabilities=self._catalogue.normalize_capabilities(
                definition.key, result.supported_flags
            ),
            bundle_id=bundle_id,
        )

    def _bundle(self, bundle_id: str) -> TestedRuntimeBundle:
        for bundle in self._catalogue.tested_bundles:
            if bundle.bundle_id == bundle_id:
                return bundle
        raise KeyError(f"unknown tested runtime bundle: {bundle_id}")


def _read_lock(bundle: TestedRuntimeBundle) -> str:
    payload = Path(bundle.lock_path).read_bytes()
    if sha256(payload).hexdigest() != bundle.lock_sha256:
        raise RuntimeSupplyError(
            f"tested bundle '{bundle.bundle_id}' lock integrity mismatch"
        )
    return payload.decode("utf-8")


def _locked_packages(lock: str) -> dict[str, str]:
    """Read the exact pins of a uv-compiled lock without extras or markers."""

    packages: dict[str, str] = {}
    for line in lock.splitlines():
        if not line.strip() or line.startswith((" ", "#")):
            continue
        match = re.fullmatch(r"([A-Za-z0-9._-]+)==([^\s;]+)(?: \\)?", line)
        if match is None:
            raise RuntimeSupplyError(f"tested lock has an unsupported line: {line!r}")
        packages[_normalized_name(match[1])] = _normalized_version(match[2])
    return packages


def _normalized_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _normalized_version(version: str) -> str:
    """Drop leading zeros, which package metadata may keep and locks do not."""

    return re.sub(r"\d+", lambda match: str(int(match[0])), version.lower())


@dataclass(frozen=True)
class RuntimeChangePlan:
    """A safe, inspectable transition plan; it does not mutate state."""

    operation: str
    allowed: bool
    current_installation: str
    target_installation: str | None
    referenced_services: tuple[str, ...]
    steps: tuple[str, ...]


class RuntimeChangePlanner:
    """Plan reference-aware update, rollback, and removal transitions."""

    def plan_update(
        self,
        current: RuntimeInstallation,
        target: RuntimeInstallation,
        *,
        referenced_services: tuple[str, ...] = (),
    ) -> RuntimeChangePlan:
        self._same_runtime(current, target)
        services = tuple(sorted(referenced_services))
        return RuntimeChangePlan(
            operation="update",
            allowed=True,
            current_installation=current.installation_id,
            target_installation=target.installation_id,
            referenced_services=services,
            steps=(
                f"validate {target.installation_id} with {', '.join(services) or 'no services'}",
                f"switch referenced services to {target.installation_id}",
                f"retain {current.installation_id} for rollback",
            ),
        )

    def plan_rollback(
        self,
        current: RuntimeInstallation,
        previous: RuntimeInstallation,
        *,
        referenced_services: tuple[str, ...] = (),
    ) -> RuntimeChangePlan:
        self._same_runtime(current, previous)
        services = tuple(sorted(referenced_services))
        return RuntimeChangePlan(
            operation="rollback",
            allowed=True,
            current_installation=current.installation_id,
            target_installation=previous.installation_id,
            referenced_services=services,
            steps=(
                f"validate {previous.installation_id} with {', '.join(services) or 'no services'}",
                f"switch referenced services to {previous.installation_id}",
                f"retain {current.installation_id} until rollback is verified",
            ),
        )

    def plan_remove(
        self,
        installation: RuntimeInstallation,
        *,
        referenced_services: tuple[str, ...] = (),
    ) -> RuntimeChangePlan:
        services = tuple(sorted(referenced_services))
        if services:
            steps = (
                f"reassign referenced services: {', '.join(services)}",
                f"remove {installation.installation_id} only after references reach zero",
            )
        else:
            steps = (f"remove immutable environment {installation.root}",)
        return RuntimeChangePlan(
            operation="remove",
            allowed=not services,
            current_installation=installation.installation_id,
            target_installation=None,
            referenced_services=services,
            steps=steps,
        )

    @staticmethod
    def _same_runtime(
        current: RuntimeInstallation, target: RuntimeInstallation
    ) -> None:
        if current.runtime != target.runtime:
            raise RuntimeSupplyError("runtime transitions require the same definition")


def locate_launcher(root: Path, launcher: str) -> Path:
    """Return a launcher's own path, which must be inside the resolved root.

    The path is returned unresolved, because Python finds an environment's
    packages from the path it was started as. A launcher that is a link may leave
    the root only as `bin/python`, and only for the environment's base Python.
    """

    path = Path(launcher).expanduser()
    try:
        located = path.parent.resolve(strict=True) / path.name
        target = located.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise RuntimeSupplyError(
            "runtime launcher is missing or is a broken link"
        ) from error
    if not located.is_relative_to(root):
        raise RuntimeSupplyError(
            "runtime launcher is not inside the exact installation"
        )
    if not target.is_relative_to(root) and (
        located != root / "bin/python"
        or not _leads_to_base_python(root, located, target)
    ):
        raise RuntimeSupplyError(
            "runtime launcher links outside the exact installation to something "
            "other than its base Python"
        )
    return located


def _leads_to_base_python(root: Path, python: Path, target: Path) -> bool:
    """Tell whether bin/python links to the base that its own pyvenv.cfg names.

    The file is as writable as the launcher beside it. A match shows that the two
    agree, not that nobody changed both or that the base Python is trustworthy.
    """

    config = root / "pyvenv.cfg"
    try:
        if config.is_symlink() or not config.is_file():
            raise RuntimeSupplyError("pyvenv.cfg is not a regular file")
        values: dict[str, str] = {}
        for line in config.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            key = key.strip().lower()
            if not separator:
                continue
            if key in values:
                raise RuntimeSupplyError(f"pyvenv.cfg repeats {key!r}")
            values[key] = value.strip()
        # uv and virtualenv write version_info; the standard library, version.
        version = re.match(
            r"(\d+\.\d+)(?:\.|\Z)",
            values.get("version_info", values.get("version", "")),
        )
        home = Path(values.get("home", ""))
        if version is None or not home.is_absolute():
            raise RuntimeSupplyError("pyvenv.cfg names no exact base Python")
        home = home.resolve(strict=True)
        if home.is_relative_to(root):
            raise RuntimeSupplyError("pyvenv.cfg names the environment as its base")
        name = f"python{version[1]}"
        if (root / "lib" / f"{name}t").is_dir():
            name += "t"  # free-threaded builds are installed under their own name
        versioned = home / name
        if versioned.exists() and versioned.resolve(strict=True) == target:
            return True
        # `python -m venv` links to the name it was run as, which can be the only
        # name in that folder or a different build from the versioned one.
        link = _first_link_outside(root, python)
        return (
            link.parent == home
            and link.name in {"python", "python3"}
            # That name may have moved to another Python version since.
            and (
                target.name == name
                or re.fullmatch(r"python\d+\.\d+t?", target.name) is None
            )
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeSupplyError(
            f"runtime base Python cannot be established: {error}"
        ) from error


def _first_link_outside(root: Path, link: Path) -> Path:
    """Follow a link that is known to leave the root to the first path outside."""

    while link.is_relative_to(root):
        following = link.parent / link.readlink()
        link = following.parent.resolve(strict=True) / following.name
    return link


_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*\Z")


def _validate_component(value: str, label: str) -> None:
    if not _SAFE_COMPONENT.fullmatch(value):
        raise RuntimeSupplyError(f"invalid {label}: {value!r}")


def _append_option(argv: list[str], option: OptionDefinition, value: object) -> None:
    if isinstance(value, bool):
        if value:
            argv.append(option.flag)
        elif option.false_flag is not None:
            argv.append(option.false_flag)
        return
    if option.repeatable:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise RuntimeSupplyError(
                f"launch option '{option.name}' requires a sequence of values"
            )
        for item in value:
            argv.extend((option.flag, str(item)))
        return
    argv.extend((option.flag, str(value)))
