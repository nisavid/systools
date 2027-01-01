"""Start checks against real `uv venv` environments with a stand-in runtime."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
import venv
import zipfile
from collections.abc import Callable, Mapping
from hashlib import sha256
from pathlib import Path

import pytest

from mlxctl.application.config_schema import MlxctlConfig, validate_config
from mlxctl.infrastructure.config_store import ConfigStore
from mlxctl.infrastructure.model_supply import (
    ModelInstallation,
    ModelProvenance,
    ModelRevision,
    VerificationResult,
)
from mlxctl.infrastructure.runtime_supply import (
    RuntimeCatalogue,
    RuntimeInstallation,
    RuntimeLaunchBuilder,
    RuntimeManager,
    RuntimeSupplyError,
    SubprocessCommandRunner,
    SubprocessRuntimeProbe,
    locate_launcher,
)
from mlxctl.infrastructure.runtime_supply import (
    TestedRuntimeBundle as RuntimeBundle,
)
from mlxctl.infrastructure.supervisor_v1 import (
    CapabilityValidationError,
    PreparedLaunch,
)
from mlxctl.infrastructure.supply_ports import RuntimeSupplyPort
from mlxctl.infrastructure.system_adapters import ExactRuntimeLaunchSupply

_RUNTIMES = ("mlx_lm", "mlx_vlm")
_SERVER = """\
import json, sys
if "--help" in sys.argv:
    print("--model --host --port")
else:
    print(json.dumps({"prefix": sys.prefix, "module": __file__}))
"""


def _write_wheel(directory: Path, runtime: str) -> Path:
    package = runtime.replace("_", "-")
    info = f"{runtime}-0.0.1.dist-info"
    wheel = directory / f"{runtime}-0.0.1-py3-none-any.whl"
    files = {
        f"{runtime}/__init__.py": "",
        f"{runtime}/server.py": _SERVER,
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {package}\nVersion: 0.0.1\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = "".join(f"{name},,\n" for name in (*files, f"{info}/RECORD"))
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in {**files, f"{info}/RECORD": record}.items():
            archive.writestr(name, content)
    return wheel


@pytest.fixture(autouse=True)
def _offline_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # away from this project's own uv version pin
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("UV_FIND_LINKS", str(tmp_path))
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))


def _provision(tmp_path: Path, runtime: str, channel: str) -> RuntimeInstallation:
    wheel = _write_wheel(tmp_path, runtime)
    lock = tmp_path / "runtime.lock"
    lock.write_text(f"{wheel}\n")
    bundle = RuntimeBundle(
        bundle_id=f"{runtime}-0.0.1-test",
        runtime=runtime,
        version="0.0.1",
        python=sys.executable,
        platform="macos-arm64",
        lock_path=str(lock),
        lock_sha256=sha256(lock.read_bytes()).hexdigest(),
    )
    manager = RuntimeManager(
        RuntimeCatalogue.load_builtin(tested_bundles=(bundle,)),
        runner=SubprocessCommandRunner(),
        probe=SubprocessRuntimeProbe(),
    )
    if channel == "tested":
        return manager.install_tested(bundle.bundle_id, tmp_path / "installed")
    if channel == "custom":
        return manager.install_custom(
            runtime,
            "0.0.1",
            python=sys.executable,
            installation_root=tmp_path / "installed",
        )
    root = tmp_path / "external"
    subprocess.run(("uv", "venv", "--python", sys.executable, str(root)), check=True)
    subprocess.run(
        ("uv", "pip", "install", "--python", str(root / "bin/python"), str(wheel)),
        check=True,
    )
    return manager.adopt_custom(runtime, root)


_REVISION = "a" * 40


class _Security:
    def require(self, repository: str, revision: str) -> Mapping[str, object]:
        return {}

    def record_cached_verification(
        self, repository: str, revision: str, verification: VerificationResult
    ) -> Mapping[str, object]:
        return {}


def _prepare(
    tmp_path: Path,
    installation: RuntimeInstallation,
    *,
    configured_launcher: str | None = None,
) -> PreparedLaunch:
    """Record the installation, reload it, and prepare a start from the record."""

    path = tmp_path / "config/config.toml"
    store = ConfigStore[MlxctlConfig](path, validate_config)
    RuntimeSupplyPort.persist_runtime(store, installation)
    document = tomllib.loads(path.read_text())
    name = installation.installation_id
    document["models"] = {"m": {"repository": "org/model", "revision": _REVISION}}
    document["aliases"] = {"a": {"installation": "m"}}
    document["services"] = {"s": {"model_alias": "a", "runtime": name, "route": "s"}}
    recorded = validate_config(document).runtimes[name]
    if configured_launcher is not None:
        document["runtimes"][name]["launcher"][0] = configured_launcher
    config = validate_config(document)

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    revision = ModelRevision("org/model", _REVISION, _REVISION, "test")
    model = ModelInstallation(
        installation_id=revision.revision_id,
        revision=revision,
        cached_revision_id=revision.revision_id,
        snapshot_path=snapshot,
        provenance=ModelProvenance(_REVISION, _REVISION, "test"),
    )
    supply = ExactRuntimeLaunchSupply(
        load_config=lambda: config,
        runtime_installations={
            name: RuntimeInstallation(
                recorded.installation_id,
                recorded.definition,
                recorded.version,
                recorded.provenance,
                Path(recorded.root),
                recorded.launcher,
                recorded.capabilities,
                recorded.bundle_id,
            )
        },
        model_installations={"m": model},
        launch_builder=RuntimeLaunchBuilder(RuntimeCatalogue.load_builtin()),
        model_security=_Security(),
        model_verifier=lambda _model: VerificationResult("complete", "test", ()),
    )
    return supply.prepare_launch(config.services["s"], "127.0.0.1", 49152)


def _relink(link: Path, target: Path) -> None:
    link.unlink()
    link.symlink_to(target)


@pytest.mark.parametrize("channel", ["tested", "custom", "adopted"])
@pytest.mark.parametrize("runtime", _RUNTIMES)
def test_a_real_environment_starts_from_its_own_python(
    runtime: str, channel: str, tmp_path: Path
) -> None:
    installation = _provision(tmp_path, runtime, channel)
    python = installation.root / "bin/python"
    assert python.is_symlink()
    assert not python.resolve().is_relative_to(installation.root)

    argv = _prepare(tmp_path, installation).argv

    assert argv[:3] == (str(python), "-m", f"{runtime}.server")
    completed = subprocess.run(argv, check=True, capture_output=True, text=True)
    observed = json.loads(completed.stdout)
    assert Path(observed["prefix"]) == installation.root
    assert Path(observed["module"]).is_relative_to(installation.root)


@pytest.mark.parametrize("channel", ["tested", "adopted"])
@pytest.mark.parametrize("runtime", _RUNTIMES)
def test_start_refuses_a_python_relinked_after_it_was_recorded(
    runtime: str, channel: str, tmp_path: Path
) -> None:
    installation = _provision(tmp_path, runtime, channel)
    _relink(installation.root / "bin/python", Path("/bin/sh"))

    with pytest.raises(CapabilityValidationError, match="other than its base Python"):
        _prepare(tmp_path, installation)


def test_start_refuses_a_configured_launcher_that_is_not_the_environments_own(
    tmp_path: Path,
) -> None:
    installation = _provision(tmp_path, "mlx_lm", "adopted")
    python = installation.root / "bin/python"

    # The same file once resolved, but Python would not find the packages.
    with pytest.raises(CapabilityValidationError, match="not inside the exact"):
        _prepare(tmp_path, installation, configured_launcher=str(python.resolve()))


def test_start_refuses_a_configured_launcher_that_differs_from_the_record(
    tmp_path: Path,
) -> None:
    installation = _provision(tmp_path, "mlx_lm", "adopted")
    other = installation.root / "bin/other"
    other.write_text("#!/bin/sh\n")
    other.chmod(0o700)

    with pytest.raises(CapabilityValidationError, match="launcher evidence mismatch"):
        _prepare(tmp_path, installation, configured_launcher=str(other))


def test_adoption_refuses_a_relinked_python_without_running_it(tmp_path: Path) -> None:
    root = _provision(tmp_path, "mlx_lm", "adopted").root
    marker = tmp_path / "ran"
    impostor = tmp_path / "impostor"
    impostor.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    impostor.chmod(0o700)
    _relink(root / "bin/python", impostor)
    manager = RuntimeManager(
        RuntimeCatalogue.load_builtin(),
        runner=SubprocessCommandRunner(),
        probe=SubprocessRuntimeProbe(),
    )

    with pytest.raises(RuntimeSupplyError, match="other than its base Python"):
        manager.adopt_custom("mlx_lm", root)

    assert not marker.exists()


class TestLocateLauncher:
    """Each case changes one thing in an otherwise acceptable environment."""

    @pytest.fixture
    def root(self, tmp_path: Path) -> Path:
        root = tmp_path.resolve() / "environment"
        subprocess.run(
            ("uv", "venv", "--python", sys.executable, str(root)), check=True
        )
        assert locate_launcher(root, str(root / "bin/python")) == root / "bin/python"
        return root

    @staticmethod
    def _base(directory: Path, name: str) -> Path:
        directory.mkdir(parents=True)
        python = directory / name
        python.write_text("#!/bin/sh\n")
        python.chmod(0o700)
        return python

    @staticmethod
    def _configure(root: Path, text: str) -> None:
        (root / "pyvenv.cfg").write_text(text)

    def test_accepts_a_standard_library_environment(self, tmp_path: Path) -> None:
        root = tmp_path.resolve() / "environment"
        venv.create(root, symlinks=True)

        assert locate_launcher(root, str(root / "bin/python")) == root / "bin/python"

    def test_accepts_a_copied_python_that_is_not_a_link(self, root: Path) -> None:
        (root / "bin/python").unlink()
        shutil.copy(sys.executable, root / "bin/python")
        (root / "pyvenv.cfg").unlink()

        assert locate_launcher(root, str(root / "bin/python")) == root / "bin/python"

    def test_accepts_a_base_reached_through_a_linked_directory(
        self, root: Path, tmp_path: Path
    ) -> None:
        # uv and Homebrew both name a stable link to the current patch release.
        self._base(tmp_path / "3.13.1/bin", "python3.13")
        (tmp_path / "3.13").symlink_to(tmp_path / "3.13.1")
        home = tmp_path / "3.13/bin"
        self._configure(root, f"home = {home}\nversion_info = 3.13.0\n")
        _relink(root / "bin/python", home / "python3.13")

        assert locate_launcher(root, str(root / "bin/python")) == root / "bin/python"

    def test_accepts_a_free_threaded_base_only_for_its_own_environment(
        self, root: Path, tmp_path: Path
    ) -> None:
        python = self._base(tmp_path / "base", "python3.13t")
        self._configure(root, f"home = {python.parent}\nversion_info = 3.13.0\n")
        _relink(root / "bin/python", python)
        with pytest.raises(RuntimeSupplyError):
            locate_launcher(root, str(root / "bin/python"))

        (root / "lib/python3.13t").mkdir()

        assert locate_launcher(root, str(root / "bin/python")) == root / "bin/python"

    def test_refuses_a_different_python_beside_the_base(
        self, root: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "base"
        self._base(home, "python3.13")
        other = home / "python3.12"
        other.write_text("#!/bin/sh\n")
        self._configure(root, f"home = {home}\nversion_info = 3.13.0\n")
        _relink(root / "bin/python", other)

        with pytest.raises(RuntimeSupplyError, match="other than its base Python"):
            locate_launcher(root, str(root / "bin/python"))

    @pytest.mark.parametrize("name", ["python3", "python"])
    def test_accepts_a_real_environment_whose_base_has_no_versioned_name(
        self, tmp_path: Path, name: str
    ) -> None:
        home = tmp_path.resolve() / "base"
        home.mkdir()
        (home / name).symlink_to(Path(sys.executable).resolve())
        root = tmp_path.resolve() / "environment"
        subprocess.run(
            (str(home / name), "-m", "venv", "--without-pip", str(root)), check=True
        )
        assert not (
            home / f"python{sys.version_info.major}.{sys.version_info.minor}"
        ).exists()

        assert locate_launcher(root, str(root / "bin/python")) == root / "bin/python"

    @pytest.mark.parametrize("name", ["python3", "python"])
    def test_accepts_an_unversioned_base_that_is_a_file(
        self, root: Path, tmp_path: Path, name: str
    ) -> None:
        python = self._base(tmp_path / "base", name)
        self._configure(root, f"home = {python.parent}\nversion = 3.13.0\n")
        _relink(root / "bin/python", python)

        assert locate_launcher(root, str(root / "bin/python")) == root / "bin/python"

    def test_accepts_an_unversioned_base_of_another_patch_build(
        self, root: Path, tmp_path: Path
    ) -> None:
        home = tmp_path / "base"
        self._base(home, "python3.13")
        (home / "python3").symlink_to(self._base(tmp_path / "3.13.1/bin", "python3.13"))
        self._configure(root, f"home = {home}\nversion = 3.13.1\n")
        _relink(root / "bin/python", home / "python3")

        assert locate_launcher(root, str(root / "bin/python")) == root / "bin/python"

    def test_refuses_an_unversioned_base_that_moved_to_another_version(
        self, root: Path, tmp_path: Path
    ) -> None:
        python = self._base(tmp_path / "base", "python3.14")
        (python.parent / "python3").symlink_to(python)
        self._configure(root, f"home = {python.parent}\nversion = 3.13.1\n")
        _relink(root / "bin/python", python.parent / "python3")

        with pytest.raises(RuntimeSupplyError, match="other than its base Python"):
            locate_launcher(root, str(root / "bin/python"))

    def test_refuses_an_unversioned_python_outside_the_named_home(
        self, root: Path, tmp_path: Path
    ) -> None:
        self._base(tmp_path / "base", "python3")
        other = self._base(tmp_path / "other", "python3")
        self._configure(root, f"home = {tmp_path / 'base'}\nversion = 3.13.0\n")
        _relink(root / "bin/python", other)

        with pytest.raises(RuntimeSupplyError, match="other than its base Python"):
            locate_launcher(root, str(root / "bin/python"))

    @pytest.mark.parametrize("name", ["python3", "optiq"])
    def test_refuses_another_launcher_that_links_to_the_base(
        self, root: Path, name: str
    ) -> None:
        launcher = root / "bin" / name
        launcher.unlink(missing_ok=True)
        launcher.symlink_to((root / "bin/python").resolve())

        with pytest.raises(RuntimeSupplyError, match="other than its base Python"):
            locate_launcher(root, str(launcher))

    def test_refuses_a_bin_directory_that_links_out(
        self, root: Path, tmp_path: Path
    ) -> None:
        (root / "bin").rename(tmp_path / "moved")
        (root / "bin").symlink_to(tmp_path / "moved")

        with pytest.raises(RuntimeSupplyError, match="not inside the exact"):
            locate_launcher(root, str(root / "bin/python"))

    def test_refuses_a_path_that_climbs_out(self, root: Path) -> None:
        outside = (root / "bin/python").resolve()
        climbing = f"{root}/{'../' * len(root.parts)}{outside.relative_to('/')}"

        with pytest.raises(RuntimeSupplyError, match="not inside the exact"):
            locate_launcher(root, climbing)

    def test_refuses_a_base_that_has_been_removed(
        self, root: Path, tmp_path: Path
    ) -> None:
        _relink(root / "bin/python", tmp_path / "removed")

        with pytest.raises(RuntimeSupplyError, match="missing or is a broken link"):
            locate_launcher(root, str(root / "bin/python"))

    @pytest.mark.parametrize(
        ("edit", "reason"),
        [
            (lambda text: "", "names no exact base Python"),
            (lambda text: text.replace("home", "house"), "names no exact base Python"),
            (lambda text: text.replace("version", "v"), "names no exact base Python"),
            (lambda text: "home = bin\nversion = 3.13.0\n", "no exact base Python"),
            (lambda text: text + "home = /usr/bin\n", "repeats 'home'"),
        ],
    )
    def test_refuses_when_pyvenv_cfg_does_not_name_one_base(
        self, root: Path, edit: Callable[[str], str], reason: str
    ) -> None:
        self._configure(root, edit((root / "pyvenv.cfg").read_text()))

        with pytest.raises(RuntimeSupplyError, match=reason):
            locate_launcher(root, str(root / "bin/python"))

    def test_refuses_an_environment_that_names_itself_as_its_base(
        self, root: Path
    ) -> None:
        # Otherwise bin/python would be compared with itself and always match.
        _relink(root / "bin/python", Path("/bin/sh"))
        self._configure(root, f"home = {root}/bin\nversion_info = 3.13.0\n")

        with pytest.raises(RuntimeSupplyError, match="names the environment"):
            locate_launcher(root, str(root / "bin/python"))

    @pytest.mark.parametrize("replacement", ["missing", "link"])
    def test_refuses_a_pyvenv_cfg_that_is_not_the_environments_own_file(
        self, root: Path, tmp_path: Path, replacement: str
    ) -> None:
        (root / "pyvenv.cfg").rename(tmp_path / "pyvenv.cfg")
        if replacement == "link":
            (root / "pyvenv.cfg").symlink_to(tmp_path / "pyvenv.cfg")

        with pytest.raises(RuntimeSupplyError, match="not a regular file"):
            locate_launcher(root, str(root / "bin/python"))
