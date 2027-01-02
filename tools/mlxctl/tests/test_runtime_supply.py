import subprocess
import sys
import tempfile
import zipfile
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest

from mlxctl.infrastructure.runtime_supply import (
    RuntimeCatalogue,
    RuntimeChangePlanner,
    RuntimeInstallation,
    RuntimeLaunchBuilder,
    RuntimeManager,
    RuntimeProbeResult,
    SubprocessCommandRunner,
    SubprocessRuntimeProbe,
    UnsupportedLaunchOption,
    _locked_packages,
    _read_lock,
)
from mlxctl.infrastructure.runtime_supply import (
    TestedRuntimeBundle as RuntimeBundle,
)


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def run(self, argv: tuple[str, ...]) -> None:
        self.calls.append(argv)
        if argv[:2] == ("uv", "venv"):
            Path(argv[-1], "bin").mkdir(parents=True)


class FakeProbe:
    def __init__(self, version: str, flags: set[str]) -> None:
        self.version = version
        self.flags = flags
        self.roots: list[Path] = []

    def probe(self, definition, root: Path) -> RuntimeProbeResult:
        self.roots.append(root)
        executable = "optiq" if definition.key == "optiq" else definition.launcher[0]
        suffix = definition.launcher[1:]
        return RuntimeProbeResult(
            version=self.version,
            launcher_relative=(f"bin/{executable}", *suffix),
            supported_flags=frozenset(self.flags),
        )

    def packages(self, root: Path) -> dict[str, str]:
        raise AssertionError("a fresh installation is not compared with its lock")


class TestRuntimeCatalogue:
    def test_builtin_runtime_definitions_are_discoverable_without_installation(
        self,
    ) -> None:
        catalogue = RuntimeCatalogue.load_builtin()

        assert [definition.key for definition in catalogue.definitions] == [
            "mlx_lm",
            "mlx_vlm",
            "optiq",
        ]
        assert [bundle.runtime for bundle in catalogue.tested_bundles] == [
            "mlx_lm",
            "mlx_vlm",
            "optiq",
        ]
        assert all(
            sha256(Path(bundle.lock_path).read_bytes()).hexdigest()
            == bundle.lock_sha256
            for bundle in catalogue.tested_bundles
        )
        assert catalogue.definition("optiq").launcher == ("optiq", "serve")

    def test_capabilities_are_normalized_from_the_exact_installation_flags(
        self,
    ) -> None:
        catalogue = RuntimeCatalogue.load_builtin()

        assert catalogue.normalize_capabilities(
            "optiq",
            {"--model", "--host", "--port", "--kv-config", "--mtp"},
        ) == frozenset({"model", "host", "port", "kv_config", "mtp"})

    def test_launch_argv_contains_only_capabilities_observed_on_installation(
        self,
    ) -> None:
        catalogue = RuntimeCatalogue.load_builtin()
        installation = RuntimeInstallation(
            installation_id="optiq-0.2.18",
            runtime="optiq",
            version="0.2.18",
            provenance="custom",
            root=Path("/runtimes/optiq-0.2.18"),
            launcher=("/runtimes/optiq-0.2.18/bin/optiq", "serve"),
            capabilities=frozenset(
                {"model", "host", "port", "kv_config", "mtp", "adapter"}
            ),
        )

        argv = RuntimeLaunchBuilder(catalogue).build(
            installation,
            model="/models/qwen",
            host="127.0.0.1",
            port=49152,
            options={
                "kv_config": "/models/qwen/kv_config.json",
                "mtp": True,
                "adapter": ["/models/a", "/models/b"],
            },
        )

        assert argv == (
            "/runtimes/optiq-0.2.18/bin/optiq",
            "serve",
            "--model",
            "/models/qwen",
            "--host",
            "127.0.0.1",
            "--port",
            "49152",
            "--kv-config",
            "/models/qwen/kv_config.json",
            "--mtp",
            "--adapter",
            "/models/a",
            "--adapter",
            "/models/b",
        )

        with pytest.raises(
            UnsupportedLaunchOption,
            match="does not support launch option 'max_context'",
        ):
            RuntimeLaunchBuilder(catalogue).build(
                installation,
                model="/models/qwen",
                host="127.0.0.1",
                port=49152,
                options={"max_context": 32768},
            )

    def test_capacity_options_are_positive_integers_and_render_exactly(
        self, subtests: pytest.Subtests
    ) -> None:
        catalogue = RuntimeCatalogue.load_builtin()
        installation = RuntimeInstallation(
            installation_id="optiq-0.3.3",
            runtime="optiq",
            version="0.3.3",
            provenance="tested",
            root=Path("/runtimes/optiq-0.3.3"),
            launcher=("/runtimes/optiq-0.3.3/bin/optiq", "serve"),
            capabilities=frozenset(
                {
                    "model",
                    "host",
                    "port",
                    "max_context",
                    "max_concurrent",
                    "prompt_cache_bytes",
                }
            ),
        )

        argv = RuntimeLaunchBuilder(catalogue).build(
            installation,
            model="/models/qwen",
            host="127.0.0.1",
            port=49152,
            options={
                "max_context": 131_072,
                "max_concurrent": 6,
                "prompt_cache_bytes": 2 * 1024**3,
            },
        )

        assert ("--max-context", "131072") in tuple(pairwise(argv))
        assert ("--max-concurrent", "6") in tuple(pairwise(argv))
        assert ("--prompt-cache-bytes", str(2 * 1024**3)) in tuple(pairwise(argv))
        for name, value in (
            ("max_context", 0),
            ("max_concurrent", -1),
            ("prompt_cache_bytes", "2GiB"),
        ):
            with (
                subtests.test(name=name),
                pytest.raises(ValueError, match="positive integer"),
            ):
                RuntimeLaunchBuilder(catalogue).build(
                    installation,
                    model="/models/qwen",
                    host="127.0.0.1",
                    port=49152,
                    options={name: value},
                )


class TestSubprocessRuntimeProbe:
    def test_probes_through_a_venv_python_symlink_to_the_base_interpreter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runtime"
            base_python = Path(directory) / "python3.13"
            base_python.touch()
            (root / "bin").mkdir(parents=True)
            (root / "bin/python").symlink_to(base_python)
            (root / "pyvenv.cfg").write_text(
                f"home = {directory}\nversion_info = 3.13.0\n"
            )
            calls = []

            def run(argv, **options):
                calls.append((tuple(argv), options))
                if "importlib.metadata" in argv[-1]:
                    return SimpleNamespace(returncode=0, stdout="0.3.3\n", stderr="")
                return SimpleNamespace(
                    returncode=0,
                    stdout="usage: server [--model MODEL] [--host HOST] [--port PORT]",
                    stderr="",
                )

            definition = RuntimeCatalogue.load_builtin().definition("mlx_lm")

            result = SubprocessRuntimeProbe(run=run).probe(definition, root)

            assert result.version == "0.3.3"
            assert calls[0][0][0] == str(root.resolve() / "bin/python")
            assert calls[1][0][:3] == (
                str(root.resolve() / "bin/python"),
                "-m",
                "mlx_lm.server",
            )

    def test_probes_module_runtime_version_launcher_and_exact_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            python = root / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
            calls = []

            def run(argv, **options):
                calls.append((tuple(argv), options))
                if "importlib.metadata" in argv[-1]:
                    return SimpleNamespace(returncode=0, stdout="0.31.3\n", stderr="")
                return SimpleNamespace(
                    returncode=0,
                    stdout="usage: server [--model MODEL] [--host HOST] [--port PORT]",
                    stderr="",
                )

            definition = RuntimeCatalogue.load_builtin().definition("mlx_lm")
            result = SubprocessRuntimeProbe(run=run).probe(definition, root)

            assert result.version == "0.31.3"
            assert result.launcher_relative == ("bin/python", "-m", "mlx_lm.server")
            assert result.supported_flags == frozenset({"--model", "--host", "--port"})
            assert all(options["shell"] is False for _, options in calls)

    def test_probes_optiq_console_script_and_rejects_failed_help(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            (root / "bin/python").touch()
            (root / "bin/optiq").touch()

            def run(argv, **_options):
                if "importlib.metadata" in argv[-1]:
                    return SimpleNamespace(returncode=0, stdout="0.3.3\n", stderr="")
                return SimpleNamespace(returncode=2, stdout="", stderr="broken")

            definition = RuntimeCatalogue.load_builtin().definition("optiq")
            with pytest.raises(ValueError, match="help probe failed"):
                SubprocessRuntimeProbe(run=run).probe(definition, root)

    def test_rejects_an_optiq_console_symlink_outside_the_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runtime"
            external_console = Path(directory) / "optiq"
            external_console.touch()
            (root / "bin").mkdir(parents=True)
            (root / "bin/python").touch()
            (root / "bin/optiq").symlink_to(external_console)

            definition = RuntimeCatalogue.load_builtin().definition("optiq")

            with pytest.raises(ValueError, match="is not in the subpath"):
                SubprocessRuntimeProbe(
                    run=lambda *_args, **_options: SimpleNamespace(
                        returncode=0, stdout="0.3.3\n", stderr=""
                    )
                ).probe(definition, root)


def _write_fake_optiq_wheel(directory: Path) -> Path:
    """Write a wheel whose only content is an `optiq` console script."""

    info = "mlx_optiq-0.0.1.dist-info"
    wheel = directory / "mlx_optiq-0.0.1-py3-none-any.whl"
    files = {
        "fake_optiq.py": "def main():\n    print('--model --host --port')\n",
        f"{info}/METADATA": "Metadata-Version: 2.1\nName: mlx-optiq\nVersion: 0.0.1\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": "[console_scripts]\noptiq = fake_optiq:main\n",
    }
    record = "".join(f"{name},,\n" for name in (*files, f"{info}/RECORD"))
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in {**files, f"{info}/RECORD": record}.items():
            archive.writestr(name, content)
    return wheel


@pytest.mark.parametrize("channel", ["tested", "custom"])
def test_console_launcher_runs_from_the_installed_path(
    channel: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = _write_fake_optiq_wheel(tmp_path)
    monkeypatch.chdir(tmp_path)  # away from this project's own uv version pin
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("UV_FIND_LINKS", str(tmp_path))
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    lock = tmp_path / "optiq.lock"
    lock.write_text(f"{wheel}\n")
    bundle = RuntimeBundle(
        bundle_id="optiq-0.0.1-test",
        runtime="optiq",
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
    root = tmp_path / "installed"

    if channel == "tested":
        installation = manager.install_tested(bundle.bundle_id, root)
    else:
        installation = manager.install_custom(
            "optiq", "0.0.1", python=sys.executable, installation_root=root
        )

    completed = subprocess.run(
        (*installation.launcher, "--help"), check=False, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr


@pytest.fixture
def installed_optiq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Install the fake OptiQ wheel from a pinned lock with the real uv."""

    _write_fake_optiq_wheel(tmp_path)
    monkeypatch.chdir(tmp_path)  # away from this project's own uv version pin
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("UV_FIND_LINKS", str(tmp_path))
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "cache"))
    lock = tmp_path / "optiq.lock"
    lock.write_text("mlx-optiq==0.0.1\n    # via a test\n")
    bundle = RuntimeBundle(
        bundle_id="optiq-0.0.1-test",
        runtime="optiq",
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
    installation = manager.install_tested(bundle.bundle_id, tmp_path / "installed")
    return manager, installation


def test_existing_installation_with_the_locked_packages_is_accepted(
    installed_optiq,
) -> None:
    manager, installation = installed_optiq

    assert (
        manager.verify_tested(installation.installation_id, installation.root.parent)
        == installation
    )


def test_existing_installation_whose_launcher_cannot_run_is_refused(
    installed_optiq,
) -> None:
    """Earlier versions left console scripts that pointed at the staging folder."""

    manager, installation = installed_optiq
    launcher = Path(installation.launcher[0])
    launcher.write_text("#!/nonexistent/.staging-old/bin/python\n")

    with pytest.raises(ValueError, match="probe command failed"):
        manager.verify_tested(installation.installation_id, installation.root.parent)


def test_existing_installation_that_differs_from_the_lock_is_refused(
    installed_optiq,
) -> None:
    manager, installation = installed_optiq
    packages = next(installation.root.glob("lib/python*/site-packages"))
    info = packages / "surprise-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: surprise\nVersion: 1.0\n"
    )

    with pytest.raises(ValueError, match="tested lock: surprise$"):
        manager.verify_tested(installation.installation_id, installation.root.parent)


def test_lock_pins_compare_by_normalized_name_and_version() -> None:
    lock = "Foo_Bar==2026.05.20 \\\n    --hash=sha256:00\n# a comment\nbaz==1.0\n"

    assert _locked_packages(lock) == {"foo-bar": "2026.5.20", "baz": "1.0"}


def test_unreadable_lock_line_is_an_error_not_a_skipped_package() -> None:
    with pytest.raises(ValueError, match="unsupported line"):
        _locked_packages("foo>=1.0\n")


def test_every_shipped_lock_can_be_compared_with_an_installation() -> None:
    for bundle in RuntimeCatalogue.load_builtin().tested_bundles:
        package = RuntimeCatalogue.load_builtin().definition(bundle.runtime).package

        locked = _locked_packages(_read_lock(bundle))

        assert locked[package] == bundle.version


class FailingFinalProbe(FakeProbe):
    def probe(self, definition, root: Path) -> RuntimeProbeResult:
        super().probe(definition, root)
        raise RuntimeError("launcher does not run")


def test_failed_probe_of_the_installed_path_leaves_nothing_behind(
    tmp_path: Path,
) -> None:
    probe = FailingFinalProbe("0.3.3", set())
    manager = RuntimeManager(
        RuntimeCatalogue.load_builtin(),
        runner=FakeRunner(),
        probe=probe,
        staging_token=lambda: "test",
    )
    root = tmp_path.resolve() / "installed"

    with pytest.raises(RuntimeError, match="launcher does not run"):
        manager.install_custom("optiq", "0.3.3", python="3.13", installation_root=root)

    assert probe.roots == [root / "optiq-0.3.3-custom"]
    assert list(root.iterdir()) == []


class TestRuntimeManager:
    def test_tested_bundle_is_installed_immutably_from_an_exact_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = root / "optiq.lock"
            lock.write_text("mlx-optiq==0.2.18 --hash=sha256:example\n")
            bundle = RuntimeBundle(
                bundle_id="optiq-0.2.18-py313-macos-arm64",
                runtime="optiq",
                version="0.2.18",
                python="3.13",
                platform="macos-arm64",
                lock_path=str(lock),
                lock_sha256=sha256(lock.read_bytes()).hexdigest(),
            )
            catalogue = RuntimeCatalogue.load_builtin(tested_bundles=(bundle,))
            runner = FakeRunner()
            probe = FakeProbe(
                "0.2.18", {"--model", "--host", "--port", "--kv-config", "--mtp"}
            )
            manager = RuntimeManager(
                catalogue,
                runner=runner,
                probe=probe,
                staging_token=lambda: "test",
            )

            installation = manager.install_tested(bundle.bundle_id, root / "installed")

            install_root = (root / "installed").resolve()
            final = install_root / bundle.bundle_id
            stage = install_root / f".{bundle.bundle_id}.staging-test"
            assert runner.calls == [
                ("uv", "venv", "--relocatable", "--python", "3.13", str(stage)),
                (
                    "uv",
                    "pip",
                    "sync",
                    "--python",
                    str(stage / "bin/python"),
                    str(lock),
                ),
            ]
            assert installation.root == final
            assert installation.launcher == (str(final / "bin/optiq"), "serve")
            assert installation.provenance == "tested"
            assert installation.bundle_id == bundle.bundle_id
            assert not stage.exists()

            with pytest.raises(FileExistsError, match="immutable installation"):
                manager.install_tested(bundle.bundle_id, root / "installed")

    def test_custom_version_is_exactly_installed_and_probed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = FakeRunner()
            probe = FakeProbe("0.3.3", {"--model", "--host", "--port"})
            manager = RuntimeManager(
                RuntimeCatalogue.load_builtin(),
                runner=runner,
                probe=probe,
                staging_token=lambda: "test",
            )

            installation = manager.install_custom(
                "optiq", "0.3.3", python="3.13", installation_root=root
            )

            install_root = root.resolve()
            final = install_root / "optiq-0.3.3-custom"
            stage = install_root / ".optiq-0.3.3-custom.staging-test"
            assert runner.calls == [
                ("uv", "venv", "--relocatable", "--python", "3.13", str(stage)),
                (
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(stage / "bin/python"),
                    "mlx-optiq==0.3.3",
                ),
            ]
            assert installation.root == final
            assert installation.provenance == "custom"

    def test_existing_custom_environment_can_be_adopted_after_probe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "external"
            root.mkdir()
            manager = RuntimeManager(
                RuntimeCatalogue.load_builtin(),
                runner=FakeRunner(),
                probe=FakeProbe("0.3.3", {"--model", "--host", "--port"}),
            )

            installation = manager.adopt_custom("optiq", root)

            assert installation.version == "0.3.3"
            assert installation.provenance == "adopted"
            assert installation.root == root.resolve()


class TestRuntimeChangePlanner:
    def test_remove_is_blocked_while_services_reference_installation(self) -> None:
        installation = RuntimeInstallation(
            installation_id="optiq-old",
            runtime="optiq",
            version="0.2.18",
            provenance="tested",
            root=Path("/runtime/old"),
            launcher=("/runtime/old/bin/optiq", "serve"),
            capabilities=frozenset(),
        )

        plan = RuntimeChangePlanner().plan_remove(
            installation, referenced_services=("coding", "memory")
        )

        assert not plan.allowed
        assert plan.referenced_services == ("coding", "memory")
        assert "reassign referenced services" in plan.steps[0]

    def test_update_and_rollback_retain_the_other_installation(self) -> None:
        current = self._installation("optiq-old", "0.2.18")
        target = self._installation("optiq-new", "0.3.3")
        planner = RuntimeChangePlanner()

        update = planner.plan_update(current, target, referenced_services=("coding",))
        rollback = planner.plan_rollback(
            target, current, referenced_services=("coding",)
        )

        assert update.allowed
        assert "retain optiq-old" in update.steps[-1]
        assert rollback.allowed
        assert "retain optiq-new" in rollback.steps[-1]

    @staticmethod
    def _installation(installation_id: str, version: str) -> RuntimeInstallation:
        return RuntimeInstallation(
            installation_id=installation_id,
            runtime="optiq",
            version=version,
            provenance="tested",
            root=Path(f"/runtime/{installation_id}"),
            launcher=(f"/runtime/{installation_id}/bin/optiq", "serve"),
            capabilities=frozenset(),
        )
