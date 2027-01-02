import tempfile
from pathlib import Path

import pytest

from mlxctl.application.dispatch import ApplicationError
from mlxctl.infrastructure.paths_v1 import resolve_paths


class TestPathsV1:
    def test_defaults_are_product_named_and_keep_desired_operational_and_logs_separate(
        self,
    ) -> None:
        paths = resolve_paths(home=Path("/Users/ivan"), environment={})

        assert paths.config_file == Path("/Users/ivan/.config/mlxctl/config.toml")
        assert paths.state_db == Path("/Users/ivan/.local/state/mlxctl/state.sqlite3")
        assert paths.control_socket == Path("/Users/ivan/.local/state/mlxctl/mlxd.sock")
        assert paths.runtime_dir == Path("/Users/ivan/.local/share/mlxctl/runtimes")
        assert paths.log_dir == Path("/Users/ivan/Library/Logs/mlxctl")

    def test_xdg_and_explicit_overrides_are_deterministic(self) -> None:
        environment = {
            "XDG_CONFIG_HOME": "/cfg",
            "XDG_STATE_HOME": "/state",
            "XDG_DATA_HOME": "/data",
            "MLXCTL_LOG_DIR": "/logs",
        }

        paths = resolve_paths(home=Path("/home/user"), environment=environment)

        assert paths.config_dir == Path("/cfg/mlxctl")
        assert paths.state_dir == Path("/state/mlxctl")
        assert paths.data_dir == Path("/data/mlxctl")
        assert paths.log_dir == Path("/logs")

    def test_prepare_creates_private_directories_without_creating_configuration(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = resolve_paths(home=Path(directory), environment={})

            paths.prepare()

            for path in (
                paths.config_dir,
                paths.state_dir,
                paths.data_dir,
                paths.runtime_dir,
                paths.log_dir,
            ):
                assert path.is_dir()
                assert path.stat().st_mode & 0o777 == 0o700
            assert not paths.config_file.exists()

    @pytest.mark.parametrize("value", ["~/foo", "data", ""])
    @pytest.mark.parametrize(
        "variable",
        [
            "MLXCTL_CONFIG_DIR",
            "MLXCTL_STATE_DIR",
            "MLXCTL_DATA_DIR",
            "MLXCTL_LOG_DIR",
            "XDG_CONFIG_HOME",
            "XDG_STATE_HOME",
            "XDG_DATA_HOME",
        ],
    )
    def test_removal_refuses_a_folder_that_is_not_absolute(
        self, variable: str, value: str
    ) -> None:
        paths = resolve_paths(home=Path("/home/user"), environment={variable: value})

        with pytest.raises(ApplicationError) as raised:
            paths.require_removable()

        assert f"because {variable} is not set to a full path" in raised.value.message
        assert "changed nothing" in raised.value.message

    def test_removal_names_the_variable_that_the_path_came_from(self) -> None:
        environment = {
            "XDG_CONFIG_HOME": "ignored",
            "MLXCTL_CONFIG_DIR": "/config",
            "XDG_STATE_HOME": "/ignored",
            "MLXCTL_STATE_DIR": "state",
            "XDG_DATA_HOME": "data",
        }
        paths = resolve_paths(home=Path("/home/user"), environment=environment)

        with pytest.raises(ApplicationError) as raised:
            paths.require_removable()

        assert "MLXCTL_STATE_DIR and XDG_DATA_HOME are not" in raised.value.message

    def test_removal_accepts_defaults_and_absolute_overrides(self) -> None:
        for environment in (
            {},
            {"MLXCTL_DATA_DIR": "/data", "XDG_STATE_HOME": "/state"},
        ):
            resolve_paths(
                home=Path("/home/user"), environment=environment
            ).require_removable()
