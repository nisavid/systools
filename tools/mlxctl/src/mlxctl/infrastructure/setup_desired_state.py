"""What guided setup reads from, and writes to, desired state."""

from __future__ import annotations

from mlxctl.application.config_schema import MlxctlConfig, validate_config
from mlxctl.application.setup import ExactSetupSelection, InstalledArtifacts
from mlxctl.infrastructure.config_store import ConfigStore
from mlxctl.infrastructure.runtime_supply import RuntimeCatalogue, TestedRuntimeBundle


class SetupDesiredState:
    """Relate an exact setup selection to the current desired state."""

    def __init__(
        self,
        config_store: ConfigStore[MlxctlConfig],
        runtime_catalogue: RuntimeCatalogue,
    ) -> None:
        self._config_store = config_store
        self._runtime_catalogue = runtime_catalogue

    def installed(self, selection: ExactSetupSelection) -> InstalledArtifacts:
        """Report which of the selection's downloads are already registered."""

        config = (
            self._config_store.load().value
            if self._config_store.exists
            else validate_config({"schema_version": 1})
        )
        bundle = self._bundle(selection)
        runtime = config.runtimes.get(bundle.bundle_id) if bundle else None
        return InstalledArtifacts(
            runtime=runtime is not None and runtime.provenance == "tested",
            model=any(
                model.provenance == "cached"
                and model.revision.repository == selection.model_repository
                and model.revision.revision == selection.model_revision
                for model in config.models.values()
            ),
        )

    def _bundle(self, selection: ExactSetupSelection) -> TestedRuntimeBundle | None:
        return next(
            (
                bundle
                for bundle in self._runtime_catalogue.tested_bundles
                if bundle.runtime == selection.runtime_name
                and bundle.version == selection.runtime_version
                and f"sha256:{bundle.lock_sha256}" == selection.runtime_lock_digest
            ),
            None,
        )
