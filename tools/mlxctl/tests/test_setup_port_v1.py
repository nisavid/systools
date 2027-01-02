import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from mlxctl.application.dispatch import ApplicationError
from mlxctl.application.setup import (
    CapacityProfile,
    ExactSetupSelection,
    InstalledArtifacts,
    OwnedPath,
    RecommendedProfile,
    RemovalInventory,
    RemovedFolder,
    SetupPlanner,
    SetupPreflight,
    StayingItems,
)
from mlxctl.infrastructure.setup_port import (
    OperationalSetupEvidenceStore,
    SetupOperationPort,
)
from mlxctl.infrastructure.state_store import OperationalStateStore

GIB = 1024**3


STAYS = StayingItems(
    "~/Library/Logs", 1, (".DS_Store",), "mlxctl does not recognize it."
)


class FakeOwner:
    def __init__(self, results=None, *, fail=None):
        self.calls = []
        self.results = dict(results or {})
        self.fail = fail

    def execute(self, operation, parameters):
        self.calls.append((operation, dict(parameters)))
        if operation == self.fail:
            raise RuntimeError(f"{operation} interrupted")
        result = self.results.get(operation, {})
        return dict(result(parameters) if callable(result) else result)


class FakeEvidenceStore:
    def __init__(self):
        self.items = []

    def load(self):
        return tuple(self.items)

    def record(self, evidence):
        self.items.append(evidence)


def started(state, matches=True):
    return {"run": {"state": state}, "matches_configuration": matches}


class FakeDesiredState:
    """Desired state that nobody else changes; the real one has its own tests."""

    runtime_id = "optiq-0.3.3-tested"
    accepted_risks = ("remote_code",)
    identity: Mapping[str, object] = {"config_revision": None}
    changes = ()

    def installed(self, selection):
        return InstalledArtifacts()

    def review(self, plan, material):
        return self

    def guard(self, *, finished=False):
        pass

    def require_gateway(self):
        pass

    def confirm(self, operation, parameters):
        return {**parameters, "confirmed": True, "plan_fingerprint": "reviewed"}

    def written(self, step_id, result, client=""):
        pass


class FakeOperationalState:
    def __init__(self):
        self.rows = []

    def put_snapshot(self, snapshot):
        self.rows.append(dict(snapshot))
        return dict(snapshot)

    def snapshots(self, kind):
        return tuple(row for row in self.rows if row["kind"] == kind)


def selection(*, revision="2" * 40, trust=()):
    return ExactSetupSelection(
        runtime_name="optiq",
        runtime_version="0.3.3",
        runtime_lock_digest="sha256:" + "a" * 64,
        model_repository="mlx-community/Qwen-OptiQ-4bit",
        model_revision=revision,
        trust_grants=trust,
        service_name="coding",
        model_alias="qwen-optiq",
        service_route="engineering",
        activation="supervisor",
        pinned=True,
        service_options={
            "kv_config": "kv_config.json",
            "mtp": True,
            "runtime": {"draft_tokens": 4},
        },
        gateway_endpoint="http://127.0.0.1:8766/v1",
        clients=("codex", "hindsight"),
        client_options={"hindsight": {"profile": "default"}},
        sampling_profiles={
            "coding": {"temperature": 0.0, "top_p": 0.95},
            "reflect": {"temperature": 0.9, "top_p": 0.95},
        },
        context_window=32768,
    )


def step_states(preview: Mapping[str, object]) -> dict[str, str]:
    steps = cast(Sequence[Mapping[str, str]], preview["steps"])
    return {step["id"]: step["state"] for step in steps}


class TestSetupOperationPort:
    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path):
        self.root = tmp_path
        compact = RecommendedProfile("compact", 16 * GIB, selection(revision="1" * 40))
        workstation = RecommendedProfile("workstation", 64 * GIB, selection())
        capacities = (
            CapacityProfile(
                "balanced",
                "Balanced",
                131_072,
                6,
                5_737_807_872,
                2 * GIB,
                "Parallel work.",
            ),
            CapacityProfile(
                "long-context",
                "Long context",
                196_608,
                4,
                5_737_807_872,
                2 * GIB,
                "Larger requests.",
            ),
        )
        self.planner = SetupPlanner(
            (compact, workstation),
            capacity_profiles=capacities,
        )
        self.facts = SetupPreflight("darwin", "arm64", 96 * GIB, 500 * GIB, True)
        self.runtime = FakeOwner(
            {
                "runtime.install": {
                    "installation_id": "optiq-0.3.3-tested",
                    "runtime": "optiq",
                    "version": "0.3.3",
                    "provenance": "tested",
                    "bundle_id": "optiq-0.3.3-py3.13-macos-arm64",
                    "lock_sha256": "a" * 64,
                }
            }
        )
        self.model = FakeOwner(
            {
                "model.install": {
                    "installation_id": "qwen-optiq@" + "2" * 40,
                    "alias": "coding",
                    "revision": "2" * 40,
                }
            }
        )
        self.config = FakeOwner()
        self.clients = FakeOwner()
        self.supervisor = FakeOwner({"service.start": started("ready")})
        self.verifier = FakeOwner(
            {"verify.request": {"ok": True, "text_in": "content"}}
        )
        self.evidence = FakeEvidenceStore()
        self.desired_state = FakeDesiredState()
        self.inventory = RemovalInventory(
            running_services=("coding",),
            registered=True,
            client_integrations=("codex", "hindsight"),
            product_owned_paths=("~/.config/mlxctl", "~/.local/state/mlxctl"),
            product_owned_bytes=2 * GIB,
            shared_cache_paths=("~/.cache/huggingface/hub/models--qwen",),
            shared_cache_bytes=40 * GIB,
            unrelated_settings=("Codex theme", "Hindsight bank ID"),
            removes=(
                RemovedFolder(
                    "~/.config/mlxctl", (OwnedPath("~/.config/mlxctl/config.toml", 9),)
                ),
            ),
            stays=(STAYS,),
        )

    def port(self, *, model=None, facts=None, evidence=None):
        return SetupOperationPort(
            self.planner,
            preflight=lambda offline: (
                facts
                or SetupPreflight(
                    self.facts.platform,
                    self.facts.machine,
                    self.facts.memory_bytes,
                    self.facts.disk_free_bytes,
                    self.facts.online and not offline,
                )
            ),
            runtime=self.runtime,
            model=model or self.model,
            config=self.config,
            clients=self.clients,
            supervisor=self.supervisor,
            verifier=self.verifier,
            evidence=evidence or self.evidence,
            removal_inventory=lambda: self.inventory,
            kept_after_removal=lambda: (),
            desired_state=self.desired_state,
            sleep=lambda _seconds: None,
        )

    def test_preview_is_exact_machine_aware_editable_and_side_effect_free(self):
        preview = self.port().preview({"profile": "recommended"})

        assert preview["state"] == "review_required"
        assert preview["profile"] == "workstation"
        assert preview["editable"]
        assert isinstance(preview["selection"], Mapping)
        assert preview["selection"]["runtime"] == "optiq==0.3.3"
        assert preview["selection"]["model_revision"] == "2" * 40
        assert preview["selection"]["model_alias"] == "qwen-optiq"
        assert preview["selection"]["service_route"] == "engineering"
        assert (
            preview["selection"]["client_options"]["hindsight"]["profile"] == "default"
        )
        assert preview["selection"]["activation"] == "supervisor"
        assert preview["selection"]["pinned"]
        assert preview["selection"]["service_options"]["mtp"]
        assert isinstance(preview["plan_fingerprint"], (list, tuple, Mapping, str))
        assert len(preview["plan_fingerprint"]) == 64
        assert isinstance(preview["steps"], (list, tuple))
        assert preview["steps"][-1]["id"] == "verify.request"
        assert (
            self.runtime.calls
            + self.model.calls
            + self.config.calls
            + self.clients.calls
            + self.supervisor.calls
        ) == []

    def test_changing_free_disk_does_not_change_the_reviewed_plan(self):
        preview = self.port().preview({})
        busier = replace(self.facts, disk_free_bytes=self.facts.disk_free_bytes - 1)

        result = self.port(facts=busier).execute(
            "setup",
            {"confirmed": True, "plan_fingerprint": preview["plan_fingerprint"]},
        )

        assert result["state"] == "complete"

    def test_disk_that_runs_short_after_review_stops_setup_before_any_change(self):
        self.planner = SetupPlanner(
            (
                RecommendedProfile(
                    "workstation", 64 * GIB, selection(), minimum_disk_bytes=24 * GIB
                ),
            )
        )
        preview = self.port().preview({})
        short = replace(self.facts, disk_free_bytes=24 * GIB - 1)

        with pytest.raises(ApplicationError, match="free disk"):
            self.port(facts=short).execute(
                "setup",
                {"confirmed": True, "plan_fingerprint": preview["plan_fingerprint"]},
            )

        assert self.config.calls + self.supervisor.calls + self.runtime.calls == []

    def test_plan_says_when_a_models_disk_need_is_not_checked(self):
        known = self.port().preview({})
        unknown = self.port().preview({"selection": selection(revision="9" * 40)})

        assert known["disk"] == {
            "required_bytes": 0,
            "description": "At least 0.0 GiB of free disk is required.",
        }
        assert unknown["disk"] == {
            "required_bytes": None,
            "description": (
                "Not checked: mlxctl does not know how much disk this model needs."
            ),
        }
        steps = cast(Sequence[Mapping[str, Mapping[str, object]]], unknown["steps"])
        assert steps[0]["inputs"]["minimum_disk_bytes"] == "not checked"

    def test_capacity_choice_is_discoverable_and_changes_plan_identity(self):
        baseline = self.port().preview({})
        selected = self.port().preview({"capacity": "long-context"})

        assert "capacity" in selected
        assert isinstance(selected["capacity"], Mapping)
        assert selected["capacity"]["profile"] == "long-context"
        assert selected["capacity"]["context_window"] == 196_608
        assert selected["capacity"]["max_concurrent"] == 4
        assert "simultaneous inference requests" in selected["capacity"]["note"]
        assert baseline["plan_fingerprint"] != selected["plan_fingerprint"]

    def test_confirmed_exact_plan_orchestrates_owners_and_persists_evidence(self):
        port = self.port()
        preview = port.preview({})

        result = port.execute(
            "setup",
            {
                "confirmed": True,
                "plan_fingerprint": preview["plan_fingerprint"],
            },
        )

        assert result["state"] == "complete"
        assert self.runtime.calls[0] == (
            "runtime.install",
            {
                "runtime": "optiq",
                "channel": "tested",
                "expected_version": "0.3.3",
                "expected_lock_digest": "a" * 64,
                "accept_existing": True,
                "confirmed": True,
            },
        )
        assert self.model.calls[0][0] == "model.install"
        assert self.model.calls[0][1]["revision"] == "2" * 40
        assert self.model.calls[0][1]["alias"] == "qwen-optiq"
        service = next(
            call for call in self.config.calls if call[0] == "service.create"
        )
        assert service[1]["resource"] == "coding"
        assert service[1]["runtime"] == "optiq-0.3.3-tested"
        assert service[1]["model_alias"] == "qwen-optiq"
        assert service[1]["route"] == "engineering"
        assert service[1]["activation"] == "supervisor"
        assert service[1]["pinned"]
        assert service[1]["options"] == {
            "kv_config": "kv_config.json",
            "mtp": True,
            "runtime": {"draft_tokens": 4},
        }
        assert self.supervisor.calls[0][0] == "supervisor.start"
        assert self.supervisor.calls[-1] == ("service.start", {"resource": "coding"})
        assert self.verifier.calls[-1][0] == "verify.request"
        assert self.verifier.calls[-1][1]["model"] == "engineering"
        assert {call[1]["service"] for call in self.clients.calls} == {"coding"}
        assert [
            item.step_id for item in self.evidence.items if item.state == "complete"
        ] == list(step_states(preview))[:-2]
        assert isinstance(result["evidence"], list)
        assert json.loads(result["evidence"][-1]["detail"]) == {
            "result": {"ok": True, "text_in": "content"}
        }

    def test_editing_service_identity_or_options_changes_plan_identity(self):
        port = self.port()
        baseline = port.preview({})
        route = port.preview({"service_route": "assistant"})
        options = port.preview(
            {"service_options": {"kv_config": "kv_config.json", "mtp": False}}
        )

        assert baseline["plan_fingerprint"] != route["plan_fingerprint"]
        assert baseline["plan_fingerprint"] != options["plan_fingerprint"]

    def test_explicit_revision_scoped_trust_is_applied_but_never_inferred(self):
        trusted = selection(trust=("remote_code",))
        preview = self.port().preview({"selection": trusted})
        self.port().execute(
            "setup",
            {
                "selection": trusted,
                "confirmed": True,
                "plan_fingerprint": preview["plan_fingerprint"],
            },
        )

        trust = next(call for call in self.config.calls if call[0] == "model.trust")
        assert trust[1]["accepted_risks"] == ("remote_code",)
        assert trust[1]["revision"] == "2" * 40

    def _run(self, selected=None, **port):
        parameters = {"selection": selected or selection()}
        preview = self.port(**port).preview(parameters)
        return preview, lambda: self.port(**port).execute(
            "setup",
            {
                **parameters,
                "confirmed": True,
                "plan_fingerprint": preview["plan_fingerprint"],
            },
        )

    def test_trust_is_its_own_step_after_the_model_is_installed(self):
        """A trust step that fails does not repeat the model download."""

        trusted = selection(trust=("remote_code",))
        self.config = FakeOwner(fail="model.trust")
        preview, run = self._run(trusted)
        steps = list(step_states(preview))
        assert steps.index("model.trust") == steps.index("model.install") + 1
        assert steps.index("model.trust") < steps.index("service.configure")
        with pytest.raises(ApplicationError, match=r"model\.trust"):
            run()

        self.config = FakeOwner()
        preview, run = self._run(trusted)
        assert step_states(preview)["model.install"] == "complete"
        assert step_states(preview)["model.trust"] == "ready"
        assert run()["state"] == "complete"
        assert len(self.model.calls) == 1

    def test_trust_does_not_carry_over_to_another_runtime(self):
        trusted = selection(trust=("remote_code",))
        _preview, run = self._run(trusted)
        run()
        assert step_states(self._run(trusted)[0])["model.trust"] == "complete"

        for changed in (
            replace(trusted, runtime_version="0.3.4"),
            replace(trusted, runtime_lock_digest="sha256:" + "c" * 64),
        ):
            preview, _run = self._run(changed)
            assert step_states(preview)["model.trust"] == "ready"
            assert step_states(preview)["model.install"] == "complete"

    @pytest.mark.parametrize("state", ["rejected", "failed", "stopping"])
    def test_setup_fails_when_the_service_does_not_become_ready(self, state):
        self.supervisor = FakeOwner(
            {"service.start": {"run": {"state": state, "error": "not enough memory"}}}
        )
        _preview, run = self._run()

        with pytest.raises(ApplicationError) as raised:
            run()

        assert raised.value.code == "setup_interrupted"
        assert f"its run is {state}: not enough memory" in raised.value.message
        assert "mlxctl service logs coding" in raised.value.next_actions
        assert self.verifier.calls == []
        assert step_states(self._run()[0])["service.start"] == "ready"

    @pytest.mark.parametrize(
        ("states", "starts"),
        [(["starting", "starting", "ready"], 3), (["starting"] * 500, 120)],
    )
    def test_setup_waits_a_bounded_time_for_a_run_that_is_starting(
        self, states, starts
    ):
        remaining = iter(states)
        self.supervisor = FakeOwner(
            {"service.start": lambda _parameters: started(next(remaining))}
        )
        _preview, run = self._run()

        if states[-1] == "ready":
            assert run()["state"] == "complete"
        else:
            with pytest.raises(ApplicationError, match="its run is starting"):
                run()

        calls = [name for name, _parameters in self.supervisor.calls]
        assert calls.count("service.start") == starts

    @pytest.mark.parametrize(
        ("matches", "starts", "message"),
        [
            (False, 120, "still runs with an earlier configuration"),
            (None, 1, "run `mlxctl service restart coding` first"),
        ],
    )
    def test_setup_does_not_accept_a_run_with_another_configuration(
        self, matches, starts, message
    ):
        self.supervisor = FakeOwner({"service.start": started("ready", matches)})
        _preview, run = self._run()

        with pytest.raises(ApplicationError, match=message):
            run()

        calls = [name for name, _parameters in self.supervisor.calls]
        assert calls.count("service.start") == starts
        assert self.verifier.calls == []

    @pytest.mark.parametrize("state", ["starting", "ready", "unhealthy", "rejected"])
    @pytest.mark.parametrize(
        ("unusable", "code"),
        [
            ("model", "model_unusable"),
            ("runtime", "runtime_unusable"),
            ("", "setup_interrupted"),
        ],
    )
    def test_setup_stops_at_once_when_the_launch_cannot_be_prepared(
        self, state, unusable, code
    ):
        problem = {"reason": "the real reason", "unusable": unusable}
        result = {**started(state, None), "launch_problem": problem}
        self.supervisor = FakeOwner({"service.start": result})
        _preview, run = self._run()

        with pytest.raises(ApplicationError, match="the real reason") as raised:
            run()

        assert raised.value.code == code
        calls = [name for name, _parameters in self.supervisor.calls]
        assert calls.count("service.start") == 1
        assert self.verifier.calls == []

    @pytest.mark.parametrize("result", [{"ok": True}, {"ok": False}])
    def test_setup_fails_when_the_first_request_generates_nothing(self, result):
        self.verifier = FakeOwner({"verify.request": result})
        _preview, run = self._run()

        with pytest.raises(ApplicationError, match="no generated text") as raised:
            run()

        assert raised.value.code == "setup_interrupted"

    def test_interrupted_setup_says_how_to_continue(self):
        self.model = FakeOwner(fail="model.install")
        _preview, run = self._run()

        with pytest.raises(ApplicationError) as raised:
            run()

        assert "Run the same setup command again" in raised.value.message
        assert raised.value.next_actions[0] == "mlxctl setup"

    def test_unusable_registered_runtime_names_the_repair_commands(self):
        def unusable(_parameters):
            raise ApplicationError("runtime_unusable", "its launcher cannot run")

        self.runtime = FakeOwner({"runtime.install": unusable})
        _preview, run = self._run()

        with pytest.raises(ApplicationError) as raised:
            run()

        assert raised.value.code == "runtime_unusable"
        assert "its launcher cannot run" in raised.value.message
        readme = (Path(__file__).parents[1] / "README.md").read_text()
        assert "### An OptiQ service that cannot start" in readme
        commands = raised.value.next_actions
        assert commands[-1] == "mlxctl setup"
        for command in commands[:-1]:
            # The README names the tested installation this fake stands in for.
            shipped = command.replace("0.3.3-tested", "0.3.3-py313-macos-arm64")
            assert f"\n{shipped}\n" in readme

    def test_client_files_are_not_copied_into_results_or_evidence(self):
        self.clients = FakeOwner(
            {
                "client.configure": {
                    "preview": [{"path": ["model"], "before": "private", "after": "x"}],
                    "result": {
                        "changed": True,
                        "changes": [
                            {"path": ["model"], "before": "private", "after": "x"}
                        ],
                        "backup_path": Path("/home/someone/backup"),
                        "manifest_path": Path("/home/someone/manifest"),
                    },
                }
            }
        )
        _preview, run = self._run()

        result = run()

        json.dumps(result)
        configured = {"changed": True, "changes": [["model"]]}
        assert isinstance(result["results"], Mapping)
        assert result["results"]["client.configure"] == {
            "codex": configured,
            "hindsight": configured,
        }
        assert "private" not in "".join(item.detail for item in self.evidence.items)

    def test_missing_or_changed_plan_fingerprint_never_mutates(self):
        port = self.port()
        review = port.execute("setup", {"confirmed": True})
        assert review["state"] == "review_required"

        with pytest.raises(ApplicationError) as raised:
            port.execute(
                "setup",
                {"confirmed": True, "plan_fingerprint": "0" * 64},
            )

        assert raised.value.code == "plan_changed"
        assert self.runtime.calls == []

    def test_expert_setup_requires_every_exact_identity_field(self) -> None:
        port = self.port()

        with pytest.raises(ApplicationError, match="expert setup requires"):
            port.preview({"profile": "expert", "model_repository": "acme/model"})

        preview = port.preview(
            {
                "profile": "expert",
                "runtime_name": "optiq",
                "runtime_version": "0.3.3",
                "runtime_lock_digest": "sha256:" + "a" * 64,
                "model_repository": "acme/model",
                "model_revision": "3" * 40,
                "trust_grants": (),
                "service_name": "assistant",
                "gateway_endpoint": "http://127.0.0.1:8766/v1",
            }
        )
        assert preview["profile"] == "custom"
        assert isinstance(preview["selection"], Mapping)
        assert preview["selection"]["service_name"] == "assistant"

    def test_resume_reuses_durable_runtime_evidence_after_interruption(self):
        failing_model = FakeOwner(fail="model.install")
        port = self.port(model=failing_model)
        preview = port.preview({})
        with pytest.raises(ApplicationError) as raised:
            port.execute(
                "setup",
                {
                    "confirmed": True,
                    "plan_fingerprint": preview["plan_fingerprint"],
                },
            )
        assert raised.value.code == "setup_interrupted"
        assert [
            item.step_id for item in self.evidence.items if item.state == "complete"
        ] == [
            "preflight",
            "gateway.configure",
            "supervisor.activate",
            "runtime.install",
        ]

        resumed = self.port()
        resumed_preview = resumed.preview({})
        resumed.execute(
            "setup",
            {
                "confirmed": True,
                "plan_fingerprint": resumed_preview["plan_fingerprint"],
            },
        )

        assert len(self.runtime.calls) == 1
        assert self.model.calls[0][0] == "model.install"

    def test_returning_to_earlier_choices_uses_the_results_of_those_choices(self):
        """Choose A, then B, then A: A's steps run again, with A's results."""

        other = replace(
            selection(),
            runtime_name="mlx_lm",
            runtime_version="0.31.3",
            runtime_lock_digest="sha256:" + "b" * 64,
            service_options={},
        )
        installs = []

        def install(parameters):
            runtime = parameters["runtime"]
            installs.append(runtime)
            return {
                # Each installation differs, so a stale result is recognizable.
                "installation_id": f"{runtime}-{len(installs)}",
                "runtime": runtime,
                "version": parameters["expected_version"],
                "provenance": "tested",
                "bundle_id": f"{runtime}-bundle",
                "lock_sha256": parameters["expected_lock_digest"],
            }

        self.runtime = FakeOwner({"runtime.install": install})
        evidence = OperationalSetupEvidenceStore(
            OperationalStateStore(self.root / "state.sqlite3")
        )
        owners = {
            "runtime.install": lambda: self.runtime.calls,
            "model.install": lambda: self.model.calls,
            "service.configure": lambda: [
                call for call in self.config.calls if call[0] == "service.create"
            ],
            "service.start": lambda: [
                call for call in self.supervisor.calls if call[0] == "service.start"
            ],
        }
        runtimes = []

        for choice in (selection(), other, selection()):
            port = self.port(evidence=evidence)
            preview = port.preview({"selection": choice})
            before = {step: len(calls()) for step, calls in owners.items()}
            result = port.execute(
                "setup",
                {
                    "selection": choice,
                    "confirmed": True,
                    "plan_fingerprint": preview["plan_fingerprint"],
                },
            )

            ready = [
                step for step, state in step_states(preview).items() if state == "ready"
            ]
            assert isinstance(result["results"], Mapping)
            assert list(result["results"]) == ready
            for step, calls in owners.items():
                assert len(calls()) - before[step] == (step in ready), step
            runtimes.append(owners["service.configure"]()[-1][1]["runtime"])

        assert runtimes == ["optiq-1", "mlx_lm-2", "optiq-3"]
        rerun = self.port(evidence=evidence).preview({"selection": selection()})
        ready = [step for step, state in step_states(rerun).items() if state == "ready"]
        assert ready == ["service.start", "verify.request"]

    def test_offline_missing_artifacts_block_before_any_owner_runs(self):
        port = self.port()
        preview = port.preview({"offline": True})
        assert isinstance(preview["steps"], (list, tuple))
        runtime = next(
            step for step in preview["steps"] if step["id"] == "runtime.install"
        )
        assert runtime["state"] == "blocked"

        with pytest.raises(ApplicationError) as raised:
            port.execute(
                "setup",
                {
                    "offline": True,
                    "confirmed": True,
                    "plan_fingerprint": preview["plan_fingerprint"],
                },
            )

        assert raised.value.code == "offline_blocked"
        assert self.runtime.calls == []

    def test_removal_plan_retains_shared_cache_and_unrelated_settings(self):
        port = self.port()
        preview = port.preview_removal()

        assert preview["state"] == "review_required"
        assert preview["retained_paths"] == list(self.inventory.shared_cache_paths)
        assert preview["retained_settings"] == list(self.inventory.unrelated_settings)
        assert preview["removes"] == [
            {
                "folder": "~/.config/mlxctl",
                "items": [{"path": "~/.config/mlxctl/config.toml", "bytes": 9}],
                "folder_deleted": "only if empty",
            }
        ]
        assert preview["stays"] == [
            {
                "folder": "~/Library/Logs",
                "count": 1,
                "names": (".DS_Store",),
                "reason": "mlxctl does not recognize it.",
            }
        ]
        assert self.supervisor.calls + self.clients.calls + self.config.calls == []

        result = port.remove(
            {
                "confirmed": True,
                "plan_fingerprint": preview["plan_fingerprint"],
            }
        )

        assert result["state"] == "complete"
        assert [call[0] for call in self.supervisor.calls] == [
            "service.drain",
            "service.stop",
            "supervisor.unregister",
        ]
        assert [call[0] for call in self.clients.calls] == [
            "client.remove",
            "client.remove",
        ]
        state_remove = next(
            call for call in self.config.calls if call[0] == "state.remove"
        )
        assert state_remove[1]["paths"] == self.inventory.product_owned_paths
        assert result["stays"] == []  # the step says what is left by then
        assert self.inventory.shared_cache_paths[0] not in state_remove[1]["paths"]

    def test_removal_result_repeats_what_is_left(self):
        left = {"folder": "/logs", "count": 1, "names": ["mine"], "reason": "why"}
        self.config = FakeOwner({"state.remove": {"ok": True, "stays": [left]}})
        port = self.port()
        preview = port.preview_removal()

        result = port.remove(
            {"confirmed": True, "plan_fingerprint": preview["plan_fingerprint"]}
        )

        assert result["stays"] == [left]
        assert "stays" not in cast(dict, result["results"])["state.remove"]

    def test_removal_goes_ahead_when_only_what_is_not_confirmed_changed(self):
        port = self.port()
        preview = port.preview_removal()
        assert preview["freed_bytes_estimate"] == 2 * GIB
        assert preview["retained_bytes_estimate"] == 40 * GIB

        self.inventory = replace(
            self.inventory,
            product_owned_bytes=2 * GIB + 1,
            shared_cache_bytes=41 * GIB,
            removes=(),
            stays=(STAYS, replace(STAYS, folder="~/.config/mlxctl")),
        )
        result = port.remove(
            {"confirmed": True, "plan_fingerprint": preview["plan_fingerprint"]}
        )

        assert result["state"] == "complete"
        assert result["freed_bytes_estimate"] == 2 * GIB + 1
        assert result["retained_bytes_estimate"] == 41 * GIB

    @pytest.mark.parametrize(
        "change",
        [
            {"registered": False},
            {"running_services": ("coding", "chat")},
            {"product_owned_paths": ("~/.config/mlxctl", "~/elsewhere")},
            {"references": {"~/.local/state/mlxctl": ("coding",)}},
            {"shared_cache_paths": ("~/.cache/huggingface/hub/models--other",)},
            {"unrelated_settings": ("Codex theme",)},
        ],
        ids=lambda change: next(iter(change)),
    )
    def test_removal_refuses_a_plan_that_changed_after_the_preview(self, change):
        port = self.port()
        preview = port.preview_removal()

        self.inventory = replace(self.inventory, **change)
        with pytest.raises(ApplicationError) as raised:
            port.remove(
                {"confirmed": True, "plan_fingerprint": preview["plan_fingerprint"]}
            )

        assert raised.value.code == "plan_changed"
        assert self.supervisor.calls + self.clients.calls + self.config.calls == []

    def _remove(self, port, *, fails=False):
        preview = port.preview_removal()
        request = {
            "confirmed": True,
            "plan_fingerprint": preview["plan_fingerprint"],
        }
        for owner in (self.supervisor, self.clients, self.config):
            owner.calls.clear()
        if fails:
            with pytest.raises(ApplicationError) as raised:
                port.remove(request)
            assert raised.value.code == "removal_interrupted"
        else:
            assert port.remove(request)["state"] == "complete"
        calls = self.supervisor.calls + self.clients.calls + self.config.calls
        return list(step_states(preview)), [name for name, _parameters in calls]

    def _machine_that_fails_to_remove_its_client(self):
        """Make each removal step change what the next inventory reports."""

        everything = RemovalInventory(
            running_services=("coding",),
            registered=True,
            client_integrations=("codex",),
            product_owned_paths=("/state",),
        )
        self.inventory = everything

        def now(**changes):
            def handle(_parameters):
                self.inventory = replace(self.inventory, **changes)
                return {"ok": True}

            return handle

        def client_remove(_parameters):
            raise RuntimeError("the client's settings are locked")

        self.supervisor = FakeOwner(
            {
                "service.stop": now(running_services=()),
                "supervisor.unregister": now(registered=False),
            }
        )
        self.clients = FakeOwner({"client.remove": client_remove})
        self.config = FakeOwner({"state.remove": now(product_owned_paths=())})
        return everything, now(client_integrations=())

    def test_removal_after_setting_up_again_stops_everything_before_deleting(self):
        everything, client_removed = self._machine_that_fails_to_remove_its_client()
        stopping = ["service.drain", "service.stop", "supervisor.unregister"]

        planned, ran = self._remove(self.port(), fails=True)
        assert planned == [*stopping, "client.remove", "state.remove"]
        assert ran == [*stopping, "client.remove"]

        self.inventory = everything  # setup ran again
        self.clients.results["client.remove"] = client_removed
        planned, ran = self._remove(self.port())

        assert ran == planned == [*stopping, "client.remove", "state.remove"]

    def test_interrupted_removal_finishes_when_it_is_run_again(self):
        _everything, client_removed = self._machine_that_fails_to_remove_its_client()
        self._remove(self.port(), fails=True)

        self.clients.results["client.remove"] = client_removed
        planned, ran = self._remove(self.port())

        assert ran == planned == ["client.remove", "state.remove"]
        assert self.port().preview_removal()["steps"] == []

    def test_removal_does_not_read_or_write_records_of_earlier_removals(self):
        state = OperationalStateStore(self.root / "state.sqlite3")
        for step in self.planner.plan_removal(self.inventory).steps:
            state.put_snapshot(  # as earlier versions saved them
                {
                    "kind": "removal_evidence",
                    "id": step.id,
                    "version": step.fingerprint,
                    "state": "complete",
                    "detail": "",
                }
            )
        before = state.snapshots()

        planned, ran = self._remove(
            self.port(evidence=OperationalSetupEvidenceStore(state))
        )

        assert list(dict.fromkeys(ran)) == planned
        added = state.snapshots()[len(before) :]
        assert [(item["kind"], item["id"], item["state"]) for item in added] == [
            ("setup_evidence", "supervisor.activate", "ready"),
            ("setup_evidence", "client.configure", "ready"),
            *(
                ("setup_evidence", step, "ready")
                for step in (
                    "gateway.configure",
                    "supervisor.activate",
                    "runtime.install",
                    "model.install",
                    "model.trust",
                    "service.configure",
                    "client.configure",
                )
            ),
        ]

    def test_operational_evidence_adapter_round_trips_content_free_evidence(self):
        state = FakeOperationalState()
        evidence = OperationalSetupEvidenceStore(state)
        port = self.port()
        plan = port.preview({})
        first = self.planner.plan(self.facts).steps[0]

        from mlxctl.application.setup import SetupEvidence

        evidence.record(SetupEvidence.complete(first, json.dumps({"ok": True})))

        restored = evidence.load()
        assert restored[0].step_id == "preflight"
        assert restored[0].fingerprint == first.fingerprint
        assert state.rows[0]["kind"] == "setup_evidence"
        assert "prompt" not in json.dumps(state.rows[0])
        assert isinstance(plan["plan_fingerprint"], (list, tuple, Mapping, str))
        assert len(plan["plan_fingerprint"]) == 64
