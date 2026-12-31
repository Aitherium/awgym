"""Hardening tests for awgym: CLI flags, LeWM TLS, /gym/wm/* shapes, trainer ctx, action bounds."""

from __future__ import annotations

import contextlib
import importlib
import ssl
from pathlib import Path
from typing import Any

from awgym import cli
from awgym.envs.games import GameInfo
from awgym.gym.orchestrator import Transition
from awgym.solver.leader import _parse_actions
from awgym.wm.lewm_client import LeWMClient
from awgym.wm.trainer import Trainer
from fastapi.testclient import TestClient


def test_lewm_client_verify_defaults_true_and_uses_ssl_context(tmp_path: Path) -> None:
    c_default = LeWMClient(base="https://127.0.0.1:8197", ca="")
    assert c_default._verify() is True

    c_false = LeWMClient(base="https://127.0.0.1:8197", ca=False)
    assert c_false._verify() is False

    # Passing an existing empty file raises SSLError when creating SSLContext,
    # proving SSLContext creation is used instead of deprecated string verify.
    empty_ca = tmp_path / "empty.pem"
    empty_ca.write_text("", encoding="utf-8")
    c_file = LeWMClient(base="https://127.0.0.1:8197", ca=str(empty_ca))
    with contextlib.suppress(ssl.SSLError):
        ctx = c_file._verify()
        assert isinstance(ctx, ssl.SSLContext)


def test_cmd_score_forwards_base_and_ca(monkeypatch: Any) -> None:
    seen: list[list[str]] = []
    import awgym.evals.score_awgym as score_mod

    monkeypatch.setattr(score_mod, "main", lambda argv=None: (seen.append(list(argv or [])), 0)[1])
    args = cli.get_parser().parse_args(
        ["score", "--strict", "--base", "https://127.0.0.1:9999", "--ca", "/tmp/ca.pem"]
    )
    rc = cli.cmd_score(args)
    assert rc == 0
    assert seen == [["--strict", "--base", "https://127.0.0.1:9999", "--ca", "/tmp/ca.pem"]]


def test_trainer_eval_surprise_omits_string_ctx(monkeypatch: Any) -> None:
    seen_calls: list[dict[str, Any]] = []

    class _Client:
        def surprise(self, grid: list, action: int, next_grid: list, **kwargs: Any) -> float:
            seen_calls.append({"action": action, "kwargs": kwargs})
            return 0.25

    class _FakeSession:
        def __init__(self, game: Any, policy: Any, max_steps: int = 10) -> None:
            del game, policy, max_steps

        def play(self) -> list[Transition]:
            return [Transition("g1", 0, [[0]], 1, [[1]], 0.0, False)]

    import awgym.wm.trainer as trainer_mod

    monkeypatch.setattr(
        trainer_mod,
        "game_pool",
        lambda: {"g1": GameInfo(game_id="g1", title="g1", metadata_path="/tmp/g1/metadata.json")},
    )
    monkeypatch.setattr(trainer_mod, "GameSession", _FakeSession)

    t = Trainer(client=_Client())  # type: ignore[arg-type]
    avg = t._eval_surprise(["g1"], max_steps=1)
    assert avg == 0.25
    assert seen_calls == [{"action": 1, "kwargs": {}}]


def test_parse_actions_clamps_list_to_valid_arc_range() -> None:
    assert _parse_actions({"action_sequence": [0, 1, 7, 8, 99, -1, "3", "bad"]}) == [0, 1, 7, 3]


def test_serve_wm_endpoints_return_dicts_in_lewm_mode(monkeypatch: Any) -> None:
    monkeypatch.setenv("AITHER_INTERNAL_SECRET", "k-secret")
    monkeypatch.setenv("ARC_GYM_SIMULATOR_BACKEND", "lewm")
    app_mod = importlib.import_module("awgym.serve.app")
    importlib.reload(app_mod)

    monkeypatch.setattr(
        app_mod.LeWMClient, "encode", lambda self, g, cond=None: [0.1, 0.2]
    )
    monkeypatch.setattr(
        app_mod.LeWMClient, "predict", lambda self, z, action=0, ctx=None: [0.3, 0.4]
    )
    monkeypatch.setattr(
        app_mod.LeWMClient, "surprise", lambda self, g, action=0, next_grid=None: 0.75
    )
    monkeypatch.setattr(app_mod.LeWMClient, "decode", lambda self, z: [[1, 2]])
    monkeypatch.setattr(app_mod.LeWMClient, "value", lambda self, g: 0.9)
    monkeypatch.setattr(app_mod.LeWMClient, "save", lambda self, path="": True)

    app = app_mod.create_app()
    with TestClient(app) as c:
        r_enc = c.post("/gym/wm/encode", json={"grid": [[0]]})
        assert r_enc.status_code == 200 and r_enc.json()["z"] == [0.1, 0.2]
        r_pred = c.post("/gym/wm/predict", json={"z": [0.1], "action": 2})
        assert r_pred.status_code == 200 and r_pred.json()["z"] == [0.3, 0.4]
        r_sur = c.post("/gym/wm/surprise", json={"grid": [[0]], "action": 1, "next_grid": [[1]]})
        assert r_sur.status_code == 200 and r_sur.json()["surprise"] == 0.75
        r_dec = c.post("/gym/wm/decode", json={"z": [0.1]})
        assert r_dec.status_code == 200 and r_dec.json()["grid"] == [[1, 2]]
        r_val = c.post("/gym/wm/value", json={"grid": [[0]]})
        assert r_val.status_code == 200 and r_val.json()["value"] == 0.9
        r_save = c.post(
            "/gym/wm/save",
            json={"path": "/tmp/x.pt"},
            headers={"X-Internal-Token": "k-secret"},
        )
        assert r_save.status_code == 200 and r_save.json()["ok"] is True


def test_score_remote_verify_defaults_true_not_none(monkeypatch: Any) -> None:
    from awgym.evals import score_remote

    monkeypatch.setattr(score_remote, "_ca", lambda: None)
    assert score_remote._verify() is True

