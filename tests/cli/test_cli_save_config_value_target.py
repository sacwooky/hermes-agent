"""Which file save_config_value() writes to.

A test once reached the real save_config_value() with no user config present,
so it created cli-config.yaml in the checkout. Every other test process loading
config from that checkout then read the leaked model (fork PR #24, CI shard 6).
"""

import yaml
import pytest


@pytest.fixture
def paths(tmp_path, monkeypatch):
    hermes_home = tmp_path / "home"
    hermes_home.mkdir()
    project_config = tmp_path / "checkout" / "cli-config.yaml"
    project_config.parent.mkdir()
    monkeypatch.setattr("cli._hermes_home", hermes_home)
    monkeypatch.setattr("cli._PROJECT_CONFIG_PATH", project_config)
    return hermes_home / "config.yaml", project_config


def test_creates_user_config_never_project_config(paths):
    user_config, project_config = paths
    from cli import save_config_value

    assert save_config_value("model.default", "some/model") is True

    assert yaml.safe_load(user_config.read_text())["model"]["default"] == "some/model"
    assert not project_config.exists()


def test_updates_existing_project_config_when_no_user_config(paths):
    user_config, project_config = paths
    project_config.write_text(yaml.dump({"model": {"default": "old"}, "agent": {"x": 1}}))
    from cli import save_config_value

    assert save_config_value("model.default", "new") is True

    saved = yaml.safe_load(project_config.read_text())
    assert saved["model"]["default"] == "new"
    assert saved["agent"] == {"x": 1}
    assert not user_config.exists()


def test_user_config_wins_over_project_config(paths):
    user_config, project_config = paths
    user_config.write_text(yaml.dump({"model": {"default": "user-old"}}))
    project_config.write_text(yaml.dump({"model": {"default": "project"}}))
    from cli import save_config_value

    assert save_config_value("model.default", "user-new") is True

    assert yaml.safe_load(user_config.read_text())["model"]["default"] == "user-new"
    assert yaml.safe_load(project_config.read_text())["model"]["default"] == "project"


def test_load_cli_config_reads_what_was_saved_without_project_config(paths):
    """Round trip: the value saved on a fresh home is the value loaded back."""
    user_config, project_config = paths
    from cli import load_cli_config, save_config_value

    save_config_value("model.default", "round/trip")

    assert load_cli_config()["model"]["default"] == "round/trip"
    assert not project_config.exists()
