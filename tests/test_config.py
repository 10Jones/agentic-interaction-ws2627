"""Tests for agent/config.py."""

import pytest
from agent import config

REQUIRED = ["OPENAI_BASE_URL", "MODEL", "OPENAI_API_KEY", "DATA_BASE_URL"]
OPTIONAL = ["CONDITION", "AUTO_APPROVE", "NOW", "GUARD"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # load_dotenv would read a real .env file of the developer and could hide
    # missing variables, so it is replaced and the variables are cleared.
    monkeypatch.setattr(config, "load_dotenv", lambda *args, **kwargs: None)
    for name in REQUIRED + OPTIONAL:
        monkeypatch.delenv(name, raising=False)


def set_env(monkeypatch, **overrides):
    values = {
        "OPENAI_BASE_URL": "https://llm.test/v1",
        "MODEL": "test-model",
        "OPENAI_API_KEY": "test-key",
        "DATA_BASE_URL": "https://data.test/v1",
        "CONDITION": "direct",
    }
    values.update(overrides)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_returns_exactly_the_four_variables_and_the_study_settings(monkeypatch):
    set_env(monkeypatch)
    cfg = config.load_config()
    assert cfg == {
        "OPENAI_BASE_URL": "https://llm.test/v1",
        "MODEL": "test-model",
        "OPENAI_API_KEY": "test-key",
        "DATA_BASE_URL": "https://data.test/v1",
        "CONDITION": "direct",
        "AUTO_APPROVE": False,
        "NOW": None,
        "GUARD": True,
    }


@pytest.mark.parametrize(
    "raw", ["https://data.test/v1", "https://data.test/v1/", "https://data.test/v1//"]
)
def test_trailing_slashes_of_the_data_url_are_removed(monkeypatch, raw):
    set_env(monkeypatch, DATA_BASE_URL=raw)
    assert config.load_config()["DATA_BASE_URL"] == "https://data.test/v1"


def test_only_the_data_url_is_normalised(monkeypatch):
    set_env(monkeypatch, OPENAI_BASE_URL="https://llm.test/v1/")
    assert config.load_config()["OPENAI_BASE_URL"] == "https://llm.test/v1/"


@pytest.mark.parametrize("missing", REQUIRED)
def test_a_missing_variable_is_reported_by_name(monkeypatch, missing):
    set_env(monkeypatch)
    monkeypatch.delenv(missing)
    with pytest.raises(RuntimeError, match=missing):
        config.load_config()


def test_an_empty_variable_counts_as_missing(monkeypatch):
    set_env(monkeypatch, MODEL="")
    with pytest.raises(RuntimeError, match="MODEL"):
        config.load_config()


def test_all_missing_variables_are_listed_together():
    with pytest.raises(RuntimeError) as excinfo:
        config.load_config()
    for name in REQUIRED:
        assert name in str(excinfo.value)


def test_the_env_file_is_loaded_at_start(monkeypatch):
    set_env(monkeypatch)
    calls = []
    monkeypatch.setattr(config, "load_dotenv", lambda *args, **kwargs: calls.append(1))
    config.load_config()
    assert calls == [1]


# --- CONDITION and AUTO_APPROVE -----------------------------------------------------


@pytest.mark.parametrize("condition", ["preview", "direct"])
def test_both_conditions_are_accepted(monkeypatch, condition):
    set_env(monkeypatch, CONDITION=condition)
    assert config.load_config()["CONDITION"] == condition


def test_without_a_condition_the_agent_does_not_start(monkeypatch):
    set_env(monkeypatch)
    monkeypatch.delenv("CONDITION")
    with pytest.raises(RuntimeError, match="CONDITION.*missing"):
        config.load_config()


@pytest.mark.parametrize("value", ["", "   ", "Preview", "DIRECT", "both", "1"])
def test_another_value_of_the_condition_is_an_error(monkeypatch, value):
    set_env(monkeypatch, CONDITION=value)
    with pytest.raises(RuntimeError, match="CONDITION must be one of: preview, direct"):
        config.load_config()


def test_the_error_for_a_wrong_condition_shows_the_value(monkeypatch):
    set_env(monkeypatch, CONDITION="both")
    with pytest.raises(RuntimeError, match="'both'"):
        config.load_config()


def test_a_trailing_space_of_the_windows_cmd_is_ignored(monkeypatch):
    # cmd: "set CONDITION=preview && python -m agent ..." sets "preview "
    set_env(monkeypatch, CONDITION="preview ")
    assert config.load_config()["CONDITION"] == "preview"


def test_missing_ordinary_variables_are_reported_before_the_condition(monkeypatch):
    set_env(monkeypatch, MODEL="")
    monkeypatch.delenv("CONDITION")
    with pytest.raises(RuntimeError, match="MODEL"):
        config.load_config()


def test_auto_approve_is_off_by_default(monkeypatch):
    set_env(monkeypatch)
    assert config.load_config()["AUTO_APPROVE"] is False


@pytest.mark.parametrize(
    "value, expected",
    [("1", True), (" 1 ", True), ("0", False), ("true", False), ("yes", False)],
)
def test_only_the_value_1_turns_auto_approve_on(monkeypatch, value, expected):
    set_env(monkeypatch)
    monkeypatch.setenv("AUTO_APPROVE", value)
    assert config.load_config()["AUTO_APPROVE"] is expected


# --- NOW ----------------------------------------------------------------------------


def test_now_is_none_if_it_is_not_set(monkeypatch):
    set_env(monkeypatch)
    assert config.load_config()["NOW"] is None


def test_now_is_passed_on_as_text_and_stripped(monkeypatch):
    set_env(monkeypatch)
    monkeypatch.setenv("NOW", " 2026-10-29T23:10 ")
    assert config.load_config()["NOW"] == "2026-10-29T23:10"


def test_an_empty_now_counts_as_not_set(monkeypatch):
    set_env(monkeypatch)
    monkeypatch.setenv("NOW", "   ")
    assert config.load_config()["NOW"] is None


def test_a_wrong_now_does_not_stop_ordinary_runs(monkeypatch):
    # The format of NOW is only checked by --trigger.
    set_env(monkeypatch)
    monkeypatch.setenv("NOW", "tomorrow")
    assert config.load_config()["NOW"] == "tomorrow"


# --- GUARD ---------------------------------------------------------------------------


def test_the_safeguard_is_on_by_default(monkeypatch):
    set_env(monkeypatch)
    assert config.load_config()["GUARD"] is True


@pytest.mark.parametrize(
    "value, expected", [("on", True), ("ON", True), ("off", False), (" Off ", False)]
)
def test_guard_accepts_on_and_off(monkeypatch, value, expected):
    set_env(monkeypatch)
    monkeypatch.setenv("GUARD", value)
    assert config.load_config()["GUARD"] is expected


@pytest.mark.parametrize("value", ["0", "false", "no", "of", "1"])
def test_any_other_value_of_guard_is_an_error_not_a_silent_off(monkeypatch, value):
    set_env(monkeypatch)
    monkeypatch.setenv("GUARD", value)
    with pytest.raises(RuntimeError, match="GUARD must be on or off"):
        config.load_config()
