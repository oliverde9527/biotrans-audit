"""s6-profiles-ctx: the three S6 model profiles must declare runtime_requirements.context_length 4096."""
from pathlib import Path

import pytest
import yaml

PROFILES = Path(__file__).resolve().parents[1] / "models" / "profiles.yaml"
S6_MODELS = ["index-translate-9b", "qwen3.6-35b-a3b", "qwen4-35b-a3b"]


@pytest.mark.parametrize("name", S6_MODELS)
def test_s6_profile_context_length(name):
    data = yaml.safe_load(PROFILES.read_text(encoding="utf-8"))
    req = data["profiles"][name]["runtime_requirements"]
    assert req["context_length"] == 4096
    assert req["parallel"] == 1
