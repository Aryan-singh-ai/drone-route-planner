import copy
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from run import read_dotenv  # noqa: E402

# Real configuration (.env, overridden by the environment), captured before the offline fixture below
# replaces LLM_PROVIDER. Only tests/test_live_llm.py uses it.
LIVE_ENV = {**read_dotenv(ROOT / ".env"), **os.environ}


@pytest.fixture(autouse=True)
def offline_env(monkeypatch, tmp_path):
    """Every test runs offline with the scripted (stub) LLM and a temporary log file."""
    monkeypatch.setenv("LLM_PROVIDER", "scripted")
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "log.jsonl"))


def load_case(name):
    return json.loads((ROOT / "datasets" / f"case_{name}.json").read_text())


@pytest.fixture
def case_a():
    return copy.deepcopy(load_case("a"))
