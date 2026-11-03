import sys
from datetime import date
from pathlib import Path

import pytest

from krcs_chatbot.config import Settings
from krcs_chatbot.corpus import load_protocols
from krcs_chatbot.normalise import AliasData
from krcs_chatbot.pipeline import ResponseSupportPipeline

REPO = Path(__file__).resolve().parents[1]
# The demo's stand-in for the Frappe side of the interface (demo/frappe_side).
sys.path.insert(0, str(REPO / "demo"))

TODAY = date(2026, 10, 6)
CHP = ["CHP"]
FACILITY = ["Facility Health Worker"]


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings()


@pytest.fixture(scope="session")
def records(settings):
    return load_protocols(settings.corpus_path)


@pytest.fixture(scope="session")
def aliases(settings):
    return AliasData.load(settings.aliases_path)


@pytest.fixture(scope="session")
def pipeline(records, aliases, settings) -> ResponseSupportPipeline:
    return ResponseSupportPipeline.from_records(records, aliases, settings, clock=lambda: TODAY)
