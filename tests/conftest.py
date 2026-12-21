import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from orbitml.catalog.catalog import Catalog, build_catalog

FIXTURE = Path(__file__).parent / "fixtures" / "catalog_sample.json"


@pytest.fixture(scope="session")
def sample() -> dict:
    """43 real CelesTrak objects with 16 real encounters inside 5 km over a 3 h window."""
    return json.loads(FIXTURE.read_text())


@pytest.fixture(scope="session")
def catalog(sample) -> Catalog:
    return build_catalog(sample["omm"], pd.DataFrame(sample["satcat"]))


@pytest.fixture(scope="session")
def start(sample) -> datetime:
    return datetime.fromisoformat(sample["start"])
