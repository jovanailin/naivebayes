from pathlib import Path

import pandas as pd
import pytest

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="session")
def drug() -> pd.DataFrame:
    return pd.read_csv(DATA / "drug.csv")


@pytest.fixture(scope="session")
def drug_new() -> pd.DataFrame:
    return pd.read_csv(DATA / "drug_new.csv")
