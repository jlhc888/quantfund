import pandas as pd
import pytest

from quantfund.data import SyntheticConfig, generate_panel


@pytest.fixture(scope="session")
def panel():
    return generate_panel(SyntheticConfig(n_assets=20, start="2015-01-01", end="2019-12-31", seed=11))


@pytest.fixture(scope="session")
def big_panel():
    return generate_panel(SyntheticConfig(n_assets=40, start="2012-01-01", end="2021-12-31", seed=3,
                                          alpha_kappa=0.0008))


def make_gbm(n=600, sigma=0.2, seed=0, mu=0.0):
    import numpy as np

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    r = (mu - 0.5 * sigma**2) / 252 + sigma / np.sqrt(252) * rng.standard_normal(n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=dates)
