import pytest

from concrete_strength.pipelines.train import train_uci, train_uhpc


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("models")


@pytest.fixture(scope="session")
def uci_bundle(models_dir):
    # One candidate keeps the grid search to a few seconds.
    return train_uci(models_dir=models_dir, candidates=("svr",))


@pytest.fixture(scope="session")
def uhpc_bundle(models_dir):
    return train_uhpc(models_dir=models_dir, candidates=("svr",))
