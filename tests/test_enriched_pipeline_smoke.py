from pathlib import Path

from trader_es.data import load_dataset
from trader_es.feature_schema import feature_names
from trader_es.model import MLP


def test_enriched_pipeline_smoke():
    csv_path = Path("BTCUSDT-15m-nn-features.csv")
    assert csv_path.exists()
    schema = feature_names()
    dataset = load_dataset(csv_path, schema, limit_rows=5000)

    assert dataset.feature_names == schema
    assert dataset.features.shape[1] == 9
    assert dataset.features.shape[0] > 0
    assert len(dataset.opens) == len(dataset.features)
    assert len(dataset.closes) == len(dataset.features)

    model = MLP(input_dim=dataset.features.shape[1])
    logits = model.forward(dataset.features[:10])
    assert logits.shape[1] == 3
