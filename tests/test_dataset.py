from keylight.dataset import SensorConditionedDatasetGenerator, SensorDatasetConfig


def test_sensor_dataset_schema_and_group_split():
    cfg = SensorDatasetConfig(sessions=4, samples_per_class_per_session=2, seed=11)
    data = SensorConditionedDatasetGenerator(cfg).build()
    assert data["clips"].shape == (40, 8, 4, 20, 48)
    assert data["features"].shape == (40, 8, 28)
    assert set(data["labels"].tolist()) == set(range(5))
    assert data["data_kind"][0] == "generated_sensor_stress"
