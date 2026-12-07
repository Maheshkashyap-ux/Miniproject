from pathlib import Path

from src.datasets.torch_datasets import ClassificationDataset, SegmentationDataset


def test_classification_dataset_loads_manifest():
    dataset = ClassificationDataset(Path("data/splits/classification_train.csv"))
    assert len(dataset) > 0
    image, label = dataset[0]
    assert tuple(image.shape) == (3, 224, 224)
    assert label.ndim == 0


def test_segmentation_dataset_loads_and_has_binary_mask():
    dataset = SegmentationDataset(Path("data/splits/segmentation_train.csv"), 256)
    assert len(dataset) > 0
    image, mask, source = dataset[0]
    assert tuple(image.shape) == (3, 256, 256)
    assert tuple(mask.shape) == (1, 256, 256)
    assert source in {"lower_limb_v3", "co2wounds"}
