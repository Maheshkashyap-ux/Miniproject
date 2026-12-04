# Dataset Documentation

WoundTrack Edge supports raw data from four dataset folders:

- `lower_limb_v3`
- `ebis`
- `surgwound`
- `co2wounds`

Folder names are source identifiers. They are not evidence of a wound category.

## Required user action

Place downloaded files manually. The project does not download or redistribute datasets.

## Inspection behavior

`scripts/inspect_datasets.py` reports:

- recognized image formats and dimensions;
- annotation files and suffix-based format guesses;
- duplicate file hashes;
- unreadable images;
- possible filename mismatches;
- counts of confirmed segmentation labels and unconfirmed/unlabelled images.

A filename containing “mask” or “label” is not proof of a valid segmentation annotation. Confirmed segmentation counts remain zero until an adapter parses and validates the dataset's documented format.

## Annotation limitation

Different datasets may use COCO JSON, Pascal VOC XML, image masks, CSV metadata, polygons, or proprietary formats. Each format requires inspection of dataset documentation and implementation of a format-specific adapter.

## Grouping limitation

Patient-level splitting is preferred when patient identifiers are documented. If identifiers are unavailable, the project will document the grouping limitation and use a defensible fallback without fabricating patient or observation records.
