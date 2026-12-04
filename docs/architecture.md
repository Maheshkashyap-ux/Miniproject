# Architecture

WoundTrack Edge is organized into independent modules:

- `src/data`: discovery, annotation parsing, validation, splitting, and statistics;
- `src/preprocessing`: image, mask, quality, and augmentation operations;
- `src/segmentation`: U-Net, DeepLabV3+, encoders, training, prediction, and metrics;
- `src/classification`: wound-category CNN training and prediction;
- `src/features`: pixel, shape, colour, and texture measurements;
- `src/longitudinal`: observations, trends, GRU, and future-value modelling;
- `src/alerts`: configurable monitoring indicators;
- `src/patients`: patient and wound records;
- `src/database`: SQLAlchemy persistence;
- `src/api`: FastAPI application and routes;
- `src/evaluation`: model evaluation and report generation;
- `frontend`: Streamlit dashboard.

The initial slice implements dataset discovery and reporting. It does not perform model training or create clinical conclusions.

## Clinical boundary

Measured observations and computed alert indicators are not diagnoses. Clinical decisions must be made by qualified healthcare professionals.
