# Stage 4 Implementation

## API

Required `/api` endpoints are implemented for health, patients, wounds, observations, analysis, metrics, and dashboard summary.

## Inference

The reusable service loads the real ResNet-18 checkpoint when available. It returns class, confidence, image-quality status, processing time, and bounding-box fields. Segmentation remains unavailable until a trained segmentation checkpoint exists.

## Monitoring

SQLite stores pseudonymous patients, wounds, observations, and prediction metadata. Area reduction is calculated as `(baseline - current) / baseline * 100` and is identified as pixel-area reduction only.

## Dashboard

Streamlit provides a light clinical interface with navigation for dashboard, patients, assessment, follow-up, analytics, reports, and settings. It uses actual database counts and saved classification metrics only.
