# Healing Tracking Architecture

## Identity model

- Patient: pseudonymous ID.
- Wound: stable wound ID belonging to one patient.
- Observation: timestamped image and segmentation measurement belonging to exactly one wound.

## Baseline calculation

Baseline area is the first valid observation area. Current area is the latest valid observation area.

```text
Area Reduction (%) = ((Baseline - Current) / Baseline) * 100
```

This is wound-area reduction, not infection reduction or clinical healing.

## Reliability flags

Physical area is not calculated without calibration. Comparisons should be flagged when scale, pose, lighting, or image quality is unreliable.

## Database

SQLite stores pseudonymous patients, wounds, observations, image paths, masks, pixel areas, confidence, model version, and optional notes.

## Longitudinal limitation

No repeated wound observations exist in the inspected datasets, so dataset-derived GRU/LSTM training is not supported yet.
