# Next Steps

1. Place the downloaded datasets under `data/raw/`.
2. Run `python scripts/inspect_datasets.py` and `python scripts/generate_reports.py`.
3. Add and validate dataset-specific annotation schemas for each adapter.
4. Confirm CO2 mask encoding and image-mask dimensions.
5. Document Lower Limb V3 and EBIS category, patient, split, and annotation metadata.
6. Determine whether SurgWound records support any verified image task.
7. Add patient-level or split-level data leakage checks.
8. Run smoke preprocessing and small model-input checks.
9. Obtain explicit approval before full model training.

No actual model training or performance claim is made at this stage.
