# Testing Report

The project uses pytest and pytest-cov.

Test coverage includes:

- Empty and synthetic dataset discovery.
- Dimensions and duplicate detection.
- Corrupt-image handling.
- Annotation suffix detection.
- CO2-style mask pairing.
- Missing and ambiguous masks.
- SurgWound JSON references.
- Image/mask resizing and normalization.
- Binary/multiclass mask validation.
- Training-only image/mask augmentation.

Synthetic fixtures are software tests only and are never mixed with real dataset statistics.

Run:

```powershell
python -m pytest -q
python -m pytest --cov=src --cov=scripts --cov-report=term-missing
```
