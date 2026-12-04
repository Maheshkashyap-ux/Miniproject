# Testing Documentation

Run:

```powershell
pytest -q
```

The dataset tests cover missing roots, image dimensions, duplicate images, unreadable files, annotation suffix detection, filename mismatches, duplicate groups, and dimension distributions.

Tests use temporary folders. They do not require the full datasets or create fabricated clinical observations.
