# Project Status Before Stage 2

## Repository baseline

- Repository: `https://github.com/Maheshkashyap-ux/Miniproject.git`
- Branch: `main`
- Working tree before Stage 2: clean.
- Remote: synchronized at commit `80215a80269bcf7a93fbb25e28b96cebbd9f8b8a` before fetching in this session.
- Existing test baseline: 14 tests passed.

## Existing implementation

- The project has configuration, package requirements, dataset inspection scripts, package initializers, and documentation.
- `scripts/inspect_datasets.py` performs generic recursive image discovery, dimension and format reporting, SHA-256 duplicate grouping, annotation suffix detection, and filename mismatch hints.
- `src/datasets/adapters.py` defines the four dataset adapter names, including Lower Limb V3, EBIS, SurgWound, and CO2Wounds.
- `src/preprocessing/image_operations.py` provides RGB loading, image and mask resizing, normalization, and mask validation.
- `src/preprocessing/augmentation.py` provides seeded paired horizontal and vertical flips.
- `src/validation/dataset_quality.py` provides SHA-256 duplicate detection and image validation.
- The repository has no substantive segmentation, classification, feature, longitudinal, alert, patient, database, API, evaluation, or dashboard implementation beyond package placeholders.

## Current configuration findings

- `config.yaml` still lists EBIS as a supported dataset.
- Both existing inspection scripts still include EBIS in their active dataset lists.
- The Lower Limb adapter currently discovers all images recursively but does not implement wound-main versus normal classification or numeric suffix pairing.
- The SurgWound adapter supports a narrow JSON structure and can recognize a list or `data` list, but it does not implement the actual question/report schemas or embedded image payload handling.
- The CO2 adapter excludes mask/label directories from generic image discovery and pairs exact stems. It does not inspect label semantics or determine whether a mask is binary.

## Actual dataset baseline

### Lower Limb V3

Observed under `data/raw/lower_limb_v3/`:

- `wound_main/`: 2,686 JPG files.
- `wound_mask/`: 2,686 JPG files.
- `Nomal/`: 2,757 JPG files. The directory name is `Nomal`, preserving the original dataset spelling.
- All wound-main images are 331 x 331.
- All normal images are 331 x 331.
- Wound masks are 2,364 at 331 x 331 and 322 at 224 x 224.
- Numeric suffix matching confirms 2,686 wound-main/wound-mask pairs.
- 139 wound-main SHA-256 duplicate groups account for 178 duplicate copies beyond the first copy.
- No masks are missing and no masks lack a corresponding wound image when numeric suffix matching is used.
- The masks are not confirmed binary. Many contain many grayscale values and should not be converted to a binary mask until their encoding is documented and validated.

### SurgWound

Observed under `data/raw/surgwound/`:

- `train_question.json`, `val_question.json`, `test_question.json`, `train_report.json`, `val_report.json`, and `test_report.json` are present.
- Question records: 3,435 train, 500 val, and 979 test.
- Report records: 480 train, 69 val, and 137 test.
- Total parsed records: 5,600.
- Question keys include `id`, `image_name`, `field`, `task_type`, `image`, `question`, `options`, and `answer`.
- Report keys include `id`, `image_name`, `field`, `task_type`, `image`, `question`, and `answer`.
- The JSON image fields contain embedded image/base64 data. No separate image files are referenced by the cwd-based image-name check.
- Current record fields include wound location, healing status, closure method, exudate type, erythema, edema, infection risk assessment, urgency level, and report text.
- No patient ID, wound ID, observation date, or observation ID fields were found in the record-key inventory.
- The dataset is suitable for supervised attribute or report tasks only after association and label consistency checks. Its infection-risk and urgency fields must not be interpreted as clinical diagnosis or longitudinal evidence.

### CO2Wounds

Observed under `data/raw/co2wounds/`:

- `JPEGImages/`: 164 JPG or PNG image files.
- `Mask/`: 164 image mask files.
- `labels/`: 164 TXT files.
- All 164 images and masks are 640 x 640.
- Exact stem matching confirms 164 image/mask pairs.
- No SHA-256 duplicates were found within JPEG, mask, or label folders.
- Masks are not all binary: 52 are observed with only 0/255, while other masks contain multiple grayscale values and may encode multiclass regions.
- Label files are YOLO-style text records containing class IDs and normalized bounding-box coordinates, not wound-category labels demonstrated from a supporting dataset card.

## Planned Stage 2 changes

1. Remove EBIS from active configuration, adapters, scripts, documentation, and tests.
2. Update the Lower Limb adapter for `wound_main`, `wound_mask`, and `Nomal` discovery and numeric-suffix pairing.
3. Update the CO2 adapter for exact filename pairs and label parsing semantics.
4. Update the SurgWound adapter for question/report JSON schemas and embedded image payload handling.
5. Generate real dataset reports under `reports/datasets/` and `reports/`.
6. Define task compatibility separately for segmentation, wound-versus-healthy classification, and SurgWound attributes/report generation.
7. Implement preprocessing and fixed-seed split generation with duplicate and grouping leakage checks.
8. Build model, database, monitoring, API, and dashboard components only after data integration and smoke validation.

## Explicitly not completed or claimed

- No model has been trained.
- No clinical healing model or longitudinal sequence exists.
- No patient or wound identifiers are available in the inspected SurgWound records.
- No duplicate, perceptual-similarity, or patient-level split result will be represented as a clinical conclusion.
- Raw datasets remain local and excluded from Git.
