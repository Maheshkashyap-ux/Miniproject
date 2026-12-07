# Installed Requirements and Progress

## Environment

- Operating system: Microsoft Windows
- Python: 3.11.9
- Interpreter: `C:/Users/yogis/AppData/Local/Python/pythoncore-3.11-64/python.exe`
- Virtual environment: a local `.venv/` exists; the verified project interpreter is the Python 3.11 system runtime.

## PyTorch

- PyTorch: 2.15.0+cpu
- torchvision: 0.29.2+cpu
- CUDA available: No
- GPU: Not available
- Execution mode: CPU-compatible.

## Verified packages

The verified environment includes NumPy, Pandas, OpenCV, Pillow, Matplotlib, Seaborn, Scikit-learn, PyTorch, torchvision, Albumentations, TensorBoard, FastAPI, Pydantic, SQLAlchemy, Streamlit, Plotly, HTTPX, pytest, pytest-cov, tqdm, and PyYAML. Exact versions are recorded in `requirements-lock.txt`.

## Installation commands

```powershell
C:/Users/yogis/AppData/Local/Python/pythoncore-3.11-64/python.exe -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org numpy pandas opencv-python matplotlib seaborn scikit-learn tqdm pytest-cov
C:/Users/yogis/AppData/Local/Python/pythoncore-3.11-64/python.exe -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org albumentations plotly tensorboard fastapi sqlalchemy pydantic python-dotenv httpx jinja2 streamlit
C:/Users/yogis/AppData/Local/Python/pythoncore-3.11-64/python.exe -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org torch torchvision
```

## Completed tasks

- Existing repository and Git baseline inspected and preserved.
- EBIS removed from active configuration and inspection lists.
- Actual Lower Limb, SurgWound, and CO2Wounds structures inspected.
- Lower Limb numeric-suffix wound/mask pairing implemented.
- SurgWound embedded base64 and question/report JSON handling implemented.
- CO2 exact stem pairing and directory-aware mask discovery implemented.
- RGB loading, mask resizing, normalization, paired augmentation, duplicate detection, split manifests, U-Net, ResNet-18, SQLite models, longitudinal area calculations, API, and Streamlit foundations implemented.
- 38 pytest tests passed after Stage 4 implementation; the HTTPX/FastAPI warning remains informational.
- ReportLab 5.1.3 is installed for downloadable PDF reports.
- FastAPI live startup and `/health` passed. Streamlit live startup and `_stcore/health` passed.
- Fixed-seed manifests generated: 5,265 classification records and 2,560 binary segmentation records (2,508 Lower Limb plus 52 CO2).
- Actual ResNet-18 one-epoch test accuracy: 98.1013% on 790 untouched test records.
- Segmentation training infrastructure and checkpoint logic completed; no segmentation checkpoint was produced on CPU.
- Git ignore protects raw datasets, processed data, environment, databases, and checkpoints.

## Outstanding tasks

- Full model training and clinical validation are pending.
- Lower Limb mask encoding requires source validation before segmentation use.
- SurgWound is not longitudinal and has no patient/wound/observation identifiers in inspected records.
- CO2 multiclass masks and TXT label semantics require further source validation.
- Git Stage 3 commit: `85bd8f7`.
- GitHub push status: confirmed for branch `main`.
- GitHub push status: confirmed for branch `main`.
