# Application Architecture

## FastAPI

The API provides health, patient, wound, observation, and wound-history endpoints. A new observation is associated with an existing wound record and is never allowed to overwrite prior observations.

## Streamlit

The dashboard provides navigation for dashboard status, upload assessment, wound history, and model limitations. Image inference controls remain inactive until trained, checked checkpoints exist.

## Safety boundary

The application does not fabricate segmentation masks, classify specific wound categories, diagnose infection, or claim healing. The clinical disclaimer is displayed in the interface.
