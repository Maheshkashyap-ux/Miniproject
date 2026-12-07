"""Streamlit demonstration interface for wound record monitoring."""

import streamlit as st

st.set_page_config(page_title="WoundTrack Edge", layout="wide")
st.title("WoundTrack Edge")

st.warning(
    "WoundTrack Edge provides AI-assisted image monitoring support. "
    "No trained segmentation or classification model is active in this build. "
    "A smaller wound-area measurement does not prove clinical healing or infection reduction."
)

page = st.sidebar.radio("Navigation", ["Dashboard", "New wound assessment", "Wound history", "Model information"])

if page == "Dashboard":
    st.subheader("Dashboard")
    st.write("Patient and wound records can be managed through the local API.")

elif page == "New wound assessment":
    st.subheader("New wound assessment")
    pseudonymous_id = st.text_input("Pseudonymous patient ID")
    wound_id = st.text_input("Wound ID")
    uploaded = st.file_uploader("Upload wound photograph", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    if uploaded:
        st.image(uploaded, caption="Uploaded wound photograph")
        if st.button("Run available assessment"):
            st.info("No trained checkpoint was verified for deployment. No wound category or mask is fabricated.")

elif page == "Wound history":
    st.subheader("Wound history")
    st.text_input("Wound ID")
    st.info("Submit observations through the API until dashboard database display is completed.")

else:
    st.subheader("Model information")
    st.write("Segmentation: U-Net architecture implemented; checkpoint and clinical validation pending.")
    st.write("Classification: ResNet-18 architecture implemented; training and test evaluation pending.")
    st.write("SurgWound: attribute/report tasks pending dataset association validation.")
