import streamlit as st
import requests
from PIL import Image

def check_trash():
    st.title("Trash Classification App")
    st.write("Upload an image → the system will classify the type of trash")

    # file upload
    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, width="stretch")

        if st.button("Predict"):
            with st.spinner("Analyzing..."):

                try:
                    response = requests.post(
                        "http://127.0.0.1:8001/trash/predict",
                        files={"image": uploaded_file.getvalue()}
                    )

                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"Prediction: {result['Answer']}")
                    else:
                        st.error("API returned an error")

                except Exception as e:
                    st.error(f"Error: {e}")