import streamlit as st
import requests

def check_cifar100():
    st.title('Cifar100 With Pytroch')
    st.text('Загрузите Изоброжение')

    api_url = "http://127.0.0.1:8001/cifar100/predict"


    uploaded_files = st.file_uploader(
        "Upload Images",accept_multiple_files=True, type=["jpg", "png"]
    )


    if uploaded_files:
        for uploaded_file in uploaded_files:
            st.image(uploaded_file)


    if st.button('Predict'):

        for uploaded_file in uploaded_files:

            files = {'image': uploaded_file.getvalue()}

            response = requests.post(api_url, files={"image": uploaded_file})


            if response.status_code == 200:
                result = response.json()
                st.success(f'Модел думает что это : {result["Answer"]}')
            else:
                st.error("API Error")