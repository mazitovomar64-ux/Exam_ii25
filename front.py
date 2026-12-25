import streamlit as st
import requests

api_url = 'http://127.0.0.1:8000/predict'

st.title('Image Woof')

file = st.file_uploader('label', type=["png", "png", "mp4v"])

classes = [
    'Australian_terrier',
    'Border_terrier',
    'English_foxhound',
    'Old_English_sheepdog',
    'Rhodesian_ridgeback',
    'Samoyed',
    'Shih-Tzu',
    'beagle',
    'dingo',
    'golden_retriever'
]

if st.button('Predict'):
    try:
        test = requests.post(api_url, files={'file': file}, timeout=10)

        if test.status_code == 200:
            result = test.json()
            st.success(f'Модель думает, что это {result.get('class_name')}')
        else:
            st.error(f'Ошибка:, {test.status_code}')

    except requests.exceptions.RequestException:
        st.error(f'Не удалось соединиться с API')