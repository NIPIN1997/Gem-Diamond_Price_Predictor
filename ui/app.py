import streamlit as st
import os
import pandas as pd
import joblib
import numpy as np

st.set_page_config(
    page_title="Gem",
    page_icon="💎",
    layout="wide"
)

@st.cache_resource
def load_assets():
    current_dir=os.path.dirname((os.path.abspath(__file__)))
    model_path=os.path.join(current_dir, '..', 'model', 'model.pkl')
    scaler_path=os.path.join(current_dir, '..', 'model', 'scaler.pkl')
    encoder_path=os.path.join(current_dir, '..','model', 'ordinal_encoder.pkl')
    if not os.path.exists(model_path):
        st.error(f"Model file not found at {model_path}")
        st.stop()
    if not os.path.exists(scaler_path):
        st.error(f"Scaler file not found at {scaler_path}")
        st.stop()
    if not os.path.exists(encoder_path):
        st.error(f"Encoder file not found at {encoder_path}")
        st.stop()
    model=joblib.load(model_path)
    scaler=joblib.load(scaler_path)
    encoder=joblib.load(encoder_path)
    return model, scaler, encoder


model, scaler, encoder=load_assets()

st.title(
    "Gem 💎",
    width="stretch",
    text_alignment="center",
    wrap=False
)
st.subheader(
    "Machine Learning Web Application for Diamond Price Prediction",
    text_alignment="center"
)
left_space, central_container, right_space=st.columns([1,2,1])
with central_container:
    with st.container(border=True):
        left_div, space, right_div=st.columns([2,1,2])
        with left_div:
            carat = st.number_input(
                "Carat",
                min_value=0.2,
                max_value=5.01,
                step=0.01
            )
            color = st.selectbox(
                "Color",
                options=["J", "I", "H", "G", "F", "E", "D"],
                filter_mode="contains"
            )
            x = st.number_input(
                "X",
                min_value=0.01,
                max_value=10.74,
                step=0.01
            )
            z = st.number_input(
                "Z",
                min_value=0.01,
                max_value=31.8,
                step=0.01
            )
        with right_div:
            cut = st.selectbox(
                "Cut",
                options=["Fair", "Good", "Very Good", "Premium", "Ideal"],
                filter_mode=None
            )
            clarity = st.selectbox(
                "Clarity",
                options=["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
                filter_mode="contains"
            )
            y = st.number_input(
                "Y",
                min_value=0.01,
                max_value=58.9,
                step=0.01
            )
            table_width = st.number_input(
                "Table Width",
                min_value=43,
                max_value=95,
                step=1
            )
        button_left, button_container, button_right=st.columns([1,2,1])
        with button_container:
            if st.button("Predict Price", type="secondary", width="stretch", shortcut="Enter"):
                depth = ((2 * z) / (x + y)) * 100
                input_data = pd.DataFrame(
                    {
                        "carat": [carat],
                        "cut": [cut],
                        "color": [color],
                        "clarity": [clarity],
                        "depth": [depth],
                        "table": [table_width],
                        "x": [x],
                        "y": [y],
                        "z": [z]
                    }
                )
                input_data['carat'] = np.sqrt(input_data['carat'])
                input_data[['cut', 'color', 'clarity']] = encoder.transform(input_data[['cut', 'color', 'clarity']])
                input_scaled = scaler.transform(input_data)
                y_pred = model.predict(input_scaled)
                st.success(f"Predicted Price: ${y_pred[0]:.2f}")
    st.warning(
        "**Disclaimer** Gem is powered by machine learning and can make mistakes when predicting prices."
    )
