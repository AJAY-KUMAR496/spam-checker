
import json
import pickle

import numpy as np
import streamlit as st
from tensorflow import keras
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
st.set_page_config(page_title="SMS Spam Detector", page_icon="\U0001F4E9", layout="centered")

MODEL_PATH = "spam_classifier_model_v2.keras"
TOKENIZER_PATH = "tokenizer.pickle"
CONFIG_PATH = "config.json"


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    return model, tokenizer, config


model, tokenizer, config = load_artifacts()
MAX_TEXT_LEN = config["MAX_TEXT_LEN"]

# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("SMS Spam Detector")
st.write(
    "Paste a text message below and the model will predict whether it's "
    "**spam** or **ham** (not spam)."
)

message = st.text_area("Message", height=120, placeholder="Type or paste a message here...")

col1, col2 = st.columns([1, 3])
with col1:
    predict_clicked = st.button("Predict", type="primary")

if predict_clicked:
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        sequence = tokenizer.texts_to_sequences([message])
        padded = pad_sequences(sequence, maxlen=MAX_TEXT_LEN)

        probability = float(model.predict(padded, verbose=0)[0][0])
        is_spam = probability >= 0.5

        st.divider()
        if is_spam:
            st.error(f"SPAM (confidence: {probability:.1%})")
        else:
            st.success(f"HAM - not spam (confidence: {1 - probability:.1%})")

        st.caption(f"Raw model output (probability of spam): {probability:.4f}")

st.divider()
st.caption(
    "Model: LSTM trained on the SMS Spam Collection dataset. "
    "0 = ham, 1 = spam."
)

