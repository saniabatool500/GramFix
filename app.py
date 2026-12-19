
import os
import numpy as np
import streamlit as st
import tensorflow as tf

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# Load model only once
@st.cache_resource
def load_gramfix():

    model = load_model(
        os.path.join(BASE_DIR, "models", "gramfix_model.keras")
    )

    with open(
        os.path.join(BASE_DIR, "models", "tokenizer.json"), "r"
    ) as file:
        tokenizer = tokenizer_from_json(file.read())

    input_length = int(model.input[0].shape[1])
    target_length = int(model.input[1].shape[1])

    word_index = tokenizer.word_index

    start_id = next(
        v for k, v in word_index.items() if "start" in k.lower()
    )

    end_id = next(
        v for k, v in word_index.items() if "end" in k.lower()
    )

    # Encoder
    encoder_lstm = model.get_layer("lstm")

    encoder_model = Model(
        model.input[0],
        [encoder_lstm.output[1], encoder_lstm.output[2]]
    )

    # Decoder
    embedding = model.get_layer("embedding_1")
    decoder_lstm = model.get_layer("lstm_1")
    dense = model.get_layer("dense")

    units = decoder_lstm.units

    token_input = tf.keras.Input(shape=(1,))
    hidden_input = tf.keras.Input(shape=(units,))
    cell_input = tf.keras.Input(shape=(units,))

    embedded = embedding(token_input)

    output, hidden, cell = decoder_lstm(
        embedded,
        initial_state=[hidden_input, cell_input]
    )

    output = dense(output)

    decoder_model = Model(
        [token_input, hidden_input, cell_input],
        [output, hidden, cell]
    )

    return (
        tokenizer,
        encoder_model,
        decoder_model,
        input_length,
        target_length,
        start_id,
        end_id
    )


# Correct sentence
def correct_sentence(sentence, components):

    tokenizer, encoder, decoder, input_len, target_len, start_id, end_id = components

    sequence = tokenizer.texts_to_sequences([sentence])

    padded = pad_sequences(
        sequence,
        maxlen=input_len,
        padding="post"
    )

    hidden, cell = encoder.predict(padded, verbose=0)

    current_token = np.array([[start_id]])
    words = []

    for _ in range(target_len):

        prediction, hidden, cell = decoder.predict(
            [current_token, hidden, cell],
            verbose=0
        )

        predicted_id = int(np.argmax(prediction[0, -1, :]))

        if predicted_id == end_id or predicted_id == 0:
            break

        word = tokenizer.index_word.get(predicted_id, "")

        if word and not word.startswith("<"):
            words.append(word)

        current_token = np.array([[predicted_id]])

    result = " ".join(words)

    if result:
        result = result[0].upper() + result[1:]

    return result


# Application interface
st.set_page_config(
    page_title="GramFix",
    page_icon="📝",
    layout="centered"
)

st.title("📝 GramFix")
st.subheader("AI-Based English Grammar Correction System")

st.write(
    "Enter an incorrect English sentence and GramFix will "
    "generate a corrected sentence using an Encoder-Decoder LSTM."
)

with st.spinner("Loading GramFix model..."):
    components = load_gramfix()

st.success("Model loaded successfully!")

sentence = st.text_area(
    "Enter your English sentence:",
    placeholder="Example: She go to school every day."
)

if st.button("Correct Grammar", type="primary"):

    if sentence.strip():

        with st.spinner("Correcting sentence..."):

            corrected = correct_sentence(sentence.strip(), components)

        st.write("### Original Sentence")
        st.info(sentence)

        st.write("### Corrected Sentence")
        st.success(corrected if corrected else "No correction generated.")

    else:
        st.warning("Please enter a sentence first.")

st.divider()

st.caption("GramFix | Encoder-Decoder LSTM | NLP Assignment")
