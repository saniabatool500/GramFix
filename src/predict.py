
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

# Project folders
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load trained model
model = load_model(
    os.path.join(MODEL_DIR, "gramfix_model.keras"),
    compile=False
)

# Load tokenizer
with open(os.path.join(MODEL_DIR, "tokenizer.json"), "r", encoding="utf-8") as file:
    tokenizer = tokenizer_from_json(file.read())

# Get input lengths from trained model
max_input_length = model.input_shape[0][1]
max_target_length = model.input_shape[1][1]

# Get trained layers
encoder_lstm = model.get_layer("lstm")
decoder_embedding = model.get_layer("embedding_1")
decoder_lstm = model.get_layer("lstm_1")
output_layer = model.get_layer("dense")

# Encoder model
encoder_model = Model(
    model.inputs[0],
    [encoder_lstm.output[1], encoder_lstm.output[2]]
)

# Decoder inputs: previous word and previous states
decoder_word = Input(shape=(1,))
state_h = Input(shape=(128,))
state_c = Input(shape=(128,))

# Generate next word
embedded_word = decoder_embedding(decoder_word)

decoder_output, new_h, new_c = decoder_lstm(
    embedded_word,
    initial_state=[state_h, state_c]
)

word_probability = output_layer(decoder_output)

decoder_model = Model(
    [decoder_word, state_h, state_c],
    [word_probability, new_h, new_c]
)


def correct_sentence(sentence):

    # Convert sentence into numbers
    sequence = tokenizer.texts_to_sequences([sentence])

    # Padding
    encoder_input = pad_sequences(
        sequence,
        maxlen=max_input_length,
        padding="post"
    )

    # Get encoder states
    h, c = encoder_model.predict(encoder_input, verbose=0)

    # Start token
    start_id = tokenizer.word_index["<start>"]
    end_id = tokenizer.word_index["<end>"]

    target_word = np.array([[start_id]])

    corrected_words = []

    # Generate words one by one
    for _ in range(max_target_length):

        predictions, h, c = decoder_model.predict(
            [target_word, h, c],
            verbose=0
        )

        predicted_id = int(np.argmax(predictions[0, -1, :]))

        # Stop at end token
        if predicted_id == end_id:
            break

        word = tokenizer.index_word.get(predicted_id, "")

        if word:
            corrected_words.append(word)

        # Next word becomes input
        target_word = np.array([[predicted_id]])

    return " ".join(corrected_words)


# Test the system
if __name__ == "__main__":

    print("===== GramFix Grammar Correction System =====")

    while True:
        sentence = input("\nEnter an incorrect sentence (or type exit): ")

        if sentence.lower() == "exit":
            break

        result = correct_sentence(sentence)

        print("Original Sentence:", sentence)
        print("Corrected Sentence:", result)
