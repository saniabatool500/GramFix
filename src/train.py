
import pandas as pd
import numpy as np
import tensorflow as tf
import json
import os

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense
from tensorflow.keras.models import Model

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load datasets
train_data = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "train.csv")
)

val_data = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "validation.csv")
)

print("Training:", len(train_data))
print("Validation:", len(val_data))

# Add special tokens to corrected sentences
train_corrected = [
    "<START> " + str(x) + " <END>"
    for x in train_data["corrected"]
]

val_corrected = [
    "<START> " + str(x) + " <END>"
    for x in val_data["corrected"]
]

# Tokenization
tokenizer = Tokenizer(
    filters="",
    lower=True,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(
    train_data["incorrect"].tolist() + train_corrected
)

vocab_size = len(tokenizer.word_index) + 1

# Convert text into sequences
train_encoder_seq = tokenizer.texts_to_sequences(
    train_data["incorrect"].astype(str)
)

train_decoder_seq = tokenizer.texts_to_sequences(
    train_corrected
)

val_encoder_seq = tokenizer.texts_to_sequences(
    val_data["incorrect"].astype(str)
)

val_decoder_seq = tokenizer.texts_to_sequences(
    val_corrected
)

# Calculate sequence lengths
max_encoder_len = max(
    max(map(len, train_encoder_seq)),
    max(map(len, val_encoder_seq))
)

max_decoder_len = max(
    max(map(len, train_decoder_seq)),
    max(map(len, val_decoder_seq))
)

# Padding
encoder_input = pad_sequences(
    train_encoder_seq,
    maxlen=max_encoder_len,
    padding="post"
)

decoder_full = pad_sequences(
    train_decoder_seq,
    maxlen=max_decoder_len,
    padding="post"
)

val_encoder_input = pad_sequences(
    val_encoder_seq,
    maxlen=max_encoder_len,
    padding="post"
)

val_decoder_full = pad_sequences(
    val_decoder_seq,
    maxlen=max_decoder_len,
    padding="post"
)

# Teacher Forcing
decoder_input = decoder_full[:, :-1]
decoder_target = decoder_full[:, 1:]

val_decoder_input = val_decoder_full[:, :-1]
val_decoder_target = val_decoder_full[:, 1:]

# Ignore padding during loss calculation
train_weights = (decoder_target != 0).astype("float32")
val_weights = (val_decoder_target != 0).astype("float32")

# Model settings
embedding_size = 64
lstm_units = 128

# ENCODER
encoder_inputs = Input(shape=(max_encoder_len,))

encoder_embedding = Embedding(
    vocab_size,
    embedding_size,
    mask_zero=True
)(encoder_inputs)

_, state_h, state_c = LSTM(
    lstm_units,
    return_state=True
)(encoder_embedding)

# DECODER
decoder_inputs = Input(shape=(max_decoder_len - 1,))

decoder_embedding_layer = Embedding(
    vocab_size,
    embedding_size,
    mask_zero=True
)

decoder_embedding = decoder_embedding_layer(decoder_inputs)

decoder_lstm = LSTM(
    lstm_units,
    return_sequences=True,
    return_state=True
)

decoder_outputs, _, _ = decoder_lstm(
    decoder_embedding,
    initial_state=[state_h, state_c]
)

output_layer = Dense(
    vocab_size,
    activation="softmax"
)

decoder_outputs = output_layer(decoder_outputs)

# COMPLETE SEQ2SEQ MODEL
model = Model(
    [encoder_inputs, decoder_inputs],
    decoder_outputs
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    weighted_metrics=["sparse_categorical_accuracy"]
)

print("\nModel Summary:")
model.summary()

# Create models folder
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Train model
history = model.fit(
    [encoder_input, decoder_input],
    decoder_target,
    sample_weight=train_weights,
    validation_data=(
        [val_encoder_input, val_decoder_input],
        val_decoder_target,
        val_weights
    ),
    epochs=30,
    batch_size=32,
    verbose=1
)

# Save trained model
model.save(
    os.path.join(MODEL_DIR, "gramfix_model.keras")
)

# Save tokenizer
with open(
    os.path.join(MODEL_DIR, "tokenizer.json"),
    "w",
    encoding="utf-8"
) as file:
    file.write(tokenizer.to_json())

# Save model settings
settings = {
    "max_encoder_len": int(max_encoder_len),
    "max_decoder_len": int(max_decoder_len),
    "vocab_size": int(vocab_size),
    "embedding_size": embedding_size,
    "lstm_units": lstm_units
}

with open(
    os.path.join(MODEL_DIR, "settings.json"),
    "w"
) as file:
    json.dump(settings, file, indent=4)

print("\nGramFix model trained successfully!")
print("Model and tokenizer saved in models folder.")
