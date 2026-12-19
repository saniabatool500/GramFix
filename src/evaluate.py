
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


# File paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = load_model(
    os.path.join(BASE_DIR, "models", "gramfix_model.keras")
)

with open(os.path.join(BASE_DIR, "models", "tokenizer.json"), "r") as f:
    tokenizer = tokenizer_from_json(f.read())

test_data = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "test.csv")
)

# Model input lengths
input_length = int(model.input[0].shape[1])
target_length = int(model.input[1].shape[1])

# Find START and END tokens automatically
word_index = tokenizer.word_index

start_id = next(
    (v for k, v in word_index.items() if "start" in k.lower()),
    None
)

end_id = next(
    (v for k, v in word_index.items() if "end" in k.lower()),
    None
)

if start_id is None or end_id is None:
    print("ERROR: START or END token not found!")
    print("Available special tokens:")
    print({k: v for k, v in word_index.items() if k.startswith("<")})
    exit()

print("START token ID:", start_id)
print("END token ID:", end_id)


# Encoder
encoder_lstm = model.get_layer("lstm")

encoder_model = Model(
    model.input[0],
    [encoder_lstm.output[1], encoder_lstm.output[2]]
)


# Decoder
decoder_embedding = model.get_layer("embedding_1")
decoder_lstm = model.get_layer("lstm_1")
dense = model.get_layer("dense")

units = decoder_lstm.units

token_input = tf.keras.Input(shape=(1,))
hidden_input = tf.keras.Input(shape=(units,))
cell_input = tf.keras.Input(shape=(units,))

embedded = decoder_embedding(token_input)

output, hidden, cell = decoder_lstm(
    embedded,
    initial_state=[hidden_input, cell_input]
)

output = dense(output)

decoder_model = Model(
    [token_input, hidden_input, cell_input],
    [output, hidden, cell]
)


# Sentence correction
def correct_sentence(sentence):

    sequence = tokenizer.texts_to_sequences([sentence])

    padded = pad_sequences(
        sequence,
        maxlen=input_length,
        padding="post"
    )

    hidden, cell = encoder_model.predict(padded, verbose=0)

    current_token = np.array([[start_id]])
    words = []

    for _ in range(target_length):

        prediction, hidden, cell = decoder_model.predict(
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

    return " ".join(words)


# BLEU evaluation
scores = []
results = []

smooth = SmoothingFunction().method1

print("\n===== GRAMFIX EVALUATION =====")

for index, row in test_data.iterrows():

    original = str(row["incorrect"])
    actual = str(row["corrected"])

    predicted = correct_sentence(original)

    score = sentence_bleu(
        [actual.lower().split()],
        predicted.lower().split(),
        smoothing_function=smooth
    )

    scores.append(score)

    results.append({
        "Incorrect": original,
        "Actual": actual,
        "Predicted": predicted,
        "BLEU": round(score, 4)
    })

    print("Testing:", index + 1, "/", len(test_data))


# Results
average_bleu = np.mean(scores)

print("\nTotal test sentences:", len(test_data))
print("Average BLEU Score:", round(average_bleu, 4))
print("BLEU Percentage:", round(average_bleu * 100, 2), "%")


# Save results
result_df = pd.DataFrame(results)

result_df.to_csv(
    os.path.join(BASE_DIR, "test_results.csv"),
    index=False
)

print("\nResults saved successfully!")
print("\nFirst 10 predictions:")
print(result_df.head(10).to_string(index=False))
