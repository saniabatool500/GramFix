# GramFix – AI-Based English Grammar Correction System

## Project Overview
GramFix is an AI-based English Grammar Correction System that detects and corrects grammatical errors in English sentences using a Sequence-to-Sequence Encoder-Decoder LSTM model.

## Features
- Corrects common English grammar mistakes.
- Supports subject-verb agreement, verb tenses, articles, prepositions, pronouns, and sentence structure.
- Uses an Encoder-Decoder LSTM architecture.
- Uses tokenization and padding.
- Implements Teacher Forcing during training.
- Generates corrected sentences using autoregressive prediction.
- Provides an interactive Streamlit interface.
- Evaluates predictions using BLEU score.

## Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- NLTK
- Streamlit

## Project Structure
```text
GramFix/
│
├── app.py
├── generate_dataset.py
├── check_dataset.py
├── dataset/
│   ├── grammar_dataset.csv
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
│
├── models/
│   ├── gramfix_model.keras
│   ├── tokenizer.json
│   └── settings.json
│
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   └── split_dataset.py
│
└── test_results.csv
```

## Dataset
The project uses 1,473 unique incorrect-correct sentence pairs. The dataset is divided into:
- Training: 1,178
- Validation: 147
- Testing: 148

## Model Evaluation
Average BLEU Score: 0.9229 (92.29%).

Note: BLEU measures similarity between generated and reference sentences; it is not the same as correction accuracy.

## How to Run

Install dependencies:

```bash
pip install tensorflow numpy pandas nltk streamlit
```

Run the application:

```bash
python -m streamlit run app.py
```

## Training the Model
To train the model again:

```bash
python src/train.py
```

## GitHub Repository
https://github.com/saniabatool500/GramFix

## Developed For
Artificial Neural Networks and Deep Learning Course