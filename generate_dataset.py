import pandas as pd
import os
from itertools import product

# Dataset folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

data = set()

def add(incorrect, corrected):
    if incorrect != corrected:
        data.add((incorrect, corrected))


# 1. SUBJECT-VERB AGREEMENT
subjects = [
    ("She", True), ("He", True), ("My brother", True),
    ("The teacher", True), ("They", False), ("We", False),
    ("My friends", False), ("The students", False)
]

verbs = [
    ("go", "goes"), ("play", "plays"),
    ("watch", "watches"), ("study", "studies"),
    ("eat", "eats"), ("work", "works"),
    ("read", "reads"), ("write", "writes")
]

objects = ["football", "English", "cricket", "books",
           "to school", "in the garden"]

for (subject, singular), (base, third), obj in product(subjects, verbs, objects):
    correct_verb = third if singular else base
    wrong_verb = base if singular else third
    add(f"{subject} {wrong_verb} {obj}.",
        f"{subject} {correct_verb} {obj}.")


# 2. VERB TENSES
tense_subjects = ["I", "We", "They", "You", "My friends"]
past_verbs = [
    ("go", "went"), ("eat", "ate"), ("write", "wrote"),
    ("see", "saw"), ("buy", "bought"), ("take", "took"),
    ("come", "came"), ("drink", "drank")
]
time_words = ["yesterday", "last night", "last week", "last month"]
places = ["to school", "to the market", "to the office", "home"]

for subject, (base, past), time, place in product(
        tense_subjects, past_verbs, time_words, places):
    add(f"{subject} {base} {place} {time}.",
        f"{subject} {past} {place} {time}.")


# 3. ARTICLES
vowel_words = [
    "apple", "orange", "umbrella", "elephant", "engineer",
    "egg", "ice cream", "owl", "airplane", "honest man"
]

people = ["I", "She", "He", "We", "They", "My mother",
          "My father", "My friend"]

for person, word in product(people, vowel_words):
    add(f"{person} bought a {word}.",
        f"{person} bought an {word}.")


# 4. PREPOSITIONS
prepositions = [
    ("interested on", "interested in"),
    ("good in", "good at"),
    ("afraid from", "afraid of"),
    ("depend of", "depend on"),
    ("listen music", "listen to music"),
    ("wait since", "wait for"),
    ("married with", "married to"),
    ("angry on", "angry with"),
    ("believe on", "believe in"),
    ("arrived to", "arrived at")
]

people = ["I am", "She is", "He is", "They are",
          "We are", "My brother is", "My friends are"]

topics = ["mathematics", "English", "science", "music"]

for person, (wrong, right), topic in product(
        people, prepositions, topics):
    add(f"{person} {wrong} {topic}.",
        f"{person} {right} {topic}.")


# 5. PRONOUNS
pronoun_pairs = [
    ("Me", "I"), ("Him", "He"), ("Her", "She"),
    ("Them", "They"), ("Us", "We")
]

actions = [
    "am going to school", "is playing football",
    "are studying English", "was reading a book",
    "are watching television"
]

for (wrong, right), action in product(pronoun_pairs, actions):
    if wrong in ["Me", "Us"]:
        correct_action = "are " + action.split(" ", 1)[1] if action.startswith("am ") else action
    elif wrong == "Them":
        correct_action = "are " + action.split(" ", 1)[1] if action.startswith("is ") else action
    else:
        correct_action = action

    if wrong == "Me":
        correct_action = "am going to school" if action == "am going to school" else action

    add(f"{wrong} {action}.", f"{right} {correct_action}.")


# 6. SENTENCE STRUCTURE
first_parts = [
    "I was tired", "She was hungry", "He was ill",
    "They were late", "We were busy", "It was raining",
    "The weather was cold", "My brother was sleeping"
]

second_parts = [
    "I went to bed", "she ate food", "he stayed home",
    "they missed the bus", "we finished our work",
    "she took an umbrella", "they called the teacher",
    "we cancelled the match"
]

for first, second in product(first_parts, second_parts):
    add(f"Because {first}, so {second}.",
        f"Because {first}, {second}.")


# Save dataset
df = pd.DataFrame(list(data), columns=["incorrect", "corrected"])

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

file_path = os.path.join(DATASET_DIR, "grammar_dataset.csv")
df.to_csv(file_path, index=False)

print("Dataset generated successfully!")
print("Total unique sentence pairs:", len(df))
print("Saved at:", file_path)