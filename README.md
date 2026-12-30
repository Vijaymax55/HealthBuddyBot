# HealthBuddyBot

**A chatbot that suggests which health conditions a set of symptoms most resembles, using machine learning.**

> **For learning only.** This is a student machine learning project, not medical advice. See a doctor about any health concern.

- Author: [Vijay Prakash](https://github.com/Vijaymax55)

## Features

- Web page and terminal chat
- Understands everyday wording and small typos, such as "hedache"
- Asks follow-up questions that best separate the likely conditions
- Shows the top 3 matches with a description and precautions
- Flags symptoms that can be an emergency, such as chest pain

## Run it

```bash
git clone https://github.com/Vijaymax55/HealthBuddyBot.git
cd HealthBuddyBot
pip install -r requirements.txt

streamlit run app.py        # web page
python HealthBuddyBot.py    # terminal chat
```

## Results

The training file has 4,920 rows, but only 303 are unique once repeated rows and a duplicate column are removed. The scores below use 5-fold cross-validation on those 303 records, so the model is always tested on records it has not seen. The rows with fewer symptoms are closer to a real chat.

| Symptoms given | First match correct | Correct in top 3 |
|---|---|---|
| All | 100% | 100% |
| 4 | 83% | 94% |
| 3 | 70% | 86% |
| 2 | 58% | 75% |

Reproduce with `python evaluate.py`.

**Limits:** the dataset is small and tidy, covers only 41 conditions, and does not reflect how common each one is. Real symptoms are much messier, so expect lower accuracy on real people.

## How it works

1. Clean the data and remove repeated records
2. Train a random forest on 131 yes/no symptoms
3. Match the user's words to known symptoms
4. Ask the questions that best separate the top 5 conditions
5. Show the closest matches

## Files

| File | Contents |
|---|---|
| `healthbot.py` | Data cleaning, symptom matching and prediction |
| `app.py` | Web page (Streamlit) |
| `HealthBuddyBot.py` | Terminal chat |
| `evaluate.py` | Accuracy test |
| `tests/` | Automated tests, run with `pytest` |
| `Medical_Data/`, `MasterData/` | Training data, descriptions and precautions |
| `test.ipynb` | Early data exploration |
