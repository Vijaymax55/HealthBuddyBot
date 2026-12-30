"""Core logic for HealthBuddyBot: data loading, symptom matching and prediction."""
import csv
import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).parent
URGENT = {
    "chest_pain", "breathlessness", "weakness_of_one_body_side", "slurred_speech",
    "altered_sensorium", "coma", "stomach_bleeding", "acute_liver_failure",
}
URGENT_ADVICE = "One or more of these symptoms can be an emergency. Call your local emergency number or go to a hospital now."
DISCLAIMER = "For learning only. This is not medical advice; see a doctor about any health concern."


def clean_symptom(name):
    return re.sub(r"[\s_]+", "_", name.strip().lower())


def label(symptom):
    return symptom.replace("_", " ")


def load_records(path=ROOT / "Medical_Data" / "Training.csv"):
    """Return unique records. The source file repeats each one many times."""
    data = pd.read_csv(path).drop(columns="fluid_overload.1", errors="ignore")
    data["prognosis"] = data["prognosis"].str.strip()
    data.columns = [c if c == "prognosis" else clean_symptom(c) for c in data.columns]
    data = data.drop_duplicates().reset_index(drop=True)
    return data.drop(columns="prognosis"), data["prognosis"]


def _read_rows(name):
    with open(ROOT / "MasterData" / name, encoding="utf-8", newline="") as f:
        return [[cell.strip() for cell in row] for row in csv.reader(f) if row]


def new_model():
    return RandomForestClassifier(n_estimators=200, random_state=0)


class HealthBot:
    def __init__(self):
        X, y = load_records()
        self.symptoms = list(X.columns)
        self.model = new_model().fit(X.to_numpy(), y)
        self.rates = X.groupby(y).mean().loc[self.model.classes_].to_numpy()
        # One condition is spelled differently in the description file
        self.descriptions = {r[0].replace("hemorrhoids", "hemmorhoids"): r[1]
                             for r in _read_rows("symptom_Description.csv")}
        self.precautions = {r[0]: [p for p in r[1:] if p] for r in _read_rows("symptom_precaution.csv")}

    def match(self, text, limit=6):
        """Find known symptoms that fit what the user typed."""
        query = clean_symptom(text)
        if not query:
            return []
        if query in self.symptoms:
            return [query]
        found = [s for s in self.symptoms if query in s]
        words = set(query.split("_"))
        found += [s for s in self.symptoms if s not in found and words & set(s.split("_")) - {"of", "in", "and", "the"}]
        found += [s for s in difflib.get_close_matches(query, self.symptoms, n=3, cutoff=0.75) if s not in found]
        return found[:limit]

    def _scores(self, symptoms):
        unknown = set(symptoms) - set(self.symptoms)
        if unknown:
            raise ValueError(f"Unknown symptoms: {sorted(unknown)}")
        if not symptoms:
            raise ValueError("Give at least one symptom")
        row = np.array([[int(s in symptoms) for s in self.symptoms]])
        return self.model.predict_proba(row)[0]

    def predict(self, symptoms, top=3):
        """Return the best matches as dicts, strongest first."""
        scores = self._scores(symptoms)
        return [{"condition": name, "score": float(scores[i]),
                 "description": self.descriptions.get(name, "No description available."),
                 "precautions": self.precautions.get(name, [])}
                for i in np.argsort(-scores, kind="stable")[:top]
                for name in [self.model.classes_[i]]]

    def next_question(self, symptoms, asked=()):
        """Pick the symptom that best separates the conditions still in play."""
        scores = self._scores(symptoms)
        top = np.argsort(-scores, kind="stable")[:5]
        weight = scores[top] / scores[top].sum()
        chance = weight @ self.rates[top]
        value = weight @ (self.rates[top] - chance) ** 2
        for i in np.argsort(-value, kind="stable"):
            if value[i] <= 0:
                return None
            if self.symptoms[i] not in set(symptoms) | set(asked):
                return self.symptoms[i]
        return None

    @staticmethod
    def is_urgent(symptoms):
        return bool(URGENT & set(symptoms))
