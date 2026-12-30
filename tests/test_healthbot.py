import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from healthbot import URGENT, HealthBot, load_records


@pytest.fixture(scope="module")
def bot():
    return HealthBot()


def test_records_are_unique():
    X, y = load_records()
    assert not X.assign(prognosis=y).duplicated().any()


def test_every_condition_has_information(bot):
    for condition in bot.model.classes_:
        assert condition in bot.descriptions
        assert bot.precautions[condition]


def test_symptom_matching(bot):
    assert bot.match("Itching") == ["itching"]
    assert "joint_pain" in bot.match("pain in joint")
    assert "headache" in bot.match("hedache")
    assert bot.match("") == [] and bot.match("zzzzqq") == []


def test_prediction(bot):
    result = bot.predict(["itching", "skin_rash", "nodal_skin_eruptions"])
    assert result[0]["condition"] == "Fungal infection"
    assert len(result) == 3
    assert result[0]["score"] >= result[1]["score"] >= result[2]["score"]


def test_bad_input_is_rejected(bot):
    with pytest.raises(ValueError):
        bot.predict([])
    with pytest.raises(ValueError):
        bot.predict(["not_a_symptom"])


def test_questions_do_not_repeat(bot):
    first = bot.next_question(["itching"])
    assert first and first != "itching"
    assert bot.next_question(["itching"], [first]) != first


def test_urgent_symptoms(bot):
    assert URGENT <= set(bot.symptoms)
    assert bot.is_urgent(["chest_pain"]) and not bot.is_urgent(["itching"])
