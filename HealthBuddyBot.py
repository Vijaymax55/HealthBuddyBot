"""Chat with HealthBuddyBot in the terminal."""
from healthbot import DISCLAIMER, URGENT_ADVICE, HealthBot, label

MAX_QUESTIONS = 6


def ask_yes_no(question):
    while True:
        answer = input(f"{question} (yes/no): ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer yes or no.")


def choose(options):
    if len(options) == 1:
        return options[0]
    for number, option in enumerate(options, start=1):
        print(f"  {number}. {label(option)}")
    while True:
        answer = input(f"Which one? (1-{len(options)}, or 0 for none): ").strip()
        if answer.isdigit() and int(answer) <= len(options):
            return options[int(answer) - 1] if int(answer) else None
        print("Please enter one of the numbers.")


def main():
    print(f"HealthBuddyBot\n{DISCLAIMER}\n")
    bot = HealthBot()
    symptoms = []
    while True:
        text = input("Symptom (press Enter when finished): " if symptoms else "What symptom do you have? ").strip()
        if not text:
            if symptoms:
                break
            continue
        options = bot.match(text)
        if not options:
            print("I don't know that symptom. Try another word, such as 'headache' or 'cough'.")
            continue
        symptom = choose(options)
        if symptom and symptom not in symptoms:
            symptoms.append(symptom)
            print(f"  Added: {label(symptom)}")

    asked = []
    while len(asked) < MAX_QUESTIONS and not bot.is_urgent(symptoms):
        question = bot.next_question(symptoms, asked)
        if question is None:
            break
        asked.append(question)
        if ask_yes_no(f"Do you also have {label(question)}?"):
            symptoms.append(question)

    if bot.is_urgent(symptoms):
        print(f"\nURGENT: {URGENT_ADVICE}")
    print("\nClosest matches in the training data:")
    results = bot.predict(symptoms)
    for r in results:
        print(f"  {r['condition']}: match strength {r['score']:.0%}")
    best = results[0]
    print(f"\n{best['condition']}\n{best['description']}")
    if best["precautions"]:
        print("Suggested precautions: " + "; ".join(best["precautions"]))
    print(f"\n{DISCLAIMER}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")
