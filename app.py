"""HealthBuddyBot web page. Run with: streamlit run app.py"""
import streamlit as st

from healthbot import DISCLAIMER, URGENT_ADVICE, HealthBot, label

st.set_page_config(page_title="HealthBuddyBot", page_icon="🩺")
get_bot = st.cache_resource(HealthBot)
bot = get_bot()

st.title("HealthBuddyBot")
st.write("Choose your symptoms to see which conditions they resemble.")
st.info(DISCLAIMER)

symptoms = st.multiselect("Symptoms", sorted(bot.symptoms), format_func=label, placeholder="Type to search")
if symptoms:
    if bot.is_urgent(symptoms):
        st.error(URGENT_ADVICE)
    if len(symptoms) < 3:
        st.warning("Add at least 3 symptoms for a more useful result.")
    question = bot.next_question(symptoms)
    if question:
        st.write(f"To narrow this down: do you also have **{label(question)}**? If so, add it above.")
    st.subheader("Closest matches")
    for i, r in enumerate(bot.predict(symptoms)):
        with st.expander(f"{r['condition']} (match strength {r['score']:.0%})", expanded=i == 0):
            st.write(r["description"])
            for p in r["precautions"]:
                st.write(f"- {p}")
    st.caption("Match strength compares the conditions in this dataset. It is not the chance that you have one.")
