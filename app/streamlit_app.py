import streamlit as st
from src.main import build_pipeline

st.title("🩺 Medical RAG Chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

pipeline = build_pipeline()

query = st.text_input("Ask a medical question")

if st.button("Submit"):
    response = pipeline.run(query)
    st.session_state.history.append((query, response))

for q, r in st.session_state.history:
    st.write("You:", q)
    st.write("DoctorBot:", r)
