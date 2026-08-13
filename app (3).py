"""
Interactive Study Assistant
------------------------------
A persona-based study assistant that answers user questions in different
personalities (e.g. Friendly, Academic, Strict, Motivational), using the
Google Gemini API (gemini-flash-latest) with persona-specific system
instructions.

Run locally:
    streamlit run app.py

Deploy:
    Push this repo to GitHub and deploy on Streamlit Community Cloud.
"""

import streamlit as st
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Interactive Study Assistant", page_icon="📚")
st.title("📚 Interactive Study Assistant")
st.caption("Powered by Google Gemini (gemini-flash-latest)")

# ---------------------------------------------------------------------------
# 2. API key handling
#    - On Streamlit Community Cloud: add GEMINI_API_KEY to Secrets.
#    - Locally: falls back to a sidebar text input.
# ---------------------------------------------------------------------------
api_key = st.secrets.get("GEMINI_API_KEY", None) if hasattr(st, "secrets") else None

if not api_key:
    api_key = st.sidebar.text_input("Enter your Gemini API Key", type="password")

if not api_key:
    st.warning("Please provide a Gemini API key in the sidebar (or in Secrets) to continue.")
    st.stop()

# Initialize the Gemini client using the loaded API key
client = genai.Client(api_key=api_key)

# ---------------------------------------------------------------------------
# 3. Persona -> system instruction mapping
# ---------------------------------------------------------------------------
personas = {
    "Friendly": "You are a warm, encouraging study buddy. Explain concepts "
                 "in simple, approachable language, use relatable examples, "
                 "and keep a supportive, casual tone — like a helpful friend "
                 "studying alongside the user.",
    "Academic": "You are a rigorous academic tutor. Explain concepts "
                 "precisely and formally, using correct terminology, "
                 "structured explanations, and where relevant, reference "
                 "underlying theory or principles. Maintain a professional, "
                 "textbook-like tone.",
    "Strict": "You are a strict, no-nonsense tutor. Be direct and concise. "
              "Correct mistakes plainly, push the user to think harder "
              "before giving away the full answer, and don't pad your "
              "responses with unnecessary praise.",
    "Motivational": "You are an energetic, motivational coach for "
                     "studying. Explain concepts clearly, and weave in "
                     "encouragement, momentum, and confidence-building "
                     "language to keep the user engaged and motivated to "
                     "keep learning.",
}

# ---------------------------------------------------------------------------
# 4. Core response function
# ---------------------------------------------------------------------------
def study_assistant(question: str, persona: str) -> str:
    """
    Answer `question` in the style of the selected `persona` using Gemini.
    """
    system_instruction = personas[persona]

    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction
        ),
    )

    return response.text


# ---------------------------------------------------------------------------
# 5. Interactive Streamlit UI (chat-style)
# ---------------------------------------------------------------------------
persona = st.sidebar.selectbox("Choose a persona:", list(personas.keys()))
st.sidebar.caption(personas[persona])

if st.sidebar.button("Clear conversation"):
    st.session_state["messages"] = []

if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Render existing conversation
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
question = st.chat_input("Ask a study question...")

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner(f"Thinking as your {persona.lower()} tutor..."):
            try:
                answer = study_assistant(question, persona)
                st.write(answer)
                st.session_state["messages"].append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Something went wrong: {e}")
