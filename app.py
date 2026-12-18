
import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="AI Customer Support Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Load saved model
@st.cache_resource
def load_model():
    vectorizer = joblib.load("vectorizer.pkl")
    question_vectors = joblib.load("question_vectors.pkl")
    df = pd.read_pickle("customer_support_data.pkl")
    return vectorizer, question_vectors, df

vectorizer, question_vectors, df = load_model()

# Chatbot title
st.title("🤖 AI Customer Support Chatbot")
st.write("Welcome! Ask me anything about customer support.")

st.divider()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Find the most relevant answer
def get_response(user_question):

    query_vector = vectorizer.transform([user_question])

    similarities = cosine_similarity(
        query_vector,
        question_vectors
    ).flatten()

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    # Avoid returning unrelated answers
    if best_score < 0.10:
        return (
            "I'm sorry, I couldn't find a relevant answer. "
            "Could you please explain your question differently?",
            None,
            best_score
        )

    answer = df.iloc[best_index]["response"]
    category = df.iloc[best_index]["category"]
    intent = df.iloc[best_index]["intent"]

    return answer, category, best_score

# User input
user_question = st.chat_input("Type your customer support question...")

if user_question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.write(user_question)

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Finding the best answer..."):

            answer, category, score = get_response(user_question)

        st.write(answer)

        if category is not None:
            st.caption(f"Category: {category}")
            st.caption(f"Match confidence: {score:.2%}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

# Sidebar
with st.sidebar:
    st.header("About")
    st.write("AI Customer Support Chatbot")
    st.write("Dataset: Bitext Customer Support")
    st.write(f"Training records: {len(df):,}")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
