import streamlit as st

def initialize_memory():

    if "conversation_history" not in st.session_state:

        st.session_state.conversation_history = []

def add_turn(query, answer):

    initialize_memory()

    st.session_state.conversation_history.append({

        "query": query,

        "answer": answer

    })

def get_recent_history(n=5):

    initialize_memory()

    return st.session_state.conversation_history[-n:]