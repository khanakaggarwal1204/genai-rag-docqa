import streamlit as st
from retriever import Retriever

# Initialize retriever
retriever = Retriever()

# Streamlit UI
st.title("DocQA")
query = st.text_input("Ask a question about your PDFs:")

if query:
    top_chunks = retriever.get_top_chunks(query)
    for chunk in top_chunks:
        st.write(chunk)
