import streamlit as st
from transformers import pipeline
import pdfplumber

st.title("StudyMate PDF Q&A")

# Upload PDF
pdf_file = st.file_uploader("Upload PDF", type="pdf")
question = st.text_input("Enter your question")

# Load Hugging Face model once
@st.cache_resource
def load_model():
    return pipeline(
        "question-answering",
        model="deepset/roberta-base-squad2"
    )

# Show a spinner while loading the model
with st.spinner("Loading model..."):
    qa_pipeline = load_model()

# When user clicks Ask
if st.button("Ask"):
    if not pdf_file:
        st.warning("Please upload a PDF first!")
    elif not question.strip():
        st.warning("Please enter a question!")
    else:
        try:
            # Extract text from PDF
            text = ""
            with pdfplumber.open(pdf_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"

            if not text.strip():
                st.warning("PDF has no readable text.")
            else:
                # Get answer
                with st.spinner("Processing your question..."):
                    result = qa_pipeline(question=question, context=text)
                st.write("Answer:", result.get("answer", "No answer"))

        except Exception as e:
            st.error(f"An error occurred: {e}")