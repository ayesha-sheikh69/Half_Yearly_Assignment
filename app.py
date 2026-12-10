import json
import streamlit as st
import fitz
import pytesseract
from PIL import Image
import io
import faiss
from sentence_transformers import SentenceTransformer

import shutil

tesseract_path = shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = tesseract_path

import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if "quiz_questions" not in st.session_state:
    st.session_state["quiz_questions"] = []
if "flashcards" not in st.session_state:
    st.session_state["flashcards"] = []

st.markdown(
    "<h1 style='text-align: center; color: #4F46E5;'>📚 Study Buddy AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center; font-size: 18px;'>Your Personal AI-Powered Learning Assistant</p>",
    unsafe_allow_html=True
)

st.divider()
st.header("📂 Upload Your Study Notes")

uploaded_file = st.file_uploader(
    "📄 Choose your PDF study notes",
    type=["pdf"],
    help="Only PDF files are supported."
)

if uploaded_file is not None:
    pdf_file = fitz.open(
        stream=uploaded_file.getvalue(),
        filetype="pdf"
    )

    pdf_text = ""

    for page in pdf_file:
        text = page.get_text().strip()

        if len(text) < 100:
            pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))
            image = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(image, config="--psm 6")

        pdf_text += text + "\n"

    st.success("🎉 Your PDF has been uploaded successfully!")
    st.subheader("📖 Extracted PDF Content")
    st.write(pdf_text)

    # RAG Part 1: Text Chunking
    chunk_size = 500
    chunks = [
        pdf_text[i:i + chunk_size]
        for i in range(0, len(pdf_text), chunk_size)
    ]

    st.success(f"PDF divided into {len(chunks)} chunks!")

    # RAG Part 2: Embeddings
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedding_model.encode(chunks)

    # RAG Part 3: FAISS Vector Database
    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dimension)
    faiss_index.add(embeddings.astype("float32"))
if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
else:
    st.success("✨ AI Assistant is ready!")
st.header("🤖 AI Study Assistant")
st.caption("Ask questions and get answers directly from your uploaded notes.")
question = st.text_input(
    "💬 Ask your question",
    placeholder="Example: What is the main topic of these notes?"
)

if st.button("✨ Get Answer", use_container_width=True):
    if uploaded_file is None:
        st.warning("Please upload a PDF first.")
    elif not question:
        st.warning("Please enter a question.")
    else:
        try:
            # RAG Part 4: Question Embedding
            question_embedding = embedding_model.encode([question])

            # RAG Part 5: Similarity Search
            distances, indices = faiss_index.search(
                question_embedding.astype("float32"), 3
            )

            relevant_chunks = [chunks[i] for i in indices[0]]
            context = "\n".join(relevant_chunks)

            client = genai.Client(api_key=api_key)

            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=f"""
                Answer the question using only the following relevant PDF content.

                Relevant PDF Content:
                {context}

                Question:
                {question}

                If the answer is not present in the PDF content, say:
                "I don't know based on the uploaded PDF."
                """
            )

            st.write("Answer:")
            st.write("Gemini Response:", repr(response.text))

        except Exception as e:
            st.error(f"Error: {e}")

st.divider()
st.header("📝 PDF Summary")
st.caption("Get a simple and easy-to-understand summary of your notes.")

if st.button("✨ Generate Summary", use_container_width=True):
    if uploaded_file is not None:
        with st.spinner("Generating summary..."):
            try:
                client = genai.Client(api_key=api_key)

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=f"Summarize this PDF in simple language:\n\n{pdf_text[:12000]}"
                )

                summary = response.text
                st.write(summary)

            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("Please upload a PDF first.")

    if uploaded_file is not None:
        with st.spinner("Creating MCQs..."):
            try:
                client = genai.Client(api_key=api_key)

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=f"""
Create 5 multiple-choice questions from these PDF notes.

Return ONLY valid JSON in this format:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "Exact text of the correct option"
    }}
  ]
}}

{pdf_text[:12000]}
"""
                )
                
                raw_text = (response.text or "").strip()

                if not raw_text:
                    st.error("Gemini returned an empty response. Please try again.")
                    st.stop()

                raw_text = raw_text.replace("```json", "").replace("```", "").strip()
                mcq_data = json.loads(raw_text)
                questions = mcq_data["questions"]
                st.session_state["quiz_questions"] = questions

                st.success("MCQs generated successfully!")

            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("Please upload a PDF first.")
        st.divider()
st.caption("Test your knowledge with AI-generated multiple-choice questions.")
if st.button("✨ Generate MCQs", use_container_width=True):
    if uploaded_file is not None:
        with st.spinner("Creating MCQs..."):
            try:
                client = genai.Client(api_key=api_key)

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=f"""
Create 5 multiple-choice questions from these PDF notes.

Return ONLY valid JSON in this format:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "Exact text of the correct option"
    }}
  ]
}}

PDF Content:
{pdf_text[:12000]}
"""
                )

                raw_text = (response.text or "").strip()

                if not raw_text:
                    st.error("Gemini returned an empty response. Please try again.")
                    st.stop()

                raw_text = raw_text.replace("```json", "").replace("```", "").strip()
                mcq_data = json.loads(raw_text)
                st.session_state["quiz_questions"] = mcq_data["questions"]
                st.success("MCQs generated successfully!")

            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("Please upload a PDF first.")

if st.session_state["quiz_questions"]:
    st.header("🧠 Take the Quiz")
    st.caption("Test your understanding of the uploaded study notes.")

    for i, item in enumerate(st.session_state["quiz_questions"]):
        st.write(f"**Q{i+1}. {item['question']}**")
        st.radio(
            "Choose your answer:",
            item["options"],
            key=f"quiz_question_{i}"
        )

    if st.button("✅ Submit Quiz", key="submit_quiz"):
        score = 0

        for i, item in enumerate(st.session_state["quiz_questions"]):
            selected = st.session_state.get(f"quiz_question_{i}")

            if selected == item["answer"]:
                score += 1

        st.success(
            f"Your score: {score}/{len(st.session_state['quiz_questions'])}"
        )

        for i, item in enumerate(st.session_state["quiz_questions"]):
            selected = st.session_state.get(f"quiz_question_{i}")

            if selected == item["answer"]:
                st.success(f"Q{i+1}: Correct!")
            else:
                st.error(f"Q{i+1}: Wrong!")
                st.info(f"Correct Answer: {item['answer']}")

st.caption("Revise important concepts with question-and-answer flashcards.")

if st.button("🗂️ Generate Flashcards", use_container_width=True):
    if uploaded_file is not None:
        with st.spinner("Creating Flashcards..."):
            try:
                client = genai.Client(api_key=api_key)

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=f"""
Create 5 flashcards from these PDF notes.

Return ONLY valid JSON:
{{
  "flashcards": [
    {{"question": "Question", "answer": "Answer"}}
  ]
}}

PDF Content:
{pdf_text[:12000]}
"""
                )

                raw_text = (response.text or "").strip()

                if not raw_text:
                    st.error("Gemini returned an empty response. Please try again.")
                else:
                    raw_text = raw_text.replace("```json", "").replace("```", "").strip()
                    data = json.loads(raw_text)
                    st.session_state["flashcards"] = data["flashcards"]
                    st.success("Flashcards generated successfully!")

            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("Please upload a PDF first.")

if st.session_state["flashcards"]:
    st.header("🗂️ Your Flashcards")
    st.caption("Revise your notes with these question-and-answer cards.")
for i, card in enumerate(st.session_state["flashcards"]):
        with st.expander(f"Flashcard {i+1}: {card['question']}"):
            st.write(card["answer"])