
import ollama
import streamlit as st
import pandas as pd
import torch
import random
import hashlib

from io import BytesIO
from pathlib import Path
from pypdf import PdfReader
from diffusers import StableDiffusionPipeline


# ==========================================
# CONFIGURATION
# ==========================================

LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"

EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"

IMAGE_MODEL = "runwayml/stable-diffusion-v1-5"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NotebookLLM",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 NotebookLLM")
st.caption("Document RAG + AI Image Generation")


# ==========================================
# DOCUMENT PROCESSING
# ==========================================

def extract_text(uploaded_file):

    filename = uploaded_file.name
    file_bytes = uploaded_file.getvalue()

    if filename.endswith(".txt"):

        return file_bytes.decode("utf-8", errors="ignore")

    elif filename.endswith(".pdf"):

        reader = PdfReader(BytesIO(file_bytes))

        pages = []

        for page in reader.pages:
            pages.append(page.extract_text() or "")

        return "\n".join(pages)

    elif filename.endswith(".csv"):

        df = pd.read_csv(BytesIO(file_bytes))

        return df.to_string(index=False)

    else:
        raise ValueError("Unsupported file format")


def chunk_text(text, chunk_size=500, overlap=100):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    return chunks


# ==========================================
# RAG: VECTOR DATABASE
# ==========================================

def create_vector_db(uploaded_files):

    vector_db = []

    for file in uploaded_files:

        text = extract_text(file)

        chunks = chunk_text(text)

        for chunk in chunks:

            embedding = ollama.embed(
                model=EMBEDDING_MODEL,
                input=chunk
            )["embeddings"][0]

            vector_db.append({
                "text": chunk,
                "embedding": embedding,
                "source": file.name
            })

    return vector_db


# ==========================================
# RAG: COSINE SIMILARITY
# ==========================================

def cosine_similarity(vec1, vec2):

    dot_product = sum(
        a * b for a, b in zip(vec1, vec2)
    )

    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


# ==========================================
# RAG: RETRIEVAL
# ==========================================

def retrieve(query, vector_db, top_k=3):

    query_embedding = ollama.embed(
        model=EMBEDDING_MODEL,
        input=query
    )["embeddings"][0]

    results = []

    for item in vector_db:

        score = cosine_similarity(
            query_embedding,
            item["embedding"]
        )

        results.append({
            "text": item["text"],
            "source": item["source"],
            "score": score
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:top_k]


# ==========================================
# RAG: LANGUAGE MODEL
# ==========================================

def generate_answer(query, results):

    context = "\n\n".join(
        [
            f"Source: {item['source']}\n{item['text']}"
            for item in results
        ]
    )

    system_prompt = f"""
You are a helpful document-based AI assistant.

Answer using only the provided context.

If the information is insufficient,
say that you don't know.

Do not invent information.

Retrieved Context:
{context}
"""

    stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": query
            }
        ],
        stream=True
    )

    for chunk in stream:
        yield chunk["message"]["content"]


# ==========================================
# IMAGE GENERATION: DEVICE
# ==========================================

def get_device():

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


# ==========================================
# IMAGE GENERATION: MODEL
# ==========================================

@st.cache_resource(show_spinner="Loading Stable Diffusion...")
def load_image_model():

    device = get_device()

    dtype = (
        torch.float16
        if device in ("cuda", "mps")
        else torch.float32
    )

    pipe = StableDiffusionPipeline.from_pretrained(
        IMAGE_MODEL,
        torch_dtype=dtype
    )

    pipe = pipe.to(device)

    pipe.enable_attention_slicing()

    return pipe


# ==========================================
# IMAGE GENERATION
# ==========================================

def generate_image(
    prompt,
    negative_prompt,
    steps,
    guidance_scale,
    seed
):

    if seed < 0:
        seed = random.randint(0, 2**32 - 1)

    pipe = load_image_model()

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(seed)

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        width=512,
        height=512,
        generator=generator
    )

    return result.images[0], seed


# ==========================================
# SESSION STATE
# ==========================================

if "vector_db" not in st.session_state:
    st.session_state.vector_db = []

if "document_hash" not in st.session_state:
    st.session_state.document_hash = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# APPLICATION TABS
# ==========================================

rag_tab, image_tab = st.tabs([
    "📚 Document RAG",
    "🎨 Image Generation"
])


# ==========================================
# TAB 1: DOCUMENT RAG
# ==========================================

with rag_tab:

    st.header("Chat with your Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF, CSV or TXT files",
        type=["pdf", "csv", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files:

        hasher = hashlib.sha256()

        for file in uploaded_files:
            hasher.update(file.name.encode())
            hasher.update(file.getvalue())

        current_hash = hasher.hexdigest()

        if current_hash != st.session_state.document_hash:

            try:

                with st.spinner("Processing documents..."):

                    vector_db = create_vector_db(uploaded_files)

                    st.session_state.vector_db = vector_db

                    st.session_state.document_hash = current_hash

                    st.session_state.messages = []

                st.success(
                    f"Indexed {len(vector_db)} chunks successfully!"
                )

            except Exception as e:

                st.error(f"Document processing error: {e}")

                st.stop()

        st.write(f"Documents uploaded: {len(uploaded_files)}")

        top_k = st.slider(
            "Number of retrieved chunks",
            1, 10, 3
        )

        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

        # Display previous messages

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message["role"] == "assistant":

                    with st.expander("Retrieved Sources"):

                        for source in message["sources"]:

                            st.write(
                                f"Source: {source['source']}"
                            )

                            st.write(source["text"])

        query = st.chat_input(
            "Ask a question about your documents..."
        )

        if query:

            st.session_state.messages.append({
                "role": "user",
                "content": query
            })

            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):

                try:

                    with st.spinner("Retrieving relevant chunks..."):

                        results = retrieve(
                            query,
                            st.session_state.vector_db,
                            top_k
                        )

                    response = st.write_stream(
                        generate_answer(query, results)
                    )

                    with st.expander("Retrieved Sources"):

                        for source in results:

                            st.markdown(
                                f"**{source['source']}** "
                                f"(Score: {source['score']:.3f})"
                            )

                            st.write(source["text"])

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response,
                        "sources": results
                    })

                except Exception as e:

                    st.error(f"RAG error: {e}")

    else:

        st.info("Upload documents to start chatting.")


# ==========================================
# TAB 2: IMAGE GENERATION
# ==========================================

with image_tab:

    st.header("Text to Image Generation")

    prompt = st.text_area(
        "Enter your image prompt",
        placeholder="A futuristic city at sunset..."
    )

    negative_prompt = st.text_area(
        "Negative prompt",
        placeholder="Blurry, distorted, low quality..."
    )

    col1, col2 = st.columns(2)

    with col1:

        steps = st.slider(
            "Inference Steps",
            1, 50, 25
        )

        guidance_scale = st.slider(
            "Guidance Scale",
            1.0, 15.0, 7.5, 0.5
        )

    with col2:

        seed = st.number_input(
            "Seed (-1 for random)",
            value=-1,
            step=1
        )

        st.write(f"Device: {get_device().upper()}")

    if st.button("Generate Image", type="primary"):

        if not prompt.strip():

            st.warning("Enter a prompt first.")

        else:

            try:

                with st.spinner("Generating image..."):

                    image, active_seed = generate_image(
                        prompt,
                        negative_prompt,
                        steps,
                        guidance_scale,
                        int(seed)
                    )

                st.success("Image generated!")

                st.image(
                    image,
                    caption=f"Seed: {active_seed}",
                    use_container_width=True
                )

                output_path = (
                    OUTPUT_DIR /
                    f"generated_{active_seed}.png"
                )

                image.save(output_path)

                with open(output_path, "rb") as f:

                    st.download_button(
                        "Download Image",
                        data=f,
                        file_name=output_path.name,
                        mime="image/png"
                    )

            except Exception as e:

                st.error(f"Image generation error: {e}")
