# demo.py
import gradio as gr
from main import retrieve_and_generate  # we’ll wrap your pipeline in a function

# Wrap your main pipeline into a function
def retrieve_and_generate(query):
    # Everything from your main.py RAG pipeline
    from file_readers import read_pdf
    from preprocessing import fix_rtl_text, clean_arabic_text
    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np
    from transformers import pipeline

    # Load model
    model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

    # Read PDF (or use your cleaned text from main.py)
    file_path = "data/Arabic_Document.pdf"
    text = read_pdf(file_path)
    text = fix_rtl_text(text)
    cleaned_text = clean_arabic_text(text)

    # Chunking
    def simple_chunk(text, chunk_size=200, overlap=50):
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = words[i:i + chunk_size]
            chunks.append(" ".join(words[i:i + chunk_size]))
        return chunks

    chunks = simple_chunk(cleaned_text)
    embeddings = model.encode(chunks, convert_to_numpy=True)

    # FAISS
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    # Retrieve top chunk
    query_emb = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_emb, 1)
    retrieved_text = chunks[indices[0][0]]

    # Generate answer
    generator = pipeline("text-generation", model="aubmindlab/aragpt2-base")
    prompt = f"""
اقرأ النص التالي ثم أجب على السؤال بشكل واضح ومختصر.

النص:
{retrieved_text}

السؤال:
{query}

الإجابة:
"""
    response = generator(prompt, max_length=300, do_sample=True)
    return response[0]['generated_text']


iface = gr.Interface(fn=retrieve_and_generate, inputs="text", outputs="text", title="Pyxon AI Task")
iface.launch(share=True)    