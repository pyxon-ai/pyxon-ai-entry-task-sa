from transformers import pipeline
from embedding import model

# Load Arabic generator
generator = pipeline("text-generation", model="aubmindlab/aragpt2-base")

def retrieve(query, index, chunks, k=3):
    query_embedding = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, k)

    retrieved_text = " ".join([chunks[i] for i in indices[0]])
    return retrieved_text


def generate_answer(query, retrieved_text):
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