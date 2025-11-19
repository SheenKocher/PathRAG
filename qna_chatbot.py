import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util

def quantize_embedding(embedding: np.ndarray, bits=8) -> tuple:
    min_val = embedding.min()
    max_val = embedding.max()
    scale = (2**bits - 1) / (max_val - min_val)
    quantized = np.round((embedding - min_val) * scale).astype(np.uint8)
    return quantized, min_val, max_val

def dequantize_embedding(quantized: np.ndarray, min_val: float, max_val: float, bits=8) -> np.ndarray:
    scale = (max_val - min_val) / (2**bits - 1)
    return (quantized * scale + min_val).astype(np.float32)

def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    return dot_product / (norm1 * norm2)

class AdvancedVectorCache:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.cache = {}

    def add_to_cache(self, question, answer):
        embedding = self.model.encode(question)
        quantized_embedding, min_val, max_val = quantize_embedding(embedding)

        self.cache[question] = {
            "answer": answer,
            "embedding": quantized_embedding,
            "min_val": min_val,
            "max_val": max_val
        }

    def get_best_cached_response(self, new_question, similarity_threshold=0.8):
        if not self.cache:
            return None

        new_question_embedding = self.model.encode(new_question)

        best_similarity = -1
        best_answer = None

        for question, data in self.cache.items():
            cached_embedding = dequantize_embedding(data["embedding"], data["min_val"], data["max_val"])
            similarity = cosine_similarity(new_question_embedding, cached_embedding)

            if similarity > best_similarity:
                best_similarity = similarity
                best_answer = data["answer"]

        if best_similarity > similarity_threshold:
            return best_answer
        return None

class QnAChatbot:
    def __init__(self):
        self.cache = AdvancedVectorCache()
        self._initialize_cache()

    def _initialize_cache(self):
        predefined_qa = {
            "What is your name?": "I am a Q&A chatbot with an advanced vector-based cache.",
            "What is the capital of France?": "The capital of France is Paris.",
            "Who wrote 'To Kill a Mockingbird'?": "Harper Lee wrote 'To Kill a Mockingbird'.",
        }
        for q, a in predefined_qa.items():
            self.cache.add_to_cache(q, a)

    def answer_question(self, question):
        answer = self.cache.get_best_cached_response(question)
        if answer:
            return answer

        new_answer = f"This is a new answer for '{question}'"
        self.cache.add_to_cache(question, new_answer)
        return new_answer

if __name__ == "__main__":
    chatbot = QnAChatbot()
    questions = [
        "What is your name?",
        "What is the capital of France?",
        "Who is the author of 'To Kill a Mockingbird'?",
        "What is the weather like today?",
    ]
    for q in questions:
        print(f"Question: {q}")
        print(f"Answer: {chatbot.answer_question(q)}\n")
