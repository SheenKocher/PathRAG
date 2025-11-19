import torch
from sentence_transformers import SentenceTransformer, util

class VectorCache:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.questions = []
        self.answers = []
        self.question_embeddings = []

    def add_to_cache(self, question, answer):
        self.questions.append(question)
        self.answers.append(answer)
        self.question_embeddings.append(self.model.encode(question, convert_to_tensor=True))

    def get_answer(self, new_question):
        if not self.questions:
            return None

        new_question_embedding = self.model.encode(new_question, convert_to_tensor=True)

        # Stack the list of tensors into a single tensor for comparison
        stacked_embeddings = torch.stack(self.question_embeddings)

        cos_scores = util.pytorch_cos_sim(new_question_embedding, stacked_embeddings)[0]
        best_match_idx = cos_scores.argmax()

        if cos_scores[best_match_idx] > 0.8:
            return self.answers[best_match_idx]
        return None

class QnAChatbot:
    def __init__(self):
        self.cache = VectorCache()
        self._initialize_cache()

    def _initialize_cache(self):
        predefined_qa = {
            "What is your name?": "I am a Q&A chatbot with a vector-based cache.",
            "What is the capital of France?": "The capital of France is Paris.",
            "Who wrote 'To Kill a Mockingbird'?": "Harper Lee wrote 'To Kill a Mockingbird'.",
        }
        for q, a in predefined_qa.items():
            self.cache.add_to_cache(q, a)

    def answer_question(self, question):
        answer = self.cache.get_answer(question)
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
