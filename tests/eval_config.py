import sys
sys.path.append('e:/projects/finsightai/')

from deepeval.models.base_model import DeepEvalBaseLLM
from src.setup import get_llm

class GroqDeepEvalWrapper(DeepEvalBaseLLM): # to bypass default OpenAI eval
    def __init__(self, model_name="llama-3.1-70b-versatile"):
        self.model_name = model_name

    def load_model(self):
        return get_llm()

    def generate(self, prompt: str) -> str:
        chat_model = self.load_model()
        return str(chat_model.complete(prompt)) # format to string response

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return self.model_name

groq_judge = GroqDeepEvalWrapper()