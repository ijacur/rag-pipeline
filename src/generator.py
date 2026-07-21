import os
import logging
from google import genai
from google.genai import types
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class RAGGenerator:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY is not set. Generation will fail.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = "gemini-2.5-flash"
        
    def generate(self, query: str, context_docs: list) -> str:
        if not context_docs:
            return "I don't have enough context to answer this question."
            
        context_str = "\n\n---\n\n".join([doc.document for doc in context_docs])
        
        prompt = f"""
        You are a helpful AI assistant. Answer the user's question using ONLY the provided context.
        If the context does not contain the answer, say "I cannot answer this based on the provided context."
        
        Context:
        {context_str}
        
        Question:
        {query}
        
        Answer:
        """
        
        logger.info("Calling Gemini for generation...")
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                )
            )
            return response.text
        except Exception as e:
            logger.error(f"Error calling Gemini: {e}")
            return f"Error generating answer: {str(e)}"
