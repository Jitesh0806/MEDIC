from __future__ import annotations
import os
from typing import Iterable, List, Tuple
from langchain.chains import LLMChain
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
class LangchainAgent:
    def __init__(self, model: str = "gpt-3.5-turbo", temperature: float = 0.2) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            self.llm = None
            return
        self.llm = ChatOpenAI(model=model, temperature=temperature, openai_api_key=api_key)
    def _ensure_llm(self) -> None:
        if self.llm is None:
            raise RuntimeError("OPENAI_API_KEY is not set. "
                               "Create a .env file with OPENAI_API_KEY=your_key or set it in your environment.")
    def query(self, prompt_text: str) -> str:
        self._ensure_llm()
        prompt = PromptTemplate.from_template("{input}")
        chain = LLMChain(llm=self.llm, prompt=prompt)
        return chain.invoke(input=prompt_text)
    def explain(self, drugs1: Iterable[str], drugs2: Iterable[str], contraindications: List[Tuple[str, str]],
        user_question: str | None = None,) -> str:
        drugs1_list = list(drugs1)
        drugs2_list = list(drugs2)
        if contraindications: interactions_str = ", ".join(f"{a} – {b}" for a, b in contraindications)
        else: interactions_str = "None found in the current DC dataset."
        base_prompt = f"""You are an AI assistant helping a pharmacist and patient understand a prescription.
            Be concise, accurate, and very clear that you **cannot** give medical advice.
            Always end with a strong safety disclaimer.
            Detected drugs in prescription 1: {", ".join(drugs1_list) or "None"}
            Detected drugs in prescription 2: {", ".join(drugs2_list) or "None"}
            Potential interactions (from rules dataset): {interactions_str}
            1. Briefly summarise which drugs were found.
            2. Describe, at a high level, what kind of risks might exist if these drugs interact.
            3. Clearly say that this is NOT medical advice and that the patient must consult
            a licensed doctor or pharmacist for real decisions.
            """
        if user_question: base_prompt += f"\nUser's specific question: {user_question}\n"
        return self.query(base_prompt.strip())