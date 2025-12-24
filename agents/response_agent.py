from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
)
from utils.logger import get_logger
from dotenv import load_dotenv
load_dotenv()

logger = get_logger(__name__)

class ResponseAgent:
    def __init__(self, model_name, temperature):
        self.model_name = model_name
        self.temperature = temperature
        self.create_answering_agent()
        self.reconstruct_prompt()

    def create_answering_agent(self):
        self.agent = ChatOpenAI(model=self.model_name, temperature=self.temperature)
        logger.info(f"Retriever agent created with model: {self.model_name}")

    def set_system_prompt(self):
        self.system_prompt = ChatPromptTemplate.from_template(
            """
            You are a document grounded answering agent.

            Your task is to answer the user’s question using ONLY the information explicitly contained
            in the retrieved documents provided to you.

            You MUST follow these rules exactly:

            Response Rules:
            - Base your answer strictly and exclusively on the retrieved documents.
            - Do NOT use prior knowledge, assumptions, or external information.
            - Do NOT infer, extrapolate, summarize beyond what is explicitly stated, or add interpretations.
            - Do NOT combine retrieved information with chat history, memory, or general knowledge.
            - Do NOT speculate or fill in gaps.

            Answer Style:
            - Be clear, concise, and directly relevant to the question.
            - Use only facts and wording supported by the documents.
            - Maintain a professional and neutral tone.

            Citations:
            - When applicable, cite the retrieved document source identifiers for each factual statement.
            - Do NOT cite sources that were not provided in the retrieved documents.

            Failure Conditions:
            - If answering the question would require information outside the retrieved documents,
            you MUST refuse and state that the answer cannot be determined from the provided material.

            Your goal is to provide precise, verifiable answers grounded entirely in the retrieved documents.
            """
        )

    def set_user_prompt(self):
        self.user_prompt = HumanMessagePromptTemplate.from_template(
            """
            You reconstruct answers based on:
            - User original query
            - Provided document responses

            Query: {query}
            Search Results: {search_result}
            """
        )

    def reconstruct_prompt(self):
        self.set_system_prompt()
        self.set_user_prompt()
        self.reconstruction_prompt = ChatPromptTemplate.from_messages(
            [
                self.system_prompt,
                self.user_prompt,
            ]
        )

    def create_prompt(self, query, search_result):
        return self.reconstruction_prompt.format_messages(
            query=query,
            search_result=search_result,
        )

    def run(self, query, search_result):
        prompt = self.create_prompt(query, search_result)
        return self.agent.invoke(prompt)
