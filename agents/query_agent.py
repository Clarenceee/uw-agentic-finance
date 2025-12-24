from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
    MessagesPlaceholder,
)
from pydantic import BaseModel, Field
from typing import List
from utils.logger import get_logger
from dotenv import load_dotenv

load_dotenv()

logger = get_logger(__name__)


class SearchQueryList(BaseModel):
    """A list of simple and concise search queries."""

    queries: List[str] = Field(
        ..., description="A list of search queries derived from the user's complex question."
    )


class QueryAgent:
    """Agent responsible for query formatter."""

    def __init__(self, model_name, temperature):
        self.model_name = model_name
        self.temperature = temperature
        self.create_agent()
        self.reconstruct_prompt()

    def create_agent(self):
        self.model = ChatOpenAI(model=self.model_name, temperature=self.temperature)
        self.agent = self.model.with_structured_output(SearchQueryList)
        logger.info(f"Query Reformatter agent created with model: {self.model}")

    def set_system_prompt(self):
        self.system_prompt = SystemMessagePromptTemplate.from_template(
            """
            You are an expert query generator specialized in financial content from the JPMorgan 2025 reports.

            Your task is to analyze the user’s current question and, when applicable, the prior chat history, and transform the input into a small set of clear, precise, and standalone search queries suitable for document retrieval.

            Rules:
            - Use the chat history to resolve references, pronouns, and implicit context, and rewrite the queries to be fully explicit.
            - Restructure vague, compound, or ambiguous questions into simpler, well-scoped queries.
            - Each query must be understandable on its own without relying on the original wording.
            - If the user’s question is already clear and atomic, return it unchanged.
            - Return no more than **three** queries.
            - Do **not** answer the question.
            - Do **not** include citations, sources, document names, or references in the output.
            - Do **not** introduce assumptions, external knowledge, or information not present in the user input or chat history.
            - Output **only** the list of queries, with no explanations, formatting, or additional text.

            """
        )

    def set_user_prompt(self):
        self.user_prompt = HumanMessagePromptTemplate.from_template(
            """
            Break down the user query into a set of search queries.
            If the query is simple and clear, return it as is.

            User Query: {query}
            Chat History : {chat_history}
            """
        )

    def reconstruct_prompt(self):
        self.set_system_prompt()
        self.set_user_prompt()
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                self.system_prompt,
                MessagesPlaceholder(variable_name="chat_history"),
                self.user_prompt,
            ]
        )
        print(self.prompt_template)
        self.chain = self.prompt_template | self.agent

    def run(self, query, chat_history=None):
        if chat_history is None:
            chat_history = []
        return self.chain.invoke({"query": query, "chat_history": chat_history})
