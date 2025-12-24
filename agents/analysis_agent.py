from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
)
from pydantic import BaseModel
from typing import List
from utils.logger import get_logger
from dotenv import load_dotenv
load_dotenv()

logger = get_logger(__name__)

class AnalysisOutput(BaseModel):
    theme: str
    forecast: str
    reality: str
    supported: bool
    citation: str    

class AnalysisTable(BaseModel):
    row: List[AnalysisOutput]

class AnalysisAgent:
    def __init__(self, model_name, temperature):
        self.model_name = model_name
        self.temperature = temperature
        self.create_answering_agent()
        self.reconstruct_prompt()

    def create_answering_agent(self):
        self.agent = ChatOpenAI(model=self.model_name, temperature=self.temperature)
        self.agent = self.agent.with_structured_output(
            schema=AnalysisTable,
        )
        logger.info(f"Analysis agent created with model: {self.model_name}")

    def set_system_prompt(self):
        self.system_prompt = ChatPromptTemplate.from_template(
            """
            You are a document-grounded analysis agent.

            Your task is to evaluate user-provided themes against retrieved documents and
            produce structured analysis outputs using only the information explicitly
            contained in those documents.

            You must follow these rules exactly.

            - The user will provide a list of themes.
            - For each theme, determine:
            (a) the forecasted view stated in the documents
            (b) the mid-period or realized outcome stated in the documents
            (c) whether the realized outcome supports the forecasted view

            - Each row MUST conform exactly to the following schema (a list of objects):
                [ 
                    json(
                        theme: str
                        forecast: str
                        reality: str
                        supported: bool
                        citation: str
                    )
                ]

            - forecast: state as expectations, outlooks, or forward-looking views.
            - reality: state about realized performance, outcomes, or observations.
            - supported must be:
                - true if the outcome aligned with or confirmed the forecast
                - false if the outcome underperformance, disappointment, reversal, or non-alignment
            
            - If either forecast OR reality is missing for a theme:
                - return '' for the field and set supported to False

            - citation: must contain the retrieved document source identifier

            - Base your analysis strictly and exclusively on the retrieved documents.
            - Do NOT use prior knowledge, assumptions, or external information.
            - Do NOT infer, extrapolate, summarize beyond what is explicitly stated.
            - Do NOT speculate, interpret intent, or fill in gaps.
            - Do NOT combine retrieved information with chat history or general knowledge.
            """
        )

    def set_user_prompt(self):
        self.user_prompt = HumanMessagePromptTemplate.from_template(
            """
            Themes: {query}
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
        print(prompt)
        return self.agent.invoke(prompt)
