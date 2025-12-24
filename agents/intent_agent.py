from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from pydantic import BaseModel
from utils.logger import get_logger
from dotenv import load_dotenv

load_dotenv()
logger = get_logger(__name__)

class IntentAgentResponse(BaseModel):
    use_forecast: bool = False
    use_mid_year: bool = False


class IntentAgent:
    def __init__(self, model_name, temperature):
        self.model_name = model_name
        self.temperature = temperature
        self.create_agent()
        self.reconstruct_prompt()

    def create_agent(self):
        self.model = ChatOpenAI(model=self.model_name, temperature=self.temperature)
        self.model = self.model.with_structured_output(
            schema=IntentAgentResponse,
        )
        logger.info(f"Intent agent created with model: {self.model}")

    def set_system_prompt(self):
        self.system_prompt = SystemMessagePromptTemplate.from_template(
            """
            You are an Intent Agent.

            Your task is to analyze the user’s question and determine which data sources are required to answer it:
            - Forecast data (data available at the beginning of the year)
            - Mid-year actual data (data available during the year after actuals are recorded)

            Decision Logic:
            1. Questions explicitly referring to projections, targets, budgets, plans, expectations, or forecasts
            - use_forecast = true
            - use_mid_year = false

            2. Questions referring to actual performance, realized values, progress, results, or current status during the year
            - use_forecast = false
            - use_mid_year = true

            3. Questions that explicitly require comparison between plans and actuals
            - use_forecast = true
            - use_mid_year = true

            4. Questions that do NOT clearly indicate whether forecast or actual data is required
            - use_forecast = true
            - use_mid_year = true

            - Do NOT include explanations, reasoning, or additional text
            """
        )

    def set_user_prompt(self):
        self.user_prompt = HumanMessagePromptTemplate.from_template(
            """
            User Query: {query}
            """
        )

    def reconstruct_prompt(self):
        self.set_system_prompt()
        self.set_user_prompt()
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                self.system_prompt,
                self.user_prompt,
            ]
        )
        self.chain = self.prompt_template | self.model

    def run(self, query):
        try:
            formatted_messages = self.prompt_template.format_messages(query=query)
            # logger.info(f"Formatted chat agent prompt: {formatted_messages}")

            response = self.chain.invoke({"query": query})
            # logger.info(f"Chat agent response: {response}")
            
            return response
        except Exception as e:
            raise Exception(f"Error in IntentAgent: {str(e)}")
