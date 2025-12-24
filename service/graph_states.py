from pydantic import BaseModel, Field
from typing import List, Optional, Annotated
from langgraph.graph import add_messages
from dotenv import load_dotenv
load_dotenv(override=True)

class Document(BaseModel):
    source: str
    page: int
    chunk_idx : int
    text: str

class OverallState(BaseModel):
    query: str
    use_forecast: bool = None
    use_mid_year: bool = None
    embeddings: List[List[float]] = []
    messages: Annotated[list, add_messages] = Field(default_factory=list)
    formatted_query: Optional[List[str]] = None
    search_results: Optional[List[dict]] = None
    final_result: str = ""
