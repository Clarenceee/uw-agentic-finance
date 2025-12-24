import pandas as pd
from psycopg import Connection
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import AIMessage, HumanMessage

from agents.intent_agent import IntentAgent
from agents.response_agent import ResponseAgent
from agents.query_agent import QueryAgent
from service.embedding_generator import EmbeddingGenerator
from service.graph_states import OverallState, Document
from dotenv import load_dotenv
load_dotenv(override=True)

class MainGraph:
    def __init__(self):
        self.generator = EmbeddingGenerator()
        self.query_agent = QueryAgent(model_name='gpt-5-mini', temperature=0)
        self.intent_agent = IntentAgent(model_name="gpt-5-mini", temperature=0)
        self.response_agent = ResponseAgent(model_name="gpt-5-mini", temperature=0)

        self.DB_URI = "postgresql://clarencechan:password@localhost:5432/upwork?options=-csearch_path%3Djpmorgan,public&sslmode=disable"
        self.connection_kwargs = {
            "autocommit": True,
            "prepare_threshold": 0,
        }
        self.conn = Connection.connect(self.DB_URI, **self.connection_kwargs)
        self.checkpointer = PostgresSaver(self.conn)
        self.checkpointer.setup()

    def get_query_intent(self, state):
        intent = self.intent_agent.run(state.query)
        return {"use_forecast": intent.use_forecast, "use_mid_year": intent.use_mid_year}

    def get_sub_query(self, state):
        chat_history = state.messages if state.messages else []
        formatted_queries = self.query_agent.run(query=state.query, chat_history=chat_history).queries
        # print(f"Formattedd Queries = {formatted_queries}")
        return {"formatted_query": formatted_queries}

    def generate_embedding(self, state):
        embeddings = [self.generator.generate_embedding(x) for x in state.formatted_query]
        return {"embeddings": embeddings}

    def get_search_result(self, state):
        all_results = []
        for query_emb in state.embeddings:
            emb_str = "[" + ",".join(str(x) for x in query_emb) + "]"
        
            if state.use_forecast and not state.use_mid_year:
                where_clause = "WHERE source = 'data/outlook-2025-building-on-strength.pdf'"
            elif not state.use_forecast and state.use_mid_year:
                where_clause = "WHERE source='data/mid-year-outlook-2025.pdf'"
            else:
                where_clause = ""

            query_sim_search = f"""
                SELECT * ,
                    embeddings <=> '{emb_str}' as cos_sim_inv
                FROM jpmorgan.data_2025
                {where_clause}
                ORDER BY embeddings <=> '{emb_str}'
                LIMIT 20;
            """

            try:
                conn = Connection.connect(self.DB_URI, **self.connection_kwargs)
                with conn.cursor() as cur:
                    cur.execute("SET hnsw.ef_search = 64;")
                    cur.execute(query_sim_search)
                    results = cur.fetchall()
                    columns = [desc[0] for desc in cur.description]

                df = pd.DataFrame(results, columns=columns)
            except Exception as e : 
                conn.rollback()
                raise
            finally:
                conn.close()
        
            search_result = [
                Document(
                    source=row["source"],
                    chunk_idx=row["chunk_index"],
                    page=int(row["page"]),
                    text=row["text"]
                ).model_dump()
                for _, row in df.iterrows()
            ]
            # print(search_result)
            all_results.extend(search_result)
        
        unique_docs = {}
        for doc in all_results:
            chunk_idx = doc['chunk_idx']
            if chunk_idx not in unique_docs:
                unique_docs[chunk_idx] = doc

        filtered_docs = [doc for doc in unique_docs.values() if len(doc['text'].split()) >= 10]
        return {"search_results": filtered_docs}

    def get_response(self, state):
        output = self.response_agent.run(
            query=state.query,
            search_result=state.search_results
        )
        return {
            "final_result": output.content,
            "messages": [
                HumanMessage(content=state.query),
                AIMessage(content=output.content)
            ]
        }
    
    def compile_graph(self):
        graph_builder = StateGraph(OverallState)

        graph_builder.add_node("query_intent", self.get_query_intent)
        graph_builder.add_node("get_subqueries", self.get_sub_query)
        graph_builder.add_node("generate_embedding", self.generate_embedding)
        graph_builder.add_node("document_search", self.get_search_result)
        graph_builder.add_node("get_response", self.get_response)

        graph_builder.add_edge(START, "query_intent")
        graph_builder.add_edge(START, "get_subqueries")
        graph_builder.add_edge("query_intent", "document_search")
        graph_builder.add_edge("get_subqueries", "generate_embedding")
        graph_builder.add_edge("generate_embedding", "document_search")
        graph_builder.add_edge("document_search", "get_response")
        graph_builder.add_edge("get_response", END)

        graph = graph_builder.compile(checkpointer=self.checkpointer)
        return graph
