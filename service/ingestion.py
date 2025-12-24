import psycopg2
from pathlib import Path
from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.ext.declarative import declarative_base
from pgvector.sqlalchemy import VECTOR
from sqlalchemy.orm import sessionmaker
from pgvector.psycopg2 import register_vector
from service.loader import DocumentLoader
from service.embedding_generator import EmbeddingGenerator

Base = declarative_base()

class DocumentVector(Base):
    __tablename__ = "data_2025"
    __table_args__ = {"schema": "jpmorgan"}

    id = Column(Integer, primary_key=True, autoincrement=True)
    source = Column(Text, nullable=False, index=True)
    page = Column(Integer, nullable=False)
    chunk_index = Column(Integer, nullable=False, index=True)
    split_method = Column(String(50))
    embeddings = Column(VECTOR(1024))
    text = Column(Text)


class Ingester:
    def __init__(self):
        self.loader = DocumentLoader(chunk_size=1000)
        self.generator = EmbeddingGenerator()
        
        self.conn = psycopg2.connect(
            host="localhost",
            port="5432",
            database="upwork",
            user="clarencechan",
            password="password"
        )
        with self.conn.cursor() as cur:
            cur.execute("SET search_path TO jpmorgan, public;")
        self.conn.commit()
        register_vector(self.conn)

        DB_URI = "postgresql://clarencechan:password@localhost:5432/upwork?options=-csearch_path%3Djpmorgan,public&sslmode=disable"
        engine = create_engine(DB_URI)
        Base.metadata.create_all(bind=engine)
        self.Session = sessionmaker(autocommit=False, autoflush=False, bind=engine) 


    def get_document(self):
        # TODO: Pre / Post processing needed to clean up the contents
        # TODO: Add LLM to read charts
        data_dir = Path('./data')
        pdf_files = list(data_dir.glob('*.pdf'))

        all_documents = []
        for pdf_file in pdf_files:
            documents = self.loader.load_pdf(str(pdf_file))
            print(len(documents))
            all_documents.extend(documents)
        
        return all_documents
    
    def ingest_vector(self, embeddings: list[float], chunks):
        assert len(embeddings) == len(chunks)
        session = self.Session()
        try:
            for embedding, chunk in zip(embeddings, chunks):
                vector_record = DocumentVector(
                    source = chunk.metadata['source'],
                    page = chunk.metadata['page'],
                    chunk_index = chunk.metadata['chunk_index'],
                    split_method = chunk.metadata['split_method'],
                    embeddings = embedding,
                    text = chunk.page_content
                )
                session.add(vector_record)
            session.commit()
            print(f"Ingested {len(chunks)} chunks")
        except Exception as e:
            session.rollback()
            print(f"Error ingesting chunk : {e}")
            raise
        finally:
            session.close()

    def create_index(self):
        with self.conn.cursor() as cur:
            cur.execute("""
                create index data_2025_embeddings_idx
                on jpmorgan.data_2025
                using hnsw (embeddings vector_cosine_ops)
                with (m = 12, ef_construction = 128);
            """)
        self.conn.commit()

    def main(self):
        documents = self.get_document()
        chunks = self.loader.split_documents(documents)
        print(len(chunks))
        embeddings = self.generator.generate_embeddings_batch(chunks)
        self.ingest_vector(embeddings, chunks)
        self.create_index()

if __name__ == "__main__":
    ingester = Ingester()
    ingester.main()