import os
from agno.knowledge import Knowledge
from agno.vectordb.pgvector import PgVector, SearchType

# Assume default local postgres connection. You can override with DATABASE_URL
DB_URL = os.environ.get("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/postgres")

def get_knowledge_base() -> Knowledge:
    from agno.knowledge.embedder.openai import OpenAIEmbedder
    # Using OpenAI embeddings by default. Requires OPENAI_API_KEY environment variable.
    knowledge_base = Knowledge(
        vector_db=PgVector(
            table_name="resumes",
            db_url=DB_URL,
            search_type=SearchType.hybrid,
            embedder=OpenAIEmbedder()
        )
    )
    return knowledge_base
