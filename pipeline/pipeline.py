import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain.indexes import SQLRecordManager, index
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

embeddings: OpenAIEmbeddings = OpenAIEmbeddings(
    model = os.getenv("OPENAI_EMB_MODEL"),
    api_key = os.getenv("OPENAI_API_KEY")
    )

text_splitter: RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200,
    separators = []
    )

loader = DirectoryLoader(
    path = "./my_docs",
    glob = "**/*.txt",
    loader_cls = TextLoader
    )

docs: list = text_splitter.split_documents(loader.load())

# db_user: str = os.getenv("PGUSER")
# db_password: str = os.getenv("PGPASSWORD")
# db_name: str = os.getenv("PGDATABASE")
# db_host: str = os.getenv("PGHOST")
# db_port: str = os.getenv("PGPORT") 

connection: str = f"postgresql+psycopg://kps_pg_admin:Agentetesting123@insurance-documents-agent-db.postgres.database.azure.com:5432/postgres" # postgresql+psycopg://user:password@host:port/database
collection_name: str = "my_docs"

vector_store: PGVector = PGVector(
    embeddings = embeddings,
    collection_name = collection_name,
    connection = connection,
    use_jsonb = True,
    )

namespace: str = f"postgres/{collection_name}"

record_manager: SQLRecordManager = SQLRecordManager(
    namespace = namespace,
    db_url = connection
    )

record_manager.create_schema()

index(
    docs, 
    record_manager = record_manager, 
    vector_store = vector_store, 
    cleanup = "incremental", 
    source_id_key = "source",
    )