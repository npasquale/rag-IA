import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated, List, Literal
from pydantic import BaseModel, Field
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.tools.retriever import create_retriever_tool
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("OPENAI_GPT_MODEL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.0
)

embeddings = OpenAIEmbeddings(
    model=os.getenv("OPENAI_EMB_MODEL"),
    api_key=os.getenv("OPENAI_API_KEY")
)

# db_user = os.getenv("PGUSER")
# db_password = os.getenv("PGPASSWORD")
# db_name = os.getenv("PGDATABASE")
# db_host = os.getenv("PGHOST")
# db_port = os.getenv("PGPORT")

connection = f"postgresql+psycopg://kps_pg_admin:Agentetesting123@insurance-documents-agent-db.postgres.database.azure.com:5432/postgres"
collection_name = "my_docs"

vector_store = PGVector(
    embeddings=embeddings,
    collection_name=collection_name,
    connection=connection,
)

retriever_tool = create_retriever_tool(
    retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
    name="retriever_tool",
    description="Recupera documentos relevantes de la base vectorial",
    document_prompt=""
)

class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]

class GradeDocuments(BaseModel):
    score: Literal['1', '0'] = Field(description="'1' si relevante, '0' en caso contrario.")

def _last_user_message(state: State) -> str:
    for m in reversed(state["messages"]):
        role = getattr(m, "type", getattr(m, "role", None))
        content = getattr(m, "content", "")
        if role in ("human", "user"):
            return content if isinstance(content, str) else str(content)
    return ""

def generate_query_or_respond(state: State) -> dict:
    response = llm.bind_tools([retriever_tool]).invoke(state["messages"])
    return {"messages": [response]}

def grade_documents(state: State) -> Literal["generate_answer", "rewrite_question"]:
    question = _last_user_message(state)
    context = state["messages"][-1].content if state["messages"] else ""
    GRADE_PROMPT = (
        "Evalúa si el documento es relevante para la pregunta.\n"
        f"Documento: {context}\nPregunta: {question}\nResponde con 1 o 0."
    )
    graded = llm.with_structured_output(GradeDocuments).invoke(
        [{"role": "user", "content": GRADE_PROMPT}]
    )
    return "generate_answer" if graded.score.strip().lower() == "1" else "rewrite_question"

def rewrite_question(state: State) -> dict:
    q = _last_user_message(state)
    response = llm.invoke([{
        "role": "user",
        "content": f"Reescribe la pregunta para búsqueda más precisa:\n{q}"
    }])
    return {"messages": [{"role": "user", "content": response.content}]}

def generate_answer(state: State) -> dict:
    q = _last_user_message(state)
    ctx = state["messages"][-1].content if state["messages"] else ""
    response = llm.invoke([{
        "role": "user",
        "content": f"Eres un asistente experto en seguros.\nPregunta: {q}\nContexto: {ctx}"
    }])
    return {"messages": [response]}


def build_graph():
    workflow = StateGraph(State)
    workflow.add_node(generate_query_or_respond)
    workflow.add_node("retrieve", ToolNode([retriever_tool]))
    workflow.add_node(rewrite_question)
    workflow.add_node(generate_answer)

    workflow.add_edge(START, "generate_query_or_respond")
    workflow.add_conditional_edges(
        "generate_query_or_respond",
        tools_condition,
        {"tools": "retrieve", END: END}
    )
    workflow.add_conditional_edges(
        "retrieve",
        grade_documents,
        {"rewrite_question": "rewrite_question", "generate_answer": "generate_answer"}
    )
    workflow.add_edge("rewrite_question", "generate_query_or_respond")
    workflow.add_edge("generate_answer", END)

    return workflow.compile(checkpointer=InMemorySaver())

graph = build_graph()

app = FastAPI(title="Seguro Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    user_id: str
    question: str

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "Insurance RAG System"}

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    state = {"messages": [{"role": "user", "content": req.question}]}
    result = graph.invoke(state, config={"configurable": {"thread_id": req.user_id}})
    last_msg = result["messages"][-1].content if result["messages"] else "No response"
    return {"answer": last_msg}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9000)