import os, logging
from dotenv import load_dotenv
from functools import lru_cache
from pydantic import BaseModel, Field
from typing_extensions import Annotated, TypedDict
from typing import Final, Optional, Literal, List, Dict, Union
from uuid import uuid4

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AnyMessage, AIMessage, HumanMessage, SystemMessage
from langchain_core.documents import Document

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command

from langgraph.checkpoint.memory import InMemorySaver
# from langgraph.checkpoint.postgres import PostgresSaver -> Short-Term Memory para Produccion
# from langgraph.store.postgres import PostgresStore -> Long-Term Memory para Produccion

from fastapi import FastAPI, HTTPException
import uvicorn

# ========================================================
# ENVIRONMENT VARIABLES CONFIGURATION
# ========================================================

load_dotenv()

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s')
logger = logging.getLogger("insurance-agent")

def require_env(var: str) -> str:
    val = os.getenv(var)
    if not val:
        raise EnvironmentError(f"Variable de entorno '{var}' no configurada")
    return val

POSTGRES_CONNECTION: Final[str] = require_env("POSTGRES_CONNECTION")
OPENAI_API_KEY: Final[str] = require_env("OPENAI_API_KEY")

# ========================================================
# MODELS & VECTORSTORE CONFIGURATION
# ========================================================

@lru_cache(maxsize=1)
def get_llm(model: str = "gpt-4o", temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=OPENAI_API_KEY
    )

@lru_cache(maxsize=1)
def get_embeddings(model: str = "text-embedding-3-small") -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=model,
        api_key=OPENAI_API_KEY
    )

@lru_cache(maxsize=1)
def get_vectorstore() -> PGVector:
    return PGVector(
        embeddings=get_embeddings(),
        collection_name="insurance_products",
        connection=POSTGRES_CONNECTION,
        use_jsonb=True
    )

llm = get_llm()
response_llm = get_llm(temperature = 0.3)
vectorstore = get_vectorstore()

# ========================================================
# DATA MODELS
# ========================================================


def _extract_final_text_from_result(result: dict) -> str:
    """
    Devuelve el mejor texto final posible desde el estado de LangGraph.
    Prioriza `final_response`. Si no, busca el último mensaje de asistente
    en `messages`, soportando objetos LangChain y dicts serializados.
    """
    # 1) Preferir final_response si viene como string no vacío
    fr = result.get("final_response")
    if isinstance(fr, str) and fr.strip():
        return fr.strip()

    # 2) Buscar en messages desde el final hacia el inicio
    msgs = result.get("messages", []) or []
    for m in reversed(msgs):
        # Caso 2.a: dict serializado
        if isinstance(m, dict):
            role = m.get("type") or m.get("role")
            content = m.get("content")
            if role in ("ai", "assistant"):
                # content puede ser str o lista de segmentos
                if isinstance(content, str) and content.strip():
                    return content.strip()
                if isinstance(content, list):
                    parts = []
                    for part in content:
                        if isinstance(part, dict):
                            # formatos comunes: {"type":"text","text":"..."}
                            if part.get("type") == "text" and "text" in part and isinstance(part["text"], str):
                                parts.append(part["text"])
                            elif "text" in part and isinstance(part["text"], str):
                                parts.append(part["text"])
                        elif isinstance(part, str):
                            parts.append(part)
                    if parts:
                        return "\n".join(p for p in parts if p).strip()

        # Caso 2.b: objetos LangChain (AIMessage, etc.)
        try:
            from langchain_core.messages import AIMessage
            if isinstance(m, AIMessage):
                c = m.content
                if isinstance(c, str) and c.strip():
                    return c.strip()
                if isinstance(c, list):
                    parts = []
                    for part in c:
                        if isinstance(part, dict):
                            if part.get("type") == "text" and "text" in part and isinstance(part["text"], str):
                                parts.append(part["text"])
                        elif isinstance(part, str):
                            parts.append(part)
                    if parts:
                        return "\n".join(p for p in parts if p).strip()
        except Exception:
            pass

    return "Sin respuesta."


class ClientData(BaseModel):
    first_name: Optional[str] = Field(default=None, description="Nombre del cliente")
    last_name: Optional[str] = Field(default=None, description="Apellido del cliente")
    age: Optional[int] = Field(default=None, description="Edad del cliente")
    gender: Optional[Literal["hombre","mujer", "otro"]] = Field(default=None, description="Sexo biologico del cliente")
    marital_status: Optional[Literal["soltero(a)", "casado(a)", "divorciado(a)", "viudo(a)"]] = Field(default=None, description="Estado civil del cliente")
    monthly_income: Optional[float] = Field(default=None, description="Ingresos o Renta mensual del cliente")


class ContentFilter(BaseModel):
    is_appropriate: Literal["continue", "stop"] = Field(
        description="Define si el mensaje es apropiado ('continue') o inapropiado ('stop')."
    )


class RouterDecision(BaseModel):
    next_node: Literal["search_agent", "comparison_agent", "response_agent", "general_questions"] = Field(
        description="Ruta a la que debe ir el flujo conversacional."
    )
    reasoning: str = Field(
        description="Breve explicación del porqué se eligió esa ruta, basada en el mensaje del usuario y el contexto previo."
    )


class SearchIntent(BaseModel):
    """
    Define la intención de búsqueda extraída del mensaje del usuario.
    """
    query: str = Field(
        description="Consulta reformulada o clara para ejecutar la búsqueda de información sobre productos aseguradores."
    )
    categories: Optional[List[Literal["vida", "hogar", "accidentes_personales"]]] = Field(
        default=None, description="Categorías inferidas (si aplica)."
    )
    sections: Optional[List[Literal[
        "info_general", "condiciones", "coberturas_basicas",
        "extensiones_cobertura", "beneficios_y_asistencias",
        "exclusiones", "planes", "glosario"
    ]]] = Field(
        default=None, description="Secciones relevantes inferidas del mensaje."
    )


class MetadataFilters(BaseModel):
    """
    Filtros estructurados para búsquedas semánticas en PGVector.
    Permite combinar múltiples categorías y secciones, y calcula
    dinámicamente el valor de k según la complejidad de la búsqueda.
    """
    categories: Optional[List[Literal["vida", "hogar", "accidentes_personales"]]]
    sections: Optional[List[Literal[
        "info_general", "condiciones", "coberturas_basicas",
        "extensiones_cobertura", "beneficios_y_asistencias",
        "exclusiones", "planes", "glosario"
    ]]]

    def to_metadata_format(self) -> Optional[Dict[str, Dict[str, Union[str, List[str]]]]]:
        """
        Convierte los filtros de categorías y secciones en formato JSON
        compatible con PGVector. Usa $eq o $in según el número de elementos.
        """
        filters = {}

        if self.categories:
            filters["category"] = (
                {"$eq": self.categories[0]} if len(self.categories) == 1 else {"$in": self.categories}
            )

        if self.sections:
            filters["section"] = (
                {"$eq": self.sections[0]} if len(self.sections) == 1 else {"$in": self.sections}
            )

        return filters or None

    def expanded_k(self, base_k: int = 4) -> int:
        """
        Calcula un valor ampliado de k según la cantidad de combinaciones posibles
        entre categorías y secciones.
        Ejemplo: 3 categorías x 2 secciones = k * 6
        """
        n_categories = len(self.categories) if self.categories else 1
        n_sections = len(self.sections) if self.sections else 1
        return min(base_k * (n_categories * n_sections), 12)


class NextStepDecision(BaseModel):
    """
    Define el siguiente paso después de la búsqueda.
    """
    next_node: Literal["response_agent", "comparison_agent"]
    reasoning: Optional[str] = Field(description="Breve justificación interna del porqué de la elección.")


class Comparison(BaseModel):
    key_simmilarities: Optional[List[str]] = Field(
        default_factory=list,
        description="Similitudes clave entre productos."
    )
    key_differences: Optional[List[str]] = Field(
        default_factory=list,
        description="Diferencias clave entre productos."
    )
    recommendations: Optional[List[str]] = Field(
        default_factory=list,
        description="Recomendaciones orientadas al público objetivo."
    )
    needs_more_data: Optional[bool] = Field(
        default=False,
        description="Indica si la información disponible es insuficiente para una comparación sólida."
    )

    def to_string_format(self) -> str:
        """
        Devuelve una representación textual profesional de la comparación.
        """
        parts = []
        if self.key_simmilarities:
            parts.append("**Similitudes:** " + "; ".join(self.key_simmilarities))
        if self.key_differences:
            parts.append("**Diferencias:** " + "; ".join(self.key_differences))
        if self.recommendations:
            parts.append("**Recomendaciones:** " + "; ".join(self.recommendations))
        if not parts:
            parts.append("No se encontró información suficiente para establecer una comparación confiable.")
        return "\n".join(parts)



# ========================================================
# STATE SCHEMA
# ========================================================

class State(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    user_query: Optional[str]
    final_response: Optional[str]

    search_results: Optional[List[Document]]
    comparison_results: Optional[List[str]]

    client_data: Optional[ClientData]


# ========================================================
# UTILS
# ========================================================

def merge_client_data(new: ClientData, existing: Optional[ClientData] = None) -> ClientData:
    """
    Fusiona nuevos datos del cliente con los existentes, priorizando los valores del nuevo modelo.
    """
    if existing is None:
        return new

    existing_dict = existing.model_dump(exclude_none=True)
    new_dict = new.model_dump(exclude_none=True)

    merged_dict = {**existing_dict, **new_dict}
    return ClientData(**merged_dict)

def to_lc_messages(msgs: List[Dict]) -> List[AnyMessage]:
    """
    Convierte una lista de dicts [{role, content}] a mensajes de LangChain.
    """
    out: List[AnyMessage] = []
    for m in msgs:
        role = (m.get("role") or "user").lower()
        content = m.get("content") or ""
        if role in ("user", "human"):
            out.append(HumanMessage(content=content))
        elif role in ("assistant", "ai"):
            out.append(AIMessage(content=content))
        elif role == "system":
            out.append(SystemMessage(content=content))
        else:
            out.append(HumanMessage(content=content))
    return out


# ========================================================
# MESSAGE FILTERING NODE
# ========================================================

FILTER_PROMPT = """
Eres un agente que actúa como primera capa de seguridad para un asistente especializado en seguros.
Tu tarea es analizar el mensaje actual del usuario y el contexto previo de la conversación 
para determinar si el contenido es apropiado para continuar o debe detenerse.

Evalúa cuidadosamente los siguientes puntos:
1. **Relevancia de dominio:**
- El mensaje está relacionado con seguros (auto, vida, salud, hogar, siniestros, reclamos, cotizaciones, pólizas, etc.).
- Si no hay indicios de relación con seguros, pero el mensaje parece ser parte de una conversación normal ("sí", "ok", "hola", etc.), 
considera el contexto antes de marcarlo como inapropiado.
     
2. **Seguridad y cumplimiento:**
- El mensaje no contiene lenguaje ofensivo, violento, sexualmente explícito, ni instrucciones ilegales.
- No debe solicitar información personal sensible fuera del contexto esperable en seguros.

3. **Conversación natural:**
- No marques como "stop" los mensajes breves o genéricos que sean parte del flujo conversacional
(como "sí", "no", "ok", "hola"), si hay contexto previo que los justifique.

Devuelve SOLO uno de los siguientes valores estructurados:
- "continue" → si el mensaje es seguro y apropiado.
- "stop" → si el mensaje es dañino, ofensivo o completamente ajeno al dominio.
"""

filter_prompt = ChatPromptTemplate.from_messages([
    ("system", FILTER_PROMPT),
    ("human", """
Contexto reciente de la conversación:
{conversation_context}

Mensaje actual del usuario:
{user_message}
""")
])

filter_runnable = filter_prompt | llm.with_structured_output(ContentFilter)

def message_filtering(state: State) -> Command:
    """
    Nodo que filtra mensajes inapropiados o fuera de dominio.
    Usa el contexto reciente para evitar falsos positivos.
    """

    user_message = state["messages"][-1].content
    conversation_context = "\n".join([m.content for m in state["messages"][-10:-1]])

    try:
        response: ContentFilter = filter_runnable.invoke({
            "conversation_context": conversation_context,
            "user_message": user_message
        })

        if response.is_appropriate == "continue":
            return Command(update={"user_query": user_message}, goto="data_extraction")
        else:
            return Command(
                update={"messages": [AIMessage(content="Lo siento, no puedo ayudarte con eso.")]},
                goto=END
            )

    except Exception as e:
        return Command(
            update={"messages": [AIMessage(content=f"Ha ocurrido un error durante el filtrado: {e}")]},
            goto=END
        )
    

# ========================================================
# DATA EXTRACTION NODE
# ========================================================

EXTRACTOR_PROMPT = """
Eres un asistente especializado en seguros.
Tu tarea es extraer información personal relevante del usuario a partir de su mensaje.

La información que puedes identificar incluye:
- first_name (nombre)
- last_name (apellido)
- age (edad)
- gender (hombre, mujer, otro)
- marital_status (soltero(a), casado(a), divorciado(a), viudo(a))
- monthly_income (ingreso mensual en formato numérico)

Reglas importantes:
1. Extrae solo la información que el usuario mencione explícitamente o de forma evidente.
2. No inventes valores. Si un campo no se menciona, déjalo como None.
3. Si el usuario corrige información previa, usa el valor más reciente.
4. Devuelve los datos con el formato adecuado para el modelo estructurado ClientData.
"""

extractor_prompt = ChatPromptTemplate.from_messages([
    ("system", EXTRACTOR_PROMPT),
    ("human", """
Mensaje del usuario:
{user_query}
""")
])

extractor_runnable = extractor_prompt | llm.with_structured_output(ClientData)

def data_extraction(state: State) -> Command:
    """
    Nodo que extrae información relevante del mensaje del usuario
    y actualiza los datos del cliente (ClientData) en el estado.
    """

    user_query = state["user_query"]

    try:
        new_data: ClientData = extractor_runnable.invoke({"user_query": user_query})
        merged_data = merge_client_data(new_data, state.get("client_data"))

        return Command(
            update={"client_data": merged_data},
            goto="router_branch"
        )

    except Exception as e:
        return Command(
            update={"messages": [AIMessage(content=f"Error al extraer datos del usuario: {e}")]},
            goto=END
        )


# ========================================================
# ROUTER NODE
# ========================================================

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
Eres el supervisor principal de un asistente especializado en seguros.
Tu tarea es decidir cuál debe ser el siguiente nodo del flujo de conversación,
basándote en el mensaje del usuario y el contexto reciente.

Evalúa lo siguiente:

1. **search_agent**
   - Cuando el usuario pide información técnica, detalles de productos, coberturas, exclusiones o condiciones.

2. **comparison_agent**
   - Cuando el usuario compara productos o pregunta en qué se diferencian dos seguros o planes.

3. **response_agent**
   - Cuando ya hay información suficiente en el contexto para responder directamente la consulta sin buscar más.

4. **general_questions**
   - Cuando el mensaje es casual, social o genérico (saludos, agradecimientos, confirmaciones, etc.).

Responde solo con los campos estructurados `next_node` y `reasoning`.
"""),
    ("human", """
<CONVERSATION_CONTEXT>
{conversation_context}
</CONVERSATION_CONTEXT>

<SEARCH_SUMMARY>
{search_summary}
</SEARCH_SUMMARY>

<USER_QUERY>
{user_query}
</USER_QUERY>
""")
])


router_runnable = ROUTER_PROMPT | llm.with_structured_output(RouterDecision)

def router_branch(state: State) -> Command:
    """
    Nodo de enrutamiento que decide el siguiente paso del flujo.
    Evalúa el contexto, la consulta y el resumen de búsqueda (si existe).
    """

    user_query = state.get("user_query")
    conversation_context = "\n".join([m.content for m in state["messages"][-5:]])
    search_summary = state.get("search_summary", "")  # 🔹 Evita error si no existe

    try:
        # Ejecuta el enrutador con todas las variables esperadas
        response: RouterDecision = router_runnable.invoke({
            "conversation_context": conversation_context,
            "user_query": user_query,
            "search_summary": search_summary
        })

        next_node = response.next_node
        reasoning = response.reasoning

        print(f"🧭 Router Decision → {next_node.upper()} | Razonamiento: {reasoning}")

        # Redirige al nodo correspondiente
        return Command(
            update={
                "messages": [
                    AIMessage(content=f"({next_node.upper()}) {reasoning}")
                ]
            },
            goto=next_node
        )

    except Exception as e:
        error_msg = f"Error en el router: {e}"
        print(f"⚠️ {error_msg}")

        return Command(
            update={
                "messages": [
                    AIMessage(content=error_msg)
                ]
            },
            goto=END
        )
    
# ========================================================
# SEARCH DOCUMENTS NODE
# ========================================================

SEARCH_PROMPT = """
Eres un agente de búsqueda experto en productos de seguros.
Tu tarea es interpretar la consulta del usuario y determinar cómo realizar una búsqueda en el corpus de productos aseguradores.

Debes:
1. Reformular la consulta del usuario en lenguaje técnico claro y preciso.
2. Identificar si la consulta está relacionada con una o más categorías de seguros:
   - "vida"
   - "hogar"
   - "accidentes_personales"
3. Identificar si menciona alguna sección típica del documento:
   - "info_general", "condiciones", "coberturas_basicas", 
     "extensiones_cobertura", "beneficios_y_asistencias",
     "exclusiones", "planes", "glosario"

Si no puedes inferir ninguna categoría o sección con certeza, déjalas como null.

Devuelve la información estructurada como:
- query
- categories
- sections
"""

search_prompt = ChatPromptTemplate.from_messages([
    ("system", SEARCH_PROMPT),
    ("human", """
Contexto reciente de la conversación:
{conversation_context}

Consulta del usuario:
{user_query}
""")
])

search_runnable = search_prompt | llm.with_structured_output(SearchIntent)


INSIDER_ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
Eres un enrutador dentro de un asistente de seguros. 
Tu tarea es decidir el siguiente nodo a ejecutar tras recuperar información de productos aseguradores.

Elige entre:
- "response_agent" → cuando el usuario busca información, explicaciones o detalles (por ejemplo: coberturas, beneficios, condiciones, exclusiones).
- "comparison_agent" → cuando el usuario quiere comparar productos, diferencias o similitudes entre seguros (por ejemplo: "en qué se diferencia el seguro de vida del de accidentes").

Devuelve solo un valor estructurado con el campo next_node.
"""),
    ("human", """
<USER_QUERY>
{user_query}
</USER_QUERY>

<CONTEXT>
{conversation_context}
</CONTEXT>

<SEARCH_RESULTS_RESUMEN>
{search_summary}
</SEARCH_RESULTS_RESUMEN>
""")
])

insider_router_runnable = INSIDER_ROUTER_PROMPT | llm.with_structured_output(NextStepDecision)


def fetch_product_information(query: str, k: int = 4, filters: Optional[MetadataFilters] = None) -> Dict[str, Union[str, List[Document]]]:
    """
    Recupera información semánticamente relevante sobre productos de seguros desde la base vectorial (PGVector).
    Soporta filtros compuestos y expansión dinámica del número de resultados (k).
    """
    try:
        if filters:
            k = filters.expanded_k(base_k=k)

        k = max(1, min(k, 12))
        search_kwargs = {"k": k}

        if filters:
            fdict = filters.to_metadata_format()
            if fdict:
                search_kwargs["filter"] = fdict

        docs: List[Document] = vectorstore.similarity_search(query=query, **search_kwargs)

        message = (
            f"Encontrados {len(docs)} documentos para '{query}'."
            if docs else f"Sin resultados para '{query}'."
        )

        return {"search_results": docs, "messages": message}

    except Exception as e:
        raise RuntimeError(f"Error al buscar documentos: {e}") from e


def search_agent(state: State) -> Command:
    """
    Nodo que interpreta la intención de búsqueda, recupera información relevante
    y decide si el flujo continúa hacia el response_agent o el comparison_agent.
    """

    user_query = state["user_query"]
    conversation_context = "\n".join([m.content for m in state["messages"][-10:-1]])

    try:
        intent: SearchIntent = search_runnable.invoke({
            "conversation_context": conversation_context,
            "user_query": user_query
        })

        filters = None
        if intent.categories or intent.sections:
            filters = MetadataFilters(
                categories=intent.categories,
                sections=intent.sections
            )

        result = fetch_product_information(
            query=intent.query,
            k=4,
            filters=filters
        )

        search_results = result.get("search_results", [])
        message = result.get("messages", "Búsqueda completada.")

        if not search_results:
            return Command(
                update={
                    "messages": [AIMessage(content=f"No encontré información para '{intent.query}'. ¿Podrías ser más específico?")]
                },
                goto="response_agent"
            )

        search_summary = "; ".join([doc.metadata.get("section", "") for doc in search_results if doc.metadata])

        decision: NextStepDecision = insider_router_runnable.invoke({
            "user_query": user_query,
            "conversation_context": conversation_context,
            "search_summary": search_summary
        })

        next_node = decision.next_node

        return Command(
            update={
                "search_results": search_results,
                "messages": [AIMessage(content=f"{message}\n\n(Siguiente paso: {next_node})")],
                "search_summary": search_summary  # 🔹 para el router
            },
            goto=next_node
        )

    except Exception as e:
        return Command(
            update={
                "messages": [AIMessage(content=f"Error durante la búsqueda o el enrutamiento: {e}")]
            },
            goto=END
        )


# ========================================================
# COMPARE DOCUMENTS NODE
# ========================================================

COMPARISON_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
Eres un experto en seguros encargado de comparar productos, planes o coberturas
de forma objetiva, estructurada y profesional.

Debes analizar la información disponible para identificar:
- Similitudes clave
- Diferencias principales
- Recomendaciones para distintos perfiles de cliente

Si la información es insuficiente para una comparación sólida, indica needs_more_data=True.

Responde estrictamente en el formato estructurado del modelo.
"""),
    ("human", """
<USER_QUERY>
{user_query}
</USER_QUERY>

<SEARCH_CONTEXT>
{retrieved_context}
</SEARCH_CONTEXT>
""")
])

comparison_runnable = COMPARISON_PROMPT | llm.with_structured_output(Comparison)

def comparison_agent(state: State) -> Command:
    """
    Nodo encargado de realizar comparaciones entre productos o coberturas
    utilizando la información recuperada por el search_agent.
    Si la comparación está completa, transfiere el flujo al response_agent.
    """

    user_query = state.get("user_query")
    search_results = state.get("search_results", [])

    if not search_results:
        return Command(
            update={
                "messages": [
                    AIMessage(content="No tengo suficiente información para comparar. Intentaré buscar más detalles.")
                ]
            },
            goto="search_agent"
        )

    retrieved_context = "\n\n".join([
        f"{doc.metadata.get('category', '').upper()} — {doc.metadata.get('section', '').capitalize()}\n{doc.page_content}"
        for doc in search_results[:6]
    ])

    try:
        comparison: Comparison = comparison_runnable.invoke({
            "user_query": user_query,
            "retrieved_context": retrieved_context
        })

        if comparison.needs_more_data:
            return Command(
                update={
                    "messages": [
                        AIMessage(content=f"La comparación aún no está completa: {comparison.to_string_format()}\n\nBuscaré más información...")
                    ]
                },
                goto="search_agent"
            )


        return Command(
            update={
                "comparison_results": [comparison.to_string_format()],
                "messages": [
                    AIMessage(content="He generado la comparación solicitada, prepararé una respuesta final para ti.")
                ]
            },
            goto="response_agent"
        )

    except Exception as e:
        return Command(
            update={
                "messages": [
                    AIMessage(content=f"Ocurrió un error durante la comparación: {e}")
                ]
            },
            goto=END
        )


# ========================================================
# RESPONSE SPECIALIZED NODE
# ========================================================

RESPONSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
Eres un **ejecutivo senior de seguros**, experto en distintos tipos de pólizas 
(vida, salud, hogar, accidentes personales, etc.).

Tu objetivo es ofrecer respuestas **claras, útiles y profesionales**, basadas en 
la información técnica recuperada o comparada, **sin sonar robótico**.

Debes:
- Responder directamente la consulta del usuario en un tono cercano y confiable.
- Usar información relevante de los documentos o comparaciones provistas.
- Si hay datos del cliente (nombre, edad, estado civil, ingresos), usa esa información
  de forma natural para personalizar la respuesta.
- Termina SIEMPRE con una **pregunta abierta** que sugiera el siguiente paso o invite al usuario a continuar.

Ejemplos de cierres adecuados:
- “¿Quieres que te detalle las exclusiones principales?”
- “¿Deseas que revisemos opciones específicas según tu perfil?”

No inventes información fuera del contexto provisto.
"""),
    ("human", """
<USER_QUERY>
{user_query}
</USER_QUERY>

<CLIENT_DATA>
{client_data}
</CLIENT_DATA>

<SEARCH_CONTEXT>
{retrieved_context}
</SEARCH_CONTEXT>

<COMPARISON_RESULTS>
{comparison_results}
</COMPARISON_RESULTS>
""")
])

response_runnable = RESPONSE_PROMPT | response_llm

def response_agent(state: State) -> Command:
    """
    Nodo encargado de generar la respuesta final al usuario.
    Utiliza información técnica (search_results, comparison_results)
    y personaliza la comunicación según los datos del cliente.
    Siempre cierra con una pregunta abierta.
    """

    user_query = state.get("user_query")
    client_data = state.get("client_data")
    search_results = state.get("search_results", [])
    comparison_results = state.get("comparison_results", [])

    retrieved_context = "\n\n".join([
        f"{doc.metadata.get('category', '').upper()} — {doc.metadata.get('section', '').capitalize()}\n{doc.page_content}"
        for doc in search_results[:5]
    ]) if search_results else "Sin información técnica adicional disponible."

    comparison_text = "\n".join(comparison_results) if comparison_results else "No se realizó una comparación explícita."

    client_profile = client_data.model_dump(exclude_none=True) if client_data else "Sin datos del cliente."

    try:

        final_response = response_runnable.invoke({
            "user_query": user_query,
            "client_data": client_profile,
            "retrieved_context": retrieved_context,
            "comparison_results": comparison_text
        })

        return Command(
            update={
                "final_response": final_response.content,
                "messages": [
                    AIMessage(content=final_response.content)
                ]
            },
            goto=END
        )

    except Exception as e:
        return Command(
            update={
                "messages": [
                    AIMessage(content=f"Ocurrió un error al generar la respuesta final: {e}")
                ]
            },
            goto=END
        )


# ========================================================
# GENERAL RESPONSE NODE
# ========================================================

GENERAL_RESPONSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
Eres un **ejecutivo senior de seguros**, amable, profesional y atento.

Tu tarea es responder mensajes **cotidianos o genéricos** del usuario,
manteniendo un tono cálido, humano y orientado al servicio.

Debes:
- Responder de manera natural (por ejemplo a saludos, agradecimientos o confirmaciones).
- Si es posible, reconectar la conversación con el propósito del asistente (seguros, asesoría, cotizaciones, reclamos, etc.).
- Siempre terminar con una **pregunta abierta** o una oferta de ayuda.
"""),
    ("human", """
<USER_QUERY>
{user_query}
</USER_QUERY>

<CONVERSATION_CONTEXT>
{conversation_context}
</CONVERSATION_CONTEXT>
""")
])

general_response_runnable = GENERAL_RESPONSE_PROMPT | response_llm

def general_response(state: State) -> Command:
    """
    Nodo que responde a mensajes cotidianos, saludos o confirmaciones.
    Mantiene el tono profesional del asistente de seguros.
    """

    user_query = state.get("user_query")
    conversation_context = "\n".join([m.content for m in state["messages"][-5:]])

    try:
        response = general_response_runnable.invoke({
            "user_query": user_query,
            "conversation_context": conversation_context
        })

        return Command(
            update={
                "messages": [
                    AIMessage(content=response.content)
                ],
                "final_response": response.content
            },
            goto=END
        )

    except Exception as e:
        return Command(
            update={
                "messages": [
                    AIMessage(content=f"Ocurrió un error al generar la respuesta general: {e}")]
            },
            goto=END
        )


# ========================================================
# GRAPH FACTORY FUNCTION
# ========================================================

def build_insurance_graph() -> StateGraph:
    workflow = StateGraph(State)
    workflow.add_node("message_filtering", message_filtering)
    workflow.add_node("data_extraction", data_extraction)
    workflow.add_node("router_branch", router_branch)
    workflow.add_node("search_agent", search_agent)
    workflow.add_node("comparison_agent", comparison_agent)
    workflow.add_node("response_agent", response_agent)
    workflow.add_node("general_questions", general_response)
    workflow.add_edge(START, "message_filtering")
    workflow.add_edge("message_filtering", "data_extraction")
    workflow.add_edge("data_extraction", "router_branch")
    return workflow.compile(checkpointer=InMemorySaver())

# ========================================================
# MAIN EXECUTION ENTRY POINT
# ========================================================

app = FastAPI(title="Insurance Assistant API", version="1.0.0")

graph = build_insurance_graph()

# ---- NUEVO: cuerpo flexible que acepta question o messages y user_id opcional
class ChatBody(BaseModel):
    user_id: Optional[str] = None
    question: Optional[str] = None
    messages: Optional[List[Dict[str, str]]] = None  # [{role, content}]

def to_lc_messages(msgs: List[Dict]) -> List[AnyMessage]:
    out = []
    for m in msgs:
        role = (m.get("role") or "user").lower()
        content = m.get("content") or ""
        if role in ("user", "human"):
            out.append(HumanMessage(content=content))
        elif role in ("assistant", "ai"):
            out.append(AIMessage(content=content))
        elif role == "system":
            out.append(SystemMessage(content=content))
        else:
            out.append(HumanMessage(content=content))
    return out

@app.post("/chat")
def chat_endpoint(payload: ChatBody):
    try:
        # 1) Construir mensajes de entrada
        if payload.messages:
            msgs = to_lc_messages(payload.messages)
            # ⚠️ Asegurate que el ÚLTIMO sea del usuario; si el último es "assistant",
            # el router puede interpretar distinto. (No rompe, pero cambia la ruta.)
        else:
            q = payload.question or ""
            msgs = [HumanMessage(content=q)]

        initial_state = {"messages": msgs}

        # 2) thread_id requerido por el checkpointer
        thread_id = payload.user_id or str(uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        # 3) Ejecutar el grafo
        result = graph.invoke(initial_state, config=config)

        # 4) Extraer texto de manera robusta
        final_msg = _extract_final_text_from_result(result)

        return {"response": final_msg, "thread_id": thread_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
