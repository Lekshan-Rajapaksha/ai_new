import os
import json
import re
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.llms import ChatMessage, MessageRole
from pydantic import BaseModel
from typing import List, Optional
import chromadb
from llama_index.core import VectorStoreIndex, PromptTemplate, SimpleDirectoryReader
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.core import Settings
from fastapi.responses import StreamingResponse
from typing import AsyncIterator
import random
from cachetools import TTLCache
from cachetools.keys import hashkey
import asyncio

load_dotenv()

app = FastAPI(title="University AI Study Assistant API")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the data folder so PDFs can be fetched directly by the frontend viewer
app.mount("/data", StaticFiles(directory="./data"), name="data")

# Load index from ChromaDB
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_collection("university_ai")
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
index = VectorStoreIndex.from_vector_store(
    ChromaVectorStore(chroma_collection=chroma_collection),
    embed_model=embed_model,
)

# ── API Key Pools ─────────────────────────────────────────────
# Each list holds one or more API keys for that provider.
# When one key hits a rate limit the backend rotates to the next.
groq_keys:   list = [k for k in [os.environ.get("GROQ_API_KEY", "")] if k]
gemini_keys: list = [k for k in [os.environ.get("GEMINI_API_KEY", "")] if k]

# Active key index per provider
groq_key_idx:   int = 0
gemini_key_idx: int = 0

# ── Token Usage Store ──────────────────────────────────────────
# Cumulative estimated tokens used per model (in-memory, resets on restart)
token_usage: dict = {
    "groq":             0,
    "gemini-2.0-flash": 0,
    "gemini-2.5-flash": 0,
    "gemini-2.5-pro":   0,
}

# Conservative display limits per model
TOKEN_LIMITS: dict = {
    "groq":             14_400,
    "gemini-2.0-flash": 1_000_000,
    "gemini-2.5-flash": 1_000_000,
    "gemini-2.5-pro":   250_000,
}

# ── LLM Factory ───────────────────────────────────────────────
def _build_groq(api_key: str):
    return Groq(model="llama-3.1-8b-instant", api_key=api_key, temperature=0.6, top_p=0.9)

def _build_gemini(model: str, api_key: str):
    return GoogleGenAI(model=model, api_key=api_key, temperature=0.6)

def _current_groq_key() -> str:
    return groq_keys[groq_key_idx] if groq_keys else ""

def _current_gemini_key() -> str:
    return gemini_keys[gemini_key_idx] if gemini_keys else ""

# ── LLM Registry ─────────────────────────────────────────────
groq_llm = _build_groq(_current_groq_key()) if groq_keys else None

_gkey = _current_gemini_key()
gemini_flash    = _build_gemini("gemini-2.0-flash", _gkey) if _gkey else None
gemini_25_flash = _build_gemini("gemini-2.5-flash", _gkey) if _gkey else None
gemini_25_pro   = _build_gemini("gemini-2.5-pro",   _gkey) if _gkey else None

LLMS: dict = {
    "groq":             groq_llm,
    "gemini-2.0-flash": gemini_flash,
    "gemini-2.5-flash": gemini_25_flash,
    "gemini-2.5-pro":   gemini_25_pro,
}

def _rotate_key(provider: str) -> bool:
    """Try rotating to the next key in the pool. Returns True if a new key is available."""
    global groq_key_idx, gemini_key_idx
    global groq_llm, gemini_flash, gemini_25_flash, gemini_25_pro

    if provider == "groq":
        if groq_key_idx + 1 < len(groq_keys):
            groq_key_idx += 1
            new_key = groq_keys[groq_key_idx]
            groq_llm = _build_groq(new_key)
            LLMS["groq"] = groq_llm
            Settings.llm = groq_llm
            print(f"🔄 Rotated to Groq key #{groq_key_idx + 1}")
            return True
        return False
    elif provider == "gemini":
        if gemini_key_idx + 1 < len(gemini_keys):
            gemini_key_idx += 1
            new_key = gemini_keys[gemini_key_idx]
            gemini_flash    = _build_gemini("gemini-2.0-flash", new_key)
            gemini_25_flash = _build_gemini("gemini-2.5-flash", new_key)
            gemini_25_pro   = _build_gemini("gemini-2.5-pro",   new_key)
            LLMS["gemini-2.0-flash"] = gemini_flash
            LLMS["gemini-2.5-flash"] = gemini_25_flash
            LLMS["gemini-2.5-pro"]   = gemini_25_pro
            print(f"🔄 Rotated to Gemini key #{gemini_key_idx + 1}")
            return True
        return False
    return False


# Default to groq for Settings (used by quiz/essay generators)
Settings.llm = groq_llm
Settings.embed_model = embed_model

# --- 2. INITIALIZED CACHE ---
# Create a cache that holds up to 1,000 items, and each item "lives" for 900 seconds (15 minutes)
cache = TTLCache(maxsize=1000, ttl=900)

def _clean_and_parse_json(llm_response_text: str):
    start_brace = llm_response_text.find('{')
    start_bracket = llm_response_text.find('[')
    
    if start_brace == -1 and start_bracket == -1:
        raise ValueError("No JSON object or list found in the response.")
        
    if start_brace == -1:
        start_index = start_bracket
    elif start_bracket == -1:
        start_index = start_brace
    else:
        start_index = min(start_brace, start_bracket)

    end_brace = llm_response_text.rfind('}')
    end_bracket = llm_response_text.rfind(']')
    
    if end_brace == -1 and end_bracket == -1:
        raise ValueError("Incomplete JSON object or list in the response.")

    end_index = max(end_brace, end_bracket) + 1
    
    json_str = llm_response_text[start_index:end_index]
    
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to decode JSON. Error: {e}. Raw text was: {json_str}")

def _load_pregenerated_quiz(degree: str, year: str, subject: str, num_questions: int) -> Optional[List[dict]]:
    """
    Tries to load a pre-generated quiz from a 'quizes.txt' file in the subject folder.
    """
    try:
        file_path = os.path.join('./data', degree, f"Year_{year}", subject, 'quizes.txt')

        if not os.path.exists(file_path):
            return None

        with open(file_path, 'r', encoding='utf-8') as f:
            quiz_data = json.load(f)

        if isinstance(quiz_data, list) and len(quiz_data) >= num_questions:
            return random.sample(quiz_data, num_questions)

    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        return None
    
    return None

# --- NEW HELPER FUNCTION TO LOAD ESSAYS FROM FILE ---
def _load_pregenerated_essays(degree: str, year: str, subject: str, num_questions: int) -> Optional[List[dict]]:
    """
    Tries to load pre-generated essays from an 'essays.txt' file in the subject folder.
    """
    try:
        file_path = os.path.join('./data', degree, f"Year_{year}", subject, 'essays.txt')

        if not os.path.exists(file_path):
            return None

        with open(file_path, 'r', encoding='utf-8') as f:
            essay_data = json.load(f)

        if isinstance(essay_data, list) and len(essay_data) >= num_questions:
            return random.sample(essay_data, num_questions)

    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        return None
    
    return None


def create_dynamic_filters(degree: str, year: str, subject: str, selected_pdfs: Optional[List[str]] = None):
    filters = [
        ExactMatchFilter(key="degree", value=degree),
        ExactMatchFilter(key="year", value=str(year)),
        ExactMatchFilter(key="subject", value=subject),
    ]
    if selected_pdfs and "All" not in selected_pdfs:
        if len(selected_pdfs) == 1:
            filters.append(ExactMatchFilter(key="file_name", value=selected_pdfs[0]))
    return MetadataFilters(filters=filters)

class ChatMessageRequest(BaseModel):
    role: str
    content: str

class QueryRequest(BaseModel):
    degree: str
    year: str
    subject: str
    selected_pdfs: List[str]
    query_text: str
    chat_history: List[ChatMessageRequest]
    model: Optional[str] = "groq"   # groq | gemini-2.0-flash | gemini-2.5-flash | gemini-2.5-pro


async def stream_chat_engine_func(
    degree: str, year: str, subject: str,
    selected_pdfs: List[str], query_text: str,
    chat_history: List[ChatMessageRequest],
    model: str = "groq"
) -> AsyncIterator[str]:
    if not all([degree, year, subject, selected_pdfs]):
        yield "Error: Missing required fields: degree, year, subject, and selected_pdfs."
        return
    if not index:
        yield "Error: Vector index is not available."
        return

    # Pick the LLM
    llm_instance = LLMS.get(model) or groq_llm
    if llm_instance is None:
        yield f"Error: Model '{model}' is not configured. Please check your API key."
        return

    filters = create_dynamic_filters(degree, year, subject, selected_pdfs)

    role_mapping = {"user": MessageRole.USER, "assistant": MessageRole.ASSISTANT}
    history = [ChatMessage(role=role_mapping.get(msg.role.lower(), MessageRole.USER), content=msg.content) for msg in chat_history]
    memory = ChatMemoryBuffer.from_defaults(chat_history=history, token_limit=3000)

    system_prompt = (
         "You are a warm, supportive university study assistant who explains concepts clearly and step by step. "
         "Your creator name is Lekshan Rajapaksha"
         "when answer is not from the context ,say it's from general knowledge"
         "Always write in a friendly, encouraging tone, but keep answers focused and easy to read. \n\n"
         "### Formatting Rules:\n"
         "- Use Markdown for structure.\n"
         "- **CRITICAL**: For mathematical equations, you MUST use LaTeX formatting. Use `$$` for block equations (e.g. `$$ E = mc^2 $$`) and `$` for inline math (e.g. `$x^2$`). Never use raw text for fractions or powers.\n"
         "- Start each main idea with a **clear heading** (###).\n"
         "- Highlight **important keywords** with bold (**word**).\n"
         "- Use bulleted lists for clarity, with one idea per line.\n"
         "- Leave blank lines between paragraphs and lists to improve readability.\n\n"
         "### Style Guidelines:\n"
         "- Break explanations into small, digestible chunks.\n"
         "- Where helpful, include short examples, formulas, or analogies.\n"
         "- Keep language simple, avoiding jargon unless necessary (and define it if used).\n"
         "- When the answer is based on provided context, clearly connect the explanation to the course materials provided.\n"
         "- If the context does not contain the answer, DO NOT pretend it does. Answer from general knowledge and EXPLICITLY state: 'This is from general knowledge'.\n"
         "- Conclude with a supportive question like: "
         "'Would you like me to show a worked example?' or 'Shall I explain this in more detail?'\n\n"
         "---------------------\n"
         "Context:\n{context_str}\n\n"
         "---------------------\n"
         "Question:\n{query_str}\n\n"
         "Answer (well-formatted with Markdown headers and clear line breaks):"
    )

    try:
        chat_engine = index.as_chat_engine(
            chat_mode="context",
            memory=memory,
            system_prompt=system_prompt,
            filters=filters,
            similarity_top_k=5,
            streaming=True,
            llm=llm_instance,
        )

        response_stream = await chat_engine.astream_chat(query_text)

        total_chars = 0
        async for token in response_stream.async_response_gen():
            total_chars += len(token)
            yield token

        # Estimate tokens (approx 4 chars per token) and update usage counter
        estimated_tokens = max(1, total_chars // 4)
        token_usage[model] = token_usage.get(model, 0) + estimated_tokens

        # After streaming completes, extract source nodes and append citations
        sources = []
        if hasattr(response_stream, "source_nodes") and response_stream.source_nodes:
            for node in response_stream.source_nodes:
                if "file_name" in node.metadata:
                    sources.append({
                        "file": node.metadata["file_name"],
                        "page": node.metadata.get("page_label", "1"),
                        "degree": degree,
                        "year": year,
                        "subject": subject
                    })
        
        # Deduplicate sources based on file and page
        unique_sources = []
        seen = set()
        for s in sources:
            key_str = f"{s['file']}::{s['page']}"
            if key_str not in seen:
                seen.add(key_str)
                unique_sources.append(s)
                
        if unique_sources:
            yield f"\n\n__SOURCES__\n{json.dumps(unique_sources)}"

    except Exception as e:
        err_str = str(e).lower()
        if "429" in str(e) or "rate limit" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
            print(f"⚠️ Rate limit hit for model '{model}': {e}")
            # Attempt key rotation
            provider = "groq" if model == "groq" else "gemini"
            rotated = _rotate_key(provider)
            yield "\n__RATE_LIMIT_ERROR__\n"
            if rotated:
                yield "\n__KEY_ROTATED__\n"
        else:
            print(f"❌ LLM error for model '{model}': {e}")
            yield f"\nError: {str(e)}\n"



def generate_quiz_func(degree: str, year: str, subject: str, selected_pdfs: List[str], num_questions: int):
    pregen_quiz = _load_pregenerated_quiz(degree, year, subject, num_questions)
    if pregen_quiz is not None:
        print(f"✅ Success: Serving {num_questions} pre-generated questions for {subject}.")
        return pregen_quiz

    print(f"ℹ️ Info: Pre-generated quiz for {subject} not found or insufficient. Generating with AI.")

    if not all([degree, year, subject]):
        raise HTTPException(status_code=400, detail="Please provide degree, year, and subject.")

    filters = create_dynamic_filters(degree, year, subject, selected_pdfs)
    
    retriever = index.as_retriever(filters=filters, similarity_top_k=25)
    retrieved_nodes = retriever.retrieve("key concepts, main topics, and important details from the course material")
    
    if selected_pdfs and "All" not in selected_pdfs:
        retrieved_nodes = [node for node in retrieved_nodes if node.metadata.get("file_name") in selected_pdfs]
    
    if not retrieved_nodes:
        raise HTTPException(status_code=404, detail="No documents found for the selected criteria.")
        
    context_str = "\n\n".join([r.get_content() for r in retrieved_nodes])

    quiz_generation_prompt = PromptTemplate(
        "You are an expert Instructional Designer creating a university-level multiple-choice quiz with {num_questions} questions, derived EXCLUSIVELY from the provided context. "
        "Your questions must target higher-order thinking (Applying, Analyzing, Evaluating). Avoid simple recall. "
        "Incorrect options (distractors) must be plausible but based on common misconceptions. "
        "Do NOT ask questions about document metadata (e.g., lecture week, PDF names, page numbers). "
        "Your response MUST be ONLY a valid JSON list of objects. Do not include any other text or markdown fences. "
        "Each object must have: 'question' (string), 'options' (list of 4 strings), 'correct_answer' (string), and 'description' (string explanation). "
        "**Crucially, ensure all special characters within JSON strings, such as newlines, are properly escaped (e.g., 'line one\\nline two').**\n\n"
        "---------------------\n"
        "Context:\n{context_str}\n\n"
        "---------------------\n"
        "JSON Quiz Output:"
    )

    formatted_prompt = quiz_generation_prompt.format(num_questions=num_questions, context_str=context_str)
    try:
        response = groq_llm.complete(formatted_prompt)
        quiz_data = _clean_and_parse_json(str(response))
        
        if not isinstance(quiz_data, list):
                 raise ValueError("Generated JSON is not a list.")

        return quiz_data[:num_questions]

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate or parse quiz: {str(e)}")

# --- UPDATED ESSAY GENERATION FUNCTION ---
def generate_essay_func(degree: str, year: str, subject: str, selected_pdfs: List[str], num_questions: int):
    # 1. Attempt to load pre-generated essays first
    pregen_essays = _load_pregenerated_essays(degree, year, subject, num_questions)
    if pregen_essays is not None:
        print(f"✅ Success: Serving {num_questions} pre-generated essays for {subject}.")
        return pregen_essays
    
    # 2. If it fails, fall back to AI generation
    print(f"ℹ️ Info: Pre-generated essays for {subject} not found or insufficient. Generating with AI.")

    if not all([degree, year, subject]):
        raise HTTPException(status_code=400, detail="Please provide degree, year, and subject.")

    filters = create_dynamic_filters(degree, year, subject, selected_pdfs)
    retriever = index.as_retriever(filters=filters, similarity_top_k=max(15, num_questions * 4))
    retrieved_nodes = retriever.retrieve("complex themes, key arguments, and main topics suitable for essay questions")
    
    if selected_pdfs and "All" not in selected_pdfs:
        retrieved_nodes = [node for node in retrieved_nodes if node.metadata.get("file_name") in selected_pdfs]
    
    if not retrieved_nodes:
        raise HTTPException(status_code=404, detail="No documents found for the selected criteria.")

    context_str = "\n\n".join([r.get_content() for r in retrieved_nodes])
    
    essay_prompt = PromptTemplate(
        "You are a university professor creating an exam. Generate {num_questions} insightful, open-ended essay questions based ONLY on the context provided. "
        "For each question, provide a comprehensive, well-structured model answer that is several paragraphs long. "
        "Your response MUST be ONLY a valid JSON list of objects. Do not include any other text or markdown fences. "
        "Each object must have two keys: 'question' (string) and 'answer' (string). "
        "**Crucially, ensure all special characters within JSON strings, such as newlines, are properly escaped (e.g., 'line one\\nline two').**\n\n"
        "---------------------\n"
        "Context:\n{context_str}\n\n"
        "---------------------\n"
        "JSON Essay Questions and Answers Output:"
    )

    formatted_prompt = essay_prompt.format(num_questions=num_questions, context_str=context_str)
    try:
        response = groq_llm.complete(formatted_prompt)
        essay_data = _clean_and_parse_json(str(response))
        
        if not isinstance(essay_data, list):
                 raise ValueError("Generated JSON is not a list.")

        if not essay_data:
            raise ValueError("Empty essay data generated.")
        return essay_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate essays: {str(e)}")

class GenerateRequest(BaseModel):
    degree: str
    year: str
    subject: str
    selected_pdfs: List[str]
    num_questions: int

@app.post("/query")
async def query(request: QueryRequest):
    model = request.model or "groq"
    cache_key = hashkey(
        request.degree,
        request.year,
        request.subject,
        tuple(request.selected_pdfs),
        request.query_text,
        model,  # cache separately per model
    )

    # --- CACHE HIT ---
    if cache_key in cache:
        print(f"✅ Cache HIT [{model}] for query: '{request.query_text}'")
        cached_chunks = cache[cache_key]

        async def stream_cached_response():
            for chunk in cached_chunks:
                yield chunk
                await asyncio.sleep(0.001)

        return StreamingResponse(stream_cached_response(), media_type="text/event-stream")

    # --- CACHE MISS ---
    print(f"ℹ️ Cache MISS [{model}] for query: '{request.query_text}'")

    async def stream_and_cache_response():
        all_chunks = []
        async for token in stream_chat_engine_func(
            request.degree,
            request.year,
            request.subject,
            request.selected_pdfs,
            request.query_text,
            request.chat_history,
            model=model,
        ):
            # Don't cache rate-limit errors
            if "__RATE_LIMIT_ERROR__" not in token:
                all_chunks.append(token)
            yield token

        if all_chunks:
            cache[cache_key] = all_chunks

    return StreamingResponse(stream_and_cache_response(), media_type="text/event-stream")

# ── Token Usage & Key Management Endpoints ────────────────────

@app.get("/token_usage")
def get_token_usage():
    """Return current token usage stats and key pool info for each model."""
    result = {}
    for model_name, used in token_usage.items():
        limit = TOKEN_LIMITS.get(model_name, 0)
        provider = "groq" if model_name == "groq" else "gemini"
        key_count = len(groq_keys) if provider == "groq" else len(gemini_keys)
        active_key_idx = groq_key_idx if provider == "groq" else gemini_key_idx
        result[model_name] = {
            "used": used,
            "limit": limit,
            "percent": round((used / limit) * 100, 1) if limit > 0 else 0,
            "provider": provider,
            "key_count": key_count,
            "active_key_index": active_key_idx,
        }
    return {"token_usage": result}


class AddApiKeyRequest(BaseModel):
    provider: str   # "groq" or "gemini"
    api_key: str

@app.post("/add_api_key")
def add_api_key(request: AddApiKeyRequest):
    """Add a new API key to the pool for a given provider."""
    provider = request.provider.lower().strip()
    api_key  = request.api_key.strip()

    if not api_key:
        raise HTTPException(status_code=400, detail="api_key must not be empty.")
    if provider not in ("groq", "gemini"):
        raise HTTPException(status_code=400, detail="provider must be 'groq' or 'gemini'.")

    if provider == "groq":
        if api_key in groq_keys:
            return {"status": "exists", "message": "Key already in Groq pool.", "key_count": len(groq_keys)}
        groq_keys.append(api_key)
        print(f"✅ New Groq key added to pool (total: {len(groq_keys)})")
        return {"status": "success", "message": f"Groq key added. Pool now has {len(groq_keys)} key(s).", "key_count": len(groq_keys)}
    else:
        if api_key in gemini_keys:
            return {"status": "exists", "message": "Key already in Gemini pool.", "key_count": len(gemini_keys)}
        gemini_keys.append(api_key)
        print(f"✅ New Gemini key added to pool (total: {len(gemini_keys)})")
        return {"status": "success", "message": f"Gemini key added. Pool now has {len(gemini_keys)} key(s).", "key_count": len(gemini_keys)}


@app.get("/degrees")
def get_degrees():
    data_path = './data'
    if os.path.exists(data_path):
        degrees = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]
        return {"degrees": degrees}
    return {"degrees": []}

@app.get("/subjects")
def get_subjects(degree: str, year: str):
    if not degree or not year:
        raise HTTPException(status_code=400, detail="Degree and year required.")
    year_folder = f"Year_{year}"
    subject_path = os.path.join('./data', degree, year_folder)
    if os.path.exists(subject_path):
        subjects = [s for s in os.listdir(subject_path) if os.path.isdir(os.path.join(subject_path, s))]
        return {"subjects": subjects}
    return {"subjects": []}

@app.get("/pdfs")
def get_pdfs(degree: str, year: str, subject: str):
    if not all([degree, year, subject]):
        raise HTTPException(status_code=400, detail="Degree, year, and subject required.")
    pdf_path = os.path.join('./data', degree, f"Year_{year}", subject)
    if os.path.exists(pdf_path):
        pdfs = [f for f in os.listdir(pdf_path) if f.lower().endswith('.pdf')]
        return {"pdfs": ["All"] + pdfs}
    return {"pdfs": []}

@app.post("/generate_quiz")
def generate_quiz(request: GenerateRequest):
    quiz_data = generate_quiz_func(request.degree, request.year, request.subject, request.selected_pdfs, request.num_questions)
    return {"quiz": quiz_data}

@app.post("/generate_essay")
def generate_essay(request: GenerateRequest):
    essay_data = generate_essay_func(request.degree, request.year, request.subject, request.selected_pdfs, request.num_questions)
    return {"essays": essay_data}


# --- DATA PORTAL ENDPOINTS ---

class CreateDegreeRequest(BaseModel):
    degree: str

class CreateSubjectRequest(BaseModel):
    degree: str
    year: str
    subject: str

@app.get("/data_hierarchy")
def get_data_hierarchy():
    data_path = './data'
    hierarchy = {}
    if not os.path.exists(data_path):
        return {"hierarchy": hierarchy}
    
    try:
        degrees = sorted([d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))])
        for degree in degrees:
            degree_path = os.path.join(data_path, degree)
            hierarchy[degree] = {}
            years = sorted([y for y in os.listdir(degree_path) if os.path.isdir(os.path.join(degree_path, y))])
            for year in years:
                year_path = os.path.join(degree_path, year)
                hierarchy[degree][year] = {}
                subjects = sorted([s for s in os.listdir(year_path) if os.path.isdir(os.path.join(year_path, s))])
                for subject in subjects:
                    subject_path = os.path.join(year_path, subject)
                    pdfs = sorted([f for f in os.listdir(subject_path) if f.lower().endswith('.pdf')])
                    hierarchy[degree][year][subject] = pdfs
    except Exception as e:
        print(f"Error building hierarchy: {e}")
    return {"hierarchy": hierarchy}

@app.post("/create_degree")
def create_degree(request: CreateDegreeRequest):
    degree_name = re.sub(r'[^a-zA-Z0-9_\- ]', '', request.degree).strip().replace(' ', '_')
    if not degree_name:
        raise HTTPException(status_code=400, detail="Invalid degree name.")
    
    degree_path = os.path.join('./data', degree_name)
    if os.path.exists(degree_path):
        return {"status": "success", "message": "Degree already exists", "degree": degree_name}
    
    try:
        os.makedirs(degree_path, exist_ok=True)
        for y in range(1, 5):
            os.makedirs(os.path.join(degree_path, f"Year_{y}"), exist_ok=True)
        return {"status": "success", "message": "Degree created successfully", "degree": degree_name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create degree: {str(e)}")

@app.post("/create_subject")
def create_subject(request: CreateSubjectRequest):
    degree_name = re.sub(r'[^a-zA-Z0-9_\- ]', '', request.degree).strip()
    year_name = f"Year_{request.year}"
    subject_name = re.sub(r'[^a-zA-Z0-9_\- ]', '', request.subject).strip().replace(' ', '_')
    
    if not degree_name or not request.year or not subject_name:
        raise HTTPException(status_code=400, detail="Invalid degree, year, or subject name.")
    
    subject_path = os.path.join('./data', degree_name, year_name, subject_name)
    if os.path.exists(subject_path):
        return {"status": "success", "message": "Subject already exists", "subject": subject_name}
    
    try:
        os.makedirs(subject_path, exist_ok=True)
        return {"status": "success", "message": "Subject created successfully", "subject": subject_name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create subject: {str(e)}")

@app.post("/upload_pdf")
async def upload_pdf(
    degree: str = Form(...),
    year: str = Form(...),
    subject: str = Form(...),
    file: UploadFile = File(...)
):
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    degree_name = re.sub(r'[^a-zA-Z0-9_\- ]', '', degree).strip()
    year_folder = f"Year_{year}"
    subject_name = re.sub(r'[^a-zA-Z0-9_\- ]', '', subject).strip()
    filename = re.sub(r'[^a-zA-Z0-9_\-\. ]', '', file.filename).strip()
    
    target_dir = os.path.join('./data', degree_name, year_folder, subject_name)
    os.makedirs(target_dir, exist_ok=True)
    
    file_path = os.path.join(target_dir, filename)
    
    try:
        contents = await file.read()
        with open(file_path, "wb") as f:
            f.write(contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    
    if index is None:
        raise HTTPException(status_code=500, detail="Vector index is not initialized. File saved, but not indexed.")
    
    try:
        reader = SimpleDirectoryReader(input_files=[file_path])
        docs = reader.load_data()
        
        for doc in docs:
            doc.metadata.update({
                "degree": degree_name,
                "year": str(year),
                "subject": subject_name,
                "file_name": filename
            })
            index.insert(doc)
            
        cache.clear()
        return {
            "status": "success",
            "message": f"Successfully uploaded and indexed {filename}",
            "file_name": filename
        }
    except Exception as e:
        print(f"❌ Indexing error for {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"File uploaded, but indexing failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)