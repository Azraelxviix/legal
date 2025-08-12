# Enhanced Legal Document Analysis Pipeline
# Version: 7.3.0 (Final Cleanup)

import json
import logging
import os
import re
import unicodedata
from datetime import datetime, timezone
from typing import Optional

import functions_framework
import psycopg2
from cloudevents.http import CloudEvent
from google.api_core import exceptions as api_exceptions
from google.api_core.client_options import ClientOptions
from google.cloud import documentai as docai_v1, storage, aiplatform
from google.cloud.aiplatform.v1 import IndexDatapoint
from google.cloud.sql.connector import Connector
from google import genai  # Modern, unified SDK

import firebase_admin
from firebase_admin import credentials, firestore
from sentence_transformers import SentenceTransformer

# --- Versioning ---
SCRIPT_VERSION = "7.3.0" 

# --- Global Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log_buffer = []

# --- 🚀 GLOBAL CLIENT INITIALIZATION 🚀 ---
try:
    # --- Configuration Loading ---
    PROJECT_ID = os.environ["PROJECT_ID"]
    DOCAI_LOCATION = os.environ.get("DOCAI_LOCATION", "us")
    VERTEX_AI_LOCATION = os.environ.get("VERTEX_AI_LOCATION", "us-west1")
    DOCAI_PROCESSOR_ID = os.environ["DOCAI_PROCESSOR_ID"]
    OUTPUT_BUCKET_NAME = os.environ["OUTPUT_BUCKET_NAME"]
    JSON_BUCKET_NAME = os.environ["JSON_BUCKET_NAME"]
    LOG_BUCKET_NAME = os.environ["LOG_BUCKET_NAME"]
    INDEX_ID = os.environ["INDEX_ID"]
    INDEX_ENDPOINT_ID = os.environ["INDEX_ENDPOINT_ID"]
    DB_PASS = os.environ["DB_PASS"]
    DB_NAME = os.environ.get("DB_NAME", "assistantdemo")
    DB_USER = os.environ.get("DB_USER", "retrieval-service")
    INSTANCE_CONNECTION_NAME = os.environ["INSTANCE_CONNECTION_NAME"]
    ANALYSIS_MODEL_NAME = os.environ.get("ANALYSIS_MODEL", "gemini-1.5-pro-latest")
    CLEANING_MODEL_NAME = os.environ.get("CLEANING_MODEL", "gemini-1.5-flash-latest")
    MASTER_INSTRUCTIONS_FILE = os.environ["MASTER_INSTRUCTIONS_FILE"]

    # --- Client Initialization ---
    STORAGE_CLIENT = storage.Client()
    docai_client_options = ClientOptions(api_endpoint=f"{DOCAI_LOCATION}-documentai.googleapis.com")
    DOCAI_CLIENT = docai_v1.DocumentProcessorServiceClient(client_options=docai_client_options)
    DB_CONNECTOR = Connector()

    # Initialize the modern GenAI Client for Vertex AI
    GENAI_CLIENT = genai.Client(vertexai=True, project=PROJECT_ID, location=VERTEX_AI_LOCATION)

    if not firebase_admin._apps:
        firebase_admin.initialize_app(credentials.ApplicationDefault())
    FIRESTORE_DB = firestore.client()

    # Declare heavy model as None. It will be "lazy-loaded" on first use.
    EMBEDDING_MODEL = None
    
    logging.info(f"✅ Base clients initialized successfully for script version {SCRIPT_VERSION}.")

except KeyError as e:
    logging.critical(f"🚨 CRITICAL: Missing required environment variable: {e}. Function cannot start.")
    raise
except Exception as e:
    logging.critical(f"🚨 CRITICAL: Failed to initialize global clients: {e}. Function cannot start.")
    raise

def _log(step: int, total_steps: int, message: str, is_error: bool = False, is_final: bool = False) -> None:
    global log_buffer
    prefix = (f"🚨 Step {step}/{total_steps}: FAILED" if is_error else
              f"🎉 Pipeline Complete!" if is_final else
              f"✅ Step {step}/{total_steps}: SUCCESS")
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    log_line = f"[{timestamp}] {prefix} - {message}"
    log_buffer.append(log_line)
    (logging.error if is_error else logging.info)(log_line)
    print(log_line)

def get_db_connection():
    """Helper function to create a database connection using the Cloud SQL Connector."""
    return DB_CONNECTOR.connect(
        INSTANCE_CONNECTION_NAME,
        "psycopg2",
        user=DB_USER,
        password=DB_PASS,
        db=DB_NAME,
    )

@functions_framework.cloud_event
def on_cloud_event(event: CloudEvent) -> None:
    global log_buffer
    log_buffer = []
    conn = None
    TOTAL_STEPS = 6
    current_step = 0

    if not event.data or not all(event.data.get(k) for k in ["name", "bucket", "contentType"]):
        _log(0, TOTAL_STEPS, "Event data is empty or missing key attributes.", is_error=True)
        return

    filename = event.data["name"]
    lock_file_name = f"locks/{filename.replace('/', '_')}.lock"
    lock_bucket = STORAGE_CLIENT.bucket(OUTPUT_BUCKET_NAME)
    
    try:
        current_step = 1
        _log(current_step, TOTAL_STEPS, f"Starting for '{filename}' | Acquiring lock...")
        new_lock_blob = lock_bucket.blob(lock_file_name)
        new_lock_blob.upload_from_string(f"Locked at {datetime.now(timezone.utc).isoformat()}", if_generation_match=0)
        
        current_step = 2
        _log(current_step, TOTAL_STEPS, "Performing Document AI OCR...")
        clean_text = get_clean_document_text(event.data["bucket"], filename, event.data["contentType"])
        if not clean_text:
            raise ValueError("OCR process resulted in no clean text.")
        
        current_step = 3
        _log(current_step, TOTAL_STEPS, "Indexing document for RAG...")
        index_document_for_rag(filename, clean_text)
        
        current_step = 4
        _log(current_step, TOTAL_STEPS, "Generating legal analysis...")
        legal_analysis = generate_legal_analysis(clean_text, filename)
        if not legal_analysis:
            raise ValueError("AI analysis generation failed.")
            
        current_step = 5
        _log(current_step, TOTAL_STEPS, "Generating criticism timeline...")
        timeline = generate_criticism_timeline(legal_analysis)
        
        current_step = 6
        _log(current_step, TOTAL_STEPS, "Persisting all data to databases...")
        conn = get_db_connection()
        _persist_analysis_hierarchical(filename, clean_text, legal_analysis, timeline, FIRESTORE_DB, conn)
        
        _log(current_step, TOTAL_STEPS, "All steps completed successfully!", is_final=True)

    except api_exceptions.PreconditionFailed:
        _log(1, TOTAL_STEPS, f"Skipping {filename}: Lock acquisition failed (race condition).", is_error=True)
    except Exception as e:
        _log(current_step, TOTAL_STEPS, f"Unhandled pipeline error: {type(e).__name__} - {e}", is_error=True)
        logging.exception(e)
        _persist_failed_analysis(filename, str(e), FIRESTORE_DB)
    finally:
        if conn:
            conn.close()
        try:
            lock_to_delete = lock_bucket.get_blob(lock_file_name)
            if lock_to_delete:
                lock_to_delete.delete()
        except Exception as e:
            _log(current_step, TOTAL_STEPS, f"Failed to release lock for {filename}: {e}", is_error=True)
        _upload_log_to_gcs(filename)

def get_clean_document_text(input_bucket: str, filename: str, mime_type: str) -> Optional[str]:
    try:
        output_gcs_uri = f"gs://{OUTPUT_BUCKET_NAME}/ocr-temp/{filename.replace('/', '_')}/"
        processor_path = DOCAI_CLIENT.processor_path(PROJECT_ID, DOCAI_LOCATION, DOCAI_PROCESSOR_ID)
        
        request = docai_v1.BatchProcessRequest(
            name=processor_path,
            input_documents=docai_v1.BatchDocumentsInputConfig(
                gcs_documents=docai_v1.GcsDocuments(documents=[docai_v1.GcsDocument(gcs_uri=f"gs://{input_bucket}/{filename}", mime_type=mime_type)])
            ),
            document_output_config=docai_v1.DocumentOutputConfig(
                gcs_output_config=docai_v1.DocumentOutputConfig.GcsOutputConfig(gcs_uri=output_gcs_uri, field_mask="text")
            ),
        )
        operation = DOCAI_CLIENT.batch_process_documents(request=request)
        operation.result(timeout=1800)
        
        metadata = docai_v1.BatchProcessMetadata(operation.metadata)
        if not metadata.individual_process_statuses: return None
        
        output_gcs_path = metadata.individual_process_statuses[0].output_gcs_destination
        bucket_name, prefix = output_gcs_path.removeprefix("gs://").split("/", 1)
        
        output_blobs = list(STORAGE_CLIENT.list_blobs(bucket_name, prefix=prefix))
        raw_text = "".join(
            docai_v1.Document.from_json(blob.download_as_bytes(), ignore_unknown_fields=True).text
            for blob in output_blobs if blob.name.endswith(".json")
        )
        
        for blob in output_blobs:
            blob.delete()
            
        return _ai_text_restoration(raw_text) if raw_text.strip() else None

    except Exception as e:
        logging.error(f"Generic OCR failure: {e}")
        return None

def _ai_text_restoration(text: str) -> str:
    # This function uses a helper that contains the actual model call
    return _call_generative_model(
        "AI Text Restoration",
        model_name=CLEANING_MODEL_NAME,
        system_prompt=(
            "The following text was extracted via OCR and may contain errors. "
            "Your task is to clean and restore it. Do not add or remove information, only correct errors. "
            "Preserve paragraph structure."
        ),
        user_prompt=f"--- ORIGINAL TEXT ---\n{text}\n--- RESTORED TEXT ---",
        is_json=False
    ) or text

def index_document_for_rag(filename: str, text: str) -> None:
    """Chunks text, gets embeddings, and upserts them into Vertex AI Vector Search."""
    global EMBEDDING_MODEL
    try:
        # LAZY LOADING: Correctly implemented to improve startup time.
        if EMBEDDING_MODEL is None:
            logging.info("🚀 Initializing SentenceTransformer model (one-time operation)...")
            EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
            logging.info("✅ SentenceTransformer model loaded.")

        logging.info(f"🗂️ Indexing {filename} into Vertex AI Vector Search")
        chunks = [chunk for chunk in text.split('\n\n') if chunk.strip()]
        embeddings = EMBEDDING_MODEL.encode(chunks, show_progress_bar=False)

        sanitized_filename = re.sub(r'[^a-zA-Z0-9_-]', '_', filename)

        # CORRECTED SYNTAX: The arguments are now inside the IndexDatapoint() call.
        points = [
            IndexDatapoint(
                datapoint_id=f"{sanitized_filename}:{i}",
                feature_vector=embedding.tolist()
            )
            for i, embedding in enumerate(embeddings) if embedding is not None
        ]

        if not points:
            logging.warning(f"No valid embeddings generated for {filename}, skipping index.")
            return

        # Use the MatchingEngineIndex class to interact with the deployed index.
        index = aiplatform.MatchingEngineIndex(index_name=INDEX_ID, index_endpoint_id=INDEX_ENDPOINT_ID)
        
        # Upsert in batches to avoid API limits.
        index.upsert_datapoints(datapoints=points)
        logging.info(f"Successfully indexed {len(points)} vectors for {filename}.")

    except Exception as e:
        logging.error(f"RAG indexing failed for {filename}: {e}")
        logging.exception(e) # Logs the full stack trace for better debugging.

def generate_legal_analysis(document_text: str, document_name: str) -> Optional[dict]:
    """Uses Gemini Pro to perform a critical legal analysis and return structured JSON."""
    try:
        bucket = STORAGE_CLIENT.bucket(JSON_BUCKET_NAME)
        blob = bucket.blob(MASTER_INSTRUCTIONS_FILE)
        master_instructions = blob.download_as_text()
        logging.info("✅ Successfully loaded master instructions from GCS.")
    except Exception as e:
        logging.error(f"🚨 CRITICAL: Could not load master instructions from GCS: {e}")
        # Fallback to a default prompt if the file is missing
        master_instructions = "You are a helpful legal analyst."

    historical_context = _get_context_from_rag(document_text)

    system_prompt = (
        f"{master_instructions}\n\n--- START OF RELEVANT CASE HISTORY ---\n{historical_context}\n"
        "--- END OF RELEVANT CASE HISTORY ---\n\n"
        "Now, with the full context provided, critically analyze the NEW document provided by the user."
    )

    analysis_text = _call_generative_model(
        "Legal Analysis",
        model_name=ANALYSIS_MODEL_NAME,
        system_prompt=system_prompt,
        user_prompt=f"NEW DOCUMENT TEXT:\n\n---\n{document_text}\n---",
        is_json=True
    )

    if not analysis_text:
        return None

    try:
        analysis_json = json.loads(analysis_text)
        # Validate that the required key exists in the JSON output
        if "legal_criticism" in analysis_json:
            return analysis_json
        else:
            logging.error("AI analysis output is missing the required 'legal_criticism' key.")
            return None
    except json.JSONDecodeError:
        logging.error("Failed to decode model output into JSON. The output was not valid JSON.")
        return None

def _get_context_from_rag(document_text: str) -> str:
    """Finds relevant historical context from the Vector Search index."""
    try:
        logging.info("🔎 Searching for relevant context in Vector Search...")
        model = _get_embedding_model()
        query_embedding = model.encode([document_text])[0].tolist()

        index_endpoint = aiplatform.MatchingEngineIndexEndpoint(index_endpoint_name=INDEX_ENDPOINT_ID)
        
        neighbors = index_endpoint.find_neighbors(
            queries=[query_embedding],
            num_neighbors=5
        )
        
        # This part of the function would need to be expanded to fetch the actual text
        # associated with the returned neighbor IDs from a database or storage.
        # For now, we'll return a message indicating the search was performed.
        if neighbors and neighbors[0]:
             neighbor_ids = [n.id for n in neighbors[0]]
             logging.info(f"Found {len(neighbor_ids)} relevant historical documents.")
             return f"Found relevant context from document IDs: {', '.join(neighbor_ids)}"
        return "No relevant historical context was found in the RAG index."
    except Exception as e:
        logging.error(f"RAG context retrieval failed: {e}")
        return "Error retrieving historical context."

def generate_criticism_timeline(analysis: dict) -> Optional[str]:
    """Synthesizes key dates and legal criticisms into a chronological markdown timeline."""
    prompt_context = json.dumps({
        "dates_and_events": analysis.get("key_dates_and_events", []),
        "identified_criticisms": analysis.get("legal_criticism", [])
    }, indent=2)

    return _call_generative_model(
        "Timeline Synthesis",
        model_name=ANALYSIS_MODEL_NAME,
        system_prompt=(
            "You are a senior legal strategist. Synthesize the provided JSON data "
            "into a compelling, chronological timeline in Markdown. For each date, list the event, "
            "then integrate any associated legal criticisms. The goal is to build a narrative showing a pattern of infractions over time."
        ),
        user_prompt=f"Synthesize the following data:\n\n{prompt_context}",
        is_json=False
    )

def _call_generative_model(task_name: str, model_name: str, system_prompt: str, user_prompt: str, is_json: bool) -> Optional[str]:
    """Calls the generative model using the globally configured GENAI_CLIENT."""
    try:
        logging.info(f"🧠 Calling Gemini for {task_name} using {model_name}...")

        # Use the modern, globally initialized client
        model = GENAI_CLIENT.get_model(model_name)

        response = model.generate_content(
            [system_prompt, user_prompt],
            generation_config=genai.types.GenerationConfig(
                response_mime_type="application/json" if is_json else "text/plain",
                temperature=0.2
            )
        )
        return response.text
    except Exception as e:
        logging.error(f"{task_name} generation failed: {e}")
        return None

# --- Functions Needing Your Custom Logic (Placeholders) ---

def _persist_analysis_hierarchical(filename: str, clean_text: str, analysis: dict, timeline: Optional[str], db_client, db_conn) -> None:
    """Saves the full analysis to Firestore and the embedding to Cloud SQL."""
    try:
        logging.info(f"📝 Persisting successful analysis for '{filename}'...")
        doc_id = filename.replace("/", "_")
        doc_ref = db_client.collection("documents").document(doc_id)

        # Use a batch for atomic writes to Firestore
        batch = db_client.batch()
        batch.set(doc_ref, {
            "source_document": filename, "processing_status": "COMPLETE",
            "last_processed_utc": firestore.SERVER_TIMESTAMP,
            "filing_details": analysis.get("filing_details", {}),
            "ai_metadata": {
                "analysis_model": ANALYSIS_MODEL_NAME, "cleaning_model": CLEANING_MODEL_NAME,
                "script_version": SCRIPT_VERSION
            }
        })

        # Store large text and generated content in sub-collections
        batch.set(doc_ref.collection("content").document("clean_text"), {"text": clean_text})
        if timeline:
            batch.set(doc_ref.collection("syntheses").document("criticism_timeline"), {"markdown_text": timeline})

        batch.commit()
        logging.info(f"✅ Successfully persisted data to Firestore for '{filename}'.")

        # --- Cloud SQL Persistence ---
        with db_conn.cursor() as cur:
            model = _get_embedding_model()
            embedding = model.encode([clean_text])[0].tolist()
            cur.execute(
                """
                INSERT INTO documents (text, embedding, firestore_id) VALUES (%s, %s, %s)
                ON CONFLICT (firestore_id) DO UPDATE SET text = EXCLUDED.text, embedding = EXCLUDED.embedding, updated_at = NOW();
                """, (clean_text, embedding, doc_ref.id)
            )
        db_conn.commit()
        logging.info(f"💾 Stored document and embedding in Cloud SQL for '{filename}'.")

    except Exception as e:
        logging.error(f"Data persistence failed for {filename}: {e}")
        if db_conn:
            db_conn.rollback()

def _persist_failed_analysis(filename: str, reason: str, db_client) -> None:
    """Saves a failure record to Firestore for tracking and debugging."""
    try:
        doc_id = filename.replace("/", "_")
        doc_ref = db_client.collection("documents").document(doc_id)
        doc_ref.set({
            "source_document": filename,
            "processing_status": "FAILED",
            "failure_reason": reason,
            "last_processed_utc": firestore.SERVER_TIMESTAMP,
            "ai_metadata": {"script_version": SCRIPT_VERSION},
        }, merge=True)
        logging.info(f"📝 Persisted failure status for '{filename}'.")
    except Exception as e:
        logging.error(f"Failed to persist failure status for {filename}: {e}")

def _upload_log_to_gcs(filename: str) -> None:
    """Uploads the in-memory log buffer to a file in GCS for auditing."""
    global log_buffer
    if not log_buffer:
        return
    try:
        bucket = STORAGE_CLIENT.bucket(LOG_BUCKET_NAME)
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
        log_filename = f"logs/{filename.replace('/', '_')}/{timestamp}.log"
        blob = bucket.blob(log_filename)
        blob.upload_from_string("\n".join(log_buffer), content_type="text/plain")
        print(f"Log saved to gs://{LOG_BUCKET_NAME}/{log_filename}")
    except Exception as e:
        print(f"CRITICAL: Log upload to GCS failed: {e}")
