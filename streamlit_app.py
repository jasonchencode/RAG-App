import asyncio
import hashlib
from pathlib import Path
import time

import streamlit as st
import inngest
from dotenv import load_dotenv
import os
import requests

load_dotenv()

st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")


def _is_inngest_production() -> bool:
    return os.getenv("INNGEST_IS_PRODUCTION", "false").strip().lower() in ("1", "true", "yes")


def get_uploads_dir() -> Path:
    raw = os.getenv("UPLOADS_DIR")
    return Path(raw.strip()) if raw and raw.strip() else Path("uploads")


@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="rag_app", is_production=_is_inngest_production())


def save_uploaded_pdf(file_name: str, file_bytes: bytes) -> Path:
    uploads_dir = get_uploads_dir()
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file_name).name
    file_path = uploads_dir / safe_name
    file_path.write_bytes(file_bytes)
    return file_path


def get_upload_fingerprint(file_name: str, file_bytes: bytes) -> tuple[str, str]:
    safe_name = Path(file_name).name
    digest = hashlib.sha256(file_bytes).hexdigest()
    return (safe_name, digest)


def should_ingest_upload(fingerprint: tuple[str, str], session_state: dict) -> bool:
    return session_state.get("last_ingested_file") != fingerprint


async def send_rag_ingest_event(pdf_path: Path) -> None:
    client = get_inngest_client()
    await client.send(
        inngest.Event(
            name="rag/ingest_pdf",
            data={
                "pdf_path": str(pdf_path.resolve()),
                "source_id": pdf_path.name,
            },
        )
    )


st.title("Upload a PDF to Ingest")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is None:
    st.session_state.pop("last_ingested_file", None)
else:
    file_bytes = uploaded.getvalue()
    fingerprint = get_upload_fingerprint(uploaded.name, file_bytes)
    safe_name = fingerprint[0]

    if should_ingest_upload(fingerprint, st.session_state):
        with st.spinner("Uploading and triggering ingestion..."):
            path = save_uploaded_pdf(safe_name, file_bytes)
            # Kick off the event and block until the send completes
            asyncio.run(send_rag_ingest_event(path))
            st.session_state["last_ingested_file"] = fingerprint
            # Small pause for user feedback continuity
            time.sleep(0.3)
        st.success(f"Triggered ingestion for: {path.name}")
        st.caption("You can upload another PDF if you like.")
    else:
        st.info(f"Already triggered ingestion for: {safe_name}")
        st.caption("Upload a different or updated PDF to ingest again.")

st.divider()
st.title("Ask a question about your PDFs")


async def send_rag_query_event(question: str, top_k: int) -> str:
    client = get_inngest_client()
    result = await client.send(
        inngest.Event(
            name="rag/query_pdf_ai",
            data={
                "question": question,
                "top_k": top_k,
            },
        )
    )

    return result[0]


def _inngest_api_base() -> str:
    # Local dev server default; configurable via INNGEST_API_BASE or INNGEST_BASE_URL
    explicit = os.getenv("INNGEST_API_BASE")
    if explicit and explicit.strip():
        return explicit.strip().rstrip("/")
    base = os.getenv("INNGEST_BASE_URL")
    if base and base.strip():
        return f"{base.strip().rstrip('/')}/v1"
    return "http://127.0.0.1:8288/v1"


def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    return data.get("data", [])


def wait_for_run_output(event_id: str, timeout_s: float = 120.0, poll_interval_s: float = 0.5) -> dict:
    start = time.time()
    last_status = None
    while True:
        runs = fetch_runs(event_id)
        if runs:
            run = runs[0]
            status = run.get("status")
            last_status = status or last_status
            if status in ("Completed", "Succeeded", "Success", "Finished"):
                return run.get("output") or {}
            if status in ("Failed", "Cancelled"):
                raise RuntimeError(f"Function run {status}")
        if time.time() - start > timeout_s:
            raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")
        time.sleep(poll_interval_s)


with st.form("rag_query_form"):
    question = st.text_input("Your question")
    top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=20, value=5, step=1)
    submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        with st.spinner("Sending event and generating answer..."):
            # Fire-and-forget event to Inngest for observability/workflow
            event_id = asyncio.run(send_rag_query_event(question.strip(), int(top_k)))
            # Poll the local Inngest API for the run's output
            output = wait_for_run_output(event_id)
            answer = output.get("answer", "")
            sources = output.get("sources", [])

        st.subheader("Answer")
        st.write(answer or "(No answer)")
        if sources:
            st.caption("Sources")
            for s in sources:
                st.write(f"- {s}")