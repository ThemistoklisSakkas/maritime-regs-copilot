"""Maritime Regulations Copilot: Streamlit UI.

Run with: uv run streamlit run app/streamlit_app.py
All logic lives in the marcopilot package; this file only renders it.
"""

from __future__ import annotations

import os
from datetime import date

import streamlit as st

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from marcopilot.answering.answer import Answerer, AnswerResult  # noqa: E402
from marcopilot.answering.llm import LLMError, build_provider, cost_usd  # noqa: E402
from marcopilot.config import load_config, load_secrets  # noqa: E402
from marcopilot.extraction.checks import check_report  # noqa: E402
from marcopilot.extraction.extractor import extract_report  # noqa: E402
from marcopilot.extraction.generator import load_dataset  # noqa: E402
from marcopilot.extraction.schema import NoonReport, find_vessel, load_vessels  # noqa: E402
from marcopilot.ingestion.pipeline import CHUNKS_FILE, load_chunks  # noqa: E402
from marcopilot.presentation import (  # noqa: E402
    document_units,
    highlight_quote,
    library_rows,
    sorted_flags,
)
from marcopilot.retrieval.filters import SearchFilters  # noqa: E402
from marcopilot.retrieval.retriever import build_retriever  # noqa: E402

SHIP_TYPES = ["bulk_carrier", "product_tanker", "container", "general_cargo", "passenger"]
JURISDICTIONS = ["EU", "US", "IMO", "company"]
FLAG_STYLE = {"error": st.error, "warning": st.warning, "info": st.info}
EXAMPLES = [
    "Πόσο καιρό φυλάσσεται το Bunker Delivery Note;",
    "Does the EU MRV Regulation apply to a 3 000 GT general cargo ship?",
    "How many lifeboats must a cargo ship carry under SOLAS?",
]

st.set_page_config(page_title="Maritime Regulations Copilot", page_icon="⚓", layout="wide")


@st.cache_resource(show_spinner=False)
def get_chunks():
    return load_chunks(load_config().paths.processed_dir)


@st.cache_resource(show_spinner="Loading search models (first time only)...")
def get_retriever():
    return build_retriever(load_config(), get_chunks())


@st.cache_data(show_spinner=False)
def get_noon_samples() -> list[dict]:
    return load_dataset()


@st.cache_resource(show_spinner=False)
def get_vessels():
    return load_vessels()


# --------------------------------------------------------------------------- ask


def sidebar_filters() -> SearchFilters:
    st.sidebar.header("Search filters")
    jurisdictions = st.sidebar.multiselect("Jurisdiction", JURISDICTIONS)
    ship_type = st.sidebar.selectbox("Ship type", ["any", *SHIP_TYPES])
    use_date = st.sidebar.checkbox("Only texts applying by a date")
    as_of = st.sidebar.date_input("As of", value=date.today()) if use_date else None
    return SearchFilters(
        jurisdictions=jurisdictions or None,
        ship_type=None if ship_type == "any" else ship_type,
        as_of=as_of,
    )


def render_answer(result: AnswerResult) -> None:
    chunks = {h.chunk.chunk_id: h.chunk for h in result.sources}
    if result.is_refusal:
        st.info(result.render())
    elif result.status in {"refused", "error"}:
        st.error(result.render())
    for claim in result.claims:
        st.markdown(claim.statement)
        if not (claim.quote_verified and claim.sources_valid):
            st.warning("This claim's quote was not found in the cited passage. Do not rely on it.")
        for chunk_id in claim.chunk_ids:
            chunk = chunks[chunk_id]
            with st.expander(chunk.citation):
                st.caption(f"{chunk.context_header}  |  {chunk.meta.version}")
                passage = highlight_quote(chunk.text, claim.quote).replace("\n", "<br>")
                st.markdown(passage, unsafe_allow_html=True)
    if result.missing and not result.is_refusal:
        st.markdown(f"**Not covered:** {result.missing}")
    if result.metadata_caveats or result.model_caveats:
        with st.container(border=True):
            st.markdown("**Caveats**")
            for caveat in [*result.metadata_caveats, *result.model_caveats]:
                st.markdown(f"- {caveat}")
    config = load_config()
    details = [
        f"status: {result.status}",
        f"{result.latency_s:.1f} s",
        f"${cost_usd(result.usage, config.llm):.3f}",
    ]
    if result.translated_query:
        details.append(f"searched as: {result.translated_query}")
    st.caption("  |  ".join(details))


def answer_question(question: str, filters: SearchFilters) -> AnswerResult | None:
    config = load_config()
    try:
        provider = build_provider(config.llm, load_secrets())
        answerer = Answerer(get_retriever(), provider, config.answering, config.llm)
        return answerer.answer(question, filters=filters)
    except LLMError as exc:
        st.error(str(exc))
    except Exception as exc:  # the UI must show API failures, not a stack trace
        st.error(f"The request failed: {type(exc).__name__}. Check the connection and retry.")
    return None


def ask_tab(filters: SearchFilters) -> None:
    st.caption(
        "Answers come only from the loaded documents. Every claim links to its source passage. "
        "A demonstration, not a substitute for the regulation itself."
    )
    history = st.session_state.setdefault("history", [])
    columns = st.columns(len(EXAMPLES))
    preset = None
    for column, example in zip(columns, EXAMPLES, strict=True):
        if column.button(example, width="stretch"):
            preset = example
    for question, result in history:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            render_answer(result)
    question = st.chat_input("Ask in English or Greek") or preset
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Searching and answering..."):
            result = answer_question(question, filters)
            if result is not None:
                history.append((question, result))
                render_answer(result)


# --------------------------------------------------------------------------- library


def library_tab() -> None:
    chunks = get_chunks()
    rows = library_rows(chunks)
    documents, units_total = len(rows), sum(r["Units"] for r in rows)
    st.caption(f"{documents} documents, {units_total} citable units, {len(chunks)} chunks.")
    st.dataframe(rows, width="stretch", hide_index=True)
    st.subheader("Browse a document")
    document = st.selectbox("Document", [r["Document"] for r in rows])
    units = document_units(chunks, document)
    unit = st.selectbox("Article, section or procedure part", list(units))
    for chunk in units[unit]:
        heading = chunk.location + (f", {chunk.pages}" if chunk.pages else "")
        st.markdown(f"**{heading}**")
        st.text(chunk.text)
        if chunk.amended_by:
            st.caption(f"Amended by: {', '.join(chunk.amended_by)}")


# --------------------------------------------------------------------------- noon reports


def render_flags(flags) -> None:
    if not flags:
        st.success("No inconsistencies found.")
    for flag in sorted_flags(flags):
        reference = f" ({flag.reference})" if flag.reference else ""
        FLAG_STYLE[flag.severity](f"**{flag.rule}**: {flag.message}{reference}")


def noon_tab() -> None:
    st.caption(
        "Turns a noon report into validated JSON. The AI transcribes what the report says and "
        "never corrects it; the checks are plain arithmetic, and a flag is a question for a "
        "person, not a correction."
    )
    samples = get_noon_samples()
    by_id = {row["id"]: row for row in samples}
    labels = {
        row["id"]: f"{row['id']} ({row['style']}) {row['fault'] or 'no fault'}" for row in samples
    }
    chosen = st.selectbox("Synthetic sample", list(labels), format_func=labels.get, index=1)
    row = by_id[chosen]
    text = st.text_area("Noon report", value=row["text"], height=280, key=f"noon_text_{chosen}")
    previous_row = by_id.get(row["previous_id"])
    previous = NoonReport.model_validate(previous_row["truth"]) if previous_row else None
    if previous is None:
        st.caption("First report of its series: ROB, position and time checks need a previous one.")

    config = load_config()
    vessels = get_vessels()
    left, right = st.columns(2)
    if left.button("Check stored values (no AI, free)", width="stretch"):
        report = NoonReport.model_validate(row["truth"])
        flags = check_report(report, previous, find_vessel(report, vessels), config.extraction)
        st.session_state["noon_result"] = (chosen, report, flags, None)
    if right.button("Extract with AI (about $0.02)", type="primary", width="stretch"):
        try:
            provider = build_provider(config.llm, load_secrets())
            with st.spinner("Reading the report..."):
                result = extract_report(text, provider, config, previous, vessels)
            if result.report is None:
                st.error(f"No valid extraction ({result.stop_reason}).")
            else:
                cost = cost_usd(result.usage, config.llm)
                st.session_state["noon_result"] = (chosen, result.report, result.flags, cost)
        except LLMError as exc:
            st.error(str(exc))
        except Exception as exc:  # the UI must show API failures, not a stack trace
            st.error(f"The request failed: {type(exc).__name__}. Check the connection and retry.")

    stored = st.session_state.get("noon_result")
    if stored is not None and stored[0] == chosen:  # never show flags of another report
        _, report, flags, cost = stored
        flags_column, json_column = st.columns(2)
        with flags_column:
            st.subheader("Flags")
            render_flags(flags)
            if cost is not None:
                st.caption(f"Extraction cost: ${cost:.3f}")
        with json_column:
            st.subheader("Structured data")
            st.json(report.model_dump(exclude_none=True))


# --------------------------------------------------------------------------- main


def main() -> None:
    st.title("⚓ Maritime Regulations Copilot")
    if not (load_config().paths.processed_dir / CHUNKS_FILE).exists():
        st.error("No documents loaded. Run `marcopilot fetch` and `marcopilot ingest` first.")
        return
    filters = sidebar_filters()
    ask, library, noon = st.tabs(["Ask", "Document library", "Noon reports"])
    with ask:
        ask_tab(filters)
    with library:
        library_tab()
    with noon:
        noon_tab()


main()
