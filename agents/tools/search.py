"""General documents and scheme guidelines through Knowledge Provider."""
import re
from typing import Any, Dict, List, Optional

import httpx
from langfuse import observe
from pydantic_ai import ModelRetry

from helpers import knowledge_provider
from helpers.langfuse_tracing import lf_update_current_observation
from helpers.scheme_qdrant_search import (
    NO_RESULTS_MESSAGE,
    SCHEME_SEARCH_SOURCE,
    _format_page,
    format_search_results,
    format_status_check_offer,
)
from helpers.locations import resolve_place
from helpers.utils import get_logger

logger = get_logger(__name__)

# Langfuse category label for KP scheme searches.
SCHEME_SEARCH_CATEGORY = "knowledge-provider-scheme"


def _scheme_result_from_hit(hit: Dict[str, Any], score: float) -> Optional[Dict[str, Any]]:
    """Map one KP scheme hit to the format expected by format_search_results."""
    if not isinstance(hit, dict):
        return None
    text = str(hit.get("text") or "").strip()
    if not text:
        return None
    return {
        "score": score,
        "scheme_code": str(hit.get("scheme_code") or hit.get("code") or "").strip().lower(),
        "scheme_name": str(hit.get("scheme_name") or hit.get("name_en") or hit.get("name") or "").strip(),
        "text": text,
        "doc_id": str(hit.get("doc_id") or "").strip(),
        "chunk_id": str(hit.get("chunk_id") or hit.get("_id") or "").strip(),
        # KP's section_type (eligibility, exclusion, application, support, other) is the old network "section".
        "section": str(hit.get("section_type") or "").strip().lower() or "other",
        # KP's origin is the intake channel, not a citation; format_search_results falls back to its label.
        "source": "",
        "doc_title": str(hit.get("title_en") or hit.get("name_en") or hit.get("name") or hit.get("filename") or "").strip(),
        "page": _format_page(hit.get("page_start"), hit.get("page_end")),
    }


def _parse_scheme_search_response(data: Dict[str, Any]) -> tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Parse the KP /search response (scheme profile) into (chunk results, search context)."""
    if not isinstance(data, dict):
        return [], {}
    results = []
    for hit in data.get("hits") or []:
        parsed = _scheme_result_from_hit(hit, knowledge_provider.hit_score(hit, data) if isinstance(hit, dict) else 0.0)
        if parsed:
            results.append(parsed)
    return results, knowledge_provider.context_strings(data.get("scheme_search"))


async def _fetch_documents(payload: dict, tool: str, category: str) -> tuple[dict, str]:
    lf_update_current_observation(input=payload, metadata={"tool": tool, "category": category})
    if not knowledge_provider.search_url():
        logger.error("KNOWLEDGE_PROVIDER_URL is not set")
        return {}, "Document search service is not configured. Please try again later."

    try:
        return await knowledge_provider.search(payload), ""
    except (knowledge_provider.KnowledgeProviderError, httpx.HTTPError) as exc:
        logger.warning("Knowledge Provider document search failed: %s", exc)
        lf_update_current_observation(metadata={"tool": tool, "error_type": type(exc).__name__})
        return {}, "Document search service is unavailable. Please try again later."


def _search_payload(query: str, top_k: int) -> dict:
    query = query.strip()
    if not query:
        raise ModelRetry("Provide a non-empty document search query.")
    return {"query": query, "top_k": min(max(top_k, 1), 50)}


@observe(name="tool:search_documents", as_type="tool")
async def search_documents(
    query: str, top_k: int = 10, state: Optional[str] = None, list_only: bool = False,
) -> str:
    """Search agricultural manuals, guides and general documents.

    Args:
        query: A short English search question naming the document or subject.
        top_k: Maximum passage count, from 1 to 50.
        state: Optional Indian state the farmer named or lives in, e.g. "Karnataka". It only ranks that
            state's documents higher; other documents are still returned. Leave empty when no state is known.
        list_only: Set true together with `state` when the farmer asks which documents or guides exist for
            that state. Returns the title of every document recorded for the state, one per document, and
            nothing else. Do not use it for questions about the content of one document.
    """
    place = resolve_place(state, allow_short=False) if state else None
    if list_only:
        return await _list_state_items(query, place, DOCUMENT_LIST)
    payload = _with_preferred_area(_search_payload(query, top_k), place)
    data, error = await _fetch_documents(payload, "documents.search", "knowledge-provider")
    if error:
        return error
    hits = [
        hit for hit in data.get("hits") or []
        if isinstance(hit, dict) and hit.get("text")
        and (hit.get("document_kind") or hit.get("type")) != "video"
    ]
    lf_update_current_observation(metadata={"tool": "documents.search", "hit_count": len(hits)})
    return _format_documents(hits)


@observe(name="tool:search_schemes", as_type="tool")
async def search_schemes(
    query: str, top_k: int = 10, scheme_code: Optional[str] = None, state: Optional[str] = None,
    list_only: bool = False,
) -> str:
    """Search national scheme guidelines, including eligibility, benefits and applications.

    Args:
        query: A short English search question containing the scheme name or acronym.
        top_k: Maximum passage count, from 1 to 50.
        scheme_code: Optional exact code when the scheme catalog code is known.
        state: Optional Indian state the farmer named or lives in, e.g. "Karnataka". It only ranks that
            state's schemes higher; national schemes are still returned. Leave empty when no state is known.
        list_only: Set true together with `state` when the farmer asks which schemes exist in that state
            ("all schemes in Karnataka"). Returns the name of every scheme recorded for the state, one per
            scheme, and nothing else. Do not use it for questions about one scheme.
    """
    place = resolve_place(state, allow_short=False) if state else None
    if list_only:
        return await _list_state_items(query, place, SCHEME_LIST)
    payload = _with_preferred_area({**_search_payload(query, top_k), "document_kind": "scheme"}, place)
    scheme_code = (scheme_code or "").strip().lower()
    if scheme_code:
        payload["document_code"] = scheme_code
    data, error = await _fetch_documents(payload, "scheme.search", SCHEME_SEARCH_CATEGORY)
    if error:
        return error
    return _format_schemes(data, payload["query"], scheme_code)


# Most documents one state list can name, and how many passages KP may scan to find them.
STATE_LIST_LIMIT = 50
STATE_LIST_CANDIDATES = 200

# Area codes are sent as LGD, the scheme the documents are tagged with in KP.
AREA_CODE_SCHEME = "lgd"


class _ListKind:
    """What a state list names: the KP document kind and the words around it."""

    def __init__(self, document_kind: str, tool: str, category: str, heading: str, empty: str, fallback: str,
                 source: str = ""):
        self.document_kind, self.tool, self.category = document_kind, tool, category
        self.heading, self.empty, self.fallback, self.source = heading, empty, fallback, source


SCHEME_LIST = _ListKind(
    "scheme", "scheme.list_by_state", SCHEME_SEARCH_CATEGORY, "Schemes recorded for",
    "No scheme documents are recorded for", "offer to explain a central scheme such as PM-KISAN, PMFBY or KCC",
    source=SCHEME_SEARCH_SOURCE,
)
DOCUMENT_LIST = _ListKind(
    "document", "documents.list_by_state", "knowledge-provider", "Documents recorded for",
    "No documents are recorded for", "offer to search the general documents without the state",
    source=SCHEME_SEARCH_SOURCE,
)


def _with_preferred_area(payload: dict, place) -> dict:
    """Add the soft state boost when the state is known; otherwise the payload is unchanged."""
    if place and place.state_code is not None:
        payload["preferred_area"] = {"codeScheme": AREA_CODE_SCHEME, "areaCode": str(place.state_code)}
    return payload


def _state_list_payload(query: str, state_code: int, document_kind: str) -> dict:
    """KP body for the items recorded for one state: one passage per document, area is a hard filter."""
    return {
        **_search_payload(query, STATE_LIST_LIMIT),
        "document_kind": document_kind,
        "candidate_cap": STATE_LIST_CANDIDATES,
        "max_chunks_per_doc": 1,
        "metadata_filters": {"area": {"codeScheme": AREA_CODE_SCHEME, "areaCode": str(state_code)}},
    }


def _without_state(name: str, state_name: str) -> str:
    """Drop a state tag the list heading already says: "Scheme 2026-27 (Karnataka)" -> "Scheme 2026-27".

    Only a bracketed state, or a bare state at the very end, is removed. A state inside the real name
    ("Mukhyamantri Raitha Chaitanya - Karnataka AgriTech Mission") is kept."""
    state = re.escape(state_name)
    cleaned = re.sub(rf"\s*\(\s*{state}\s*\)", "", name, flags=re.IGNORECASE)
    cleaned = re.sub(rf"\s+{state}\s*$", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip() or name


def _item_names(data: dict, state_name: str = "") -> List[str]:
    names: Dict[str, None] = {}
    for hit in data.get("hits") or []:
        if not isinstance(hit, dict):
            continue
        name = str(hit.get("scheme_name") or hit.get("name_en") or hit.get("name") or "").strip()
        if name and state_name:
            name = _without_state(name, state_name)
        if name:
            names.setdefault(name, None)
    return list(names)


async def _list_state_items(query: str, place, kind: _ListKind) -> str:
    if place is None or place.state_code is None:
        return "I could not match that to a state, so no state list was made. Ask the farmer which state."
    payload = _state_list_payload(query, place.state_code, kind.document_kind)
    data, error = await _fetch_documents(payload, kind.tool, kind.category)
    if error:
        return error
    names = _item_names(data, place.state_name)
    lf_update_current_observation(metadata={"tool": kind.tool, "state": place.state_name, "item_count": len(names)})
    if not names:
        return f"{kind.empty} {place.state_name}. Say so, then {kind.fallback}."
    lines = "\n".join(f"- {name}" for name in names)
    source = (
        f"**Source: {kind.source}**\n\n" if kind.source else ""
    )
    cite = (
        f"Cite exactly \"Source: {kind.source}\" as the source line. " if kind.source else ""
    )
    return (
        f"{source}{kind.heading} {place.state_name} ({len(names)}):\n{lines}\n\n"
        "List these names to the farmer, one per line, and add none. "
        f"{cite}Never name a tool as the source. Offer to explain any one of them."
    )


def _format_schemes(data: dict, query: str, scheme_code: str) -> str:
    results, search_ctx = _parse_scheme_search_response(data)
    resolved_code = scheme_code or search_ctx.get("resolved_scheme_code", "").lower()
    if resolved_code:
        results = [hit for hit in results if hit["scheme_code"] == resolved_code]
    status = search_ctx.get("status", "").lower()
    if status and status != "success":
        results = []

    lf_update_current_observation(metadata={
        "tool": "scheme.search",
        "network_status": status or None,
        "hit_count": len(results),
        "doc_ids": list(dict.fromkeys(r["doc_id"] for r in results if r["doc_id"])),
        "chunk_ids": [r["chunk_id"] for r in results if r["chunk_id"]],
        "chunks": [
            {key: result[key] for key in ("doc_id", "chunk_id", "scheme_code", "section", "score", "source")}
            for result in results
        ],
    })
    if not results:
        message = search_ctx.get("message") if status == "scheme_unavailable" else None
        return message or NO_RESULTS_MESSAGE
    formatted = format_search_results(results, query)
    if resolved_code:
        formatted += format_status_check_offer(resolved_code)
    return formatted


def _format_documents(hits: List[Dict[str, Any]]) -> str:
    if not hits:
        return "No relevant documents found for this query."
    blocks = []
    for hit in hits:
        title = str(hit.get("title_en") or hit.get("name_en") or hit.get("name") or hit.get("filename") or "Document")
        section = hit.get("section")
        page = _format_page(hit.get("page_start"), hit.get("page_end"))
        reference = " | ".join(str(part) for part in (title, section, f"p. {page}" if page else "") if part)
        blocks.append(f"**Source: {reference}**\n\n{hit['text']}")
    return "\n\n----\n\n".join(blocks)
