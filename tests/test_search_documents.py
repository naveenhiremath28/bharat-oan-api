"""The document tool uses KP for separate search tools and cites only usable hits."""
import asyncio
import json

import httpx
import pytest

from agents.skill_catalog import get_catalog
from agents.skill_policy import SkillState
from tests.test_pmkisan_installment_release import search  # noqa: F401
from tests.test_production_reconciliation import load_module  # noqa: F401


@pytest.fixture
def call(search, monkeypatch):
    real_client = httpx.AsyncClient

    async def run(query, data, *, tool="search_documents", **args):
        requests = []

        def respond(request):
            requests.append(request)
            if isinstance(data, httpx.Response):
                return data
            return httpx.Response(200, json=data)

        monkeypatch.setattr(search.httpx, "AsyncClient", lambda: real_client(transport=httpx.MockTransport(respond)))
        result = await getattr(search, tool)(query, **args)
        assert len(requests) == 1
        request = requests[0]
        assert str(request.url) == "https://example.test/search"
        assert request.headers["Authorization"] == "Bearer tok"
        return result, json.loads(request.content)

    return lambda *args, **kwargs: asyncio.run(run(*args, **kwargs))


def test_general_search_keeps_document_citations_and_omits_videos(call):
    result, body = call("cooperative registration", {"hits": [
        {"name": "Cooperative handbook", "text": "Register with the state.", "section": "Registration",
         "page_start": 6, "page_end": 6},
        {"name": "Video title", "type": "video", "text": "Video result"},
    ]})
    assert body == {"query": "cooperative registration", "top_k": 10}
    assert "Source: Cooperative handbook | Registration | p. 6" in result
    assert "Register with the state." in result
    assert "Video" not in result


def test_scheme_search_keeps_confirmed_code_and_status_offer(call):
    result, body = call("PM Kisan eligibility", {
        "scheme_search": {"status": "success", "resolved_scheme_code": "pk"},
        "hits": [
            {"scheme_code": "pk", "name": "PM Kisan", "text": "Eligibility details", "page_start": 2},
            {"scheme_code": "kcc", "name": "Kisan Credit Card", "text": "Unrelated scheme"},
        ],
    }, tool="search_schemes", scheme_code=" PK ", top_k=75)
    assert body == {
        "query": "PM Kisan eligibility", "document_kind": "scheme", "document_code": "pk", "top_k": 50,
    }
    assert "Eligibility details" in result and "PM-KISAN beneficiary" in result
    assert "Unrelated scheme" not in result


def test_scheme_search_discards_unrelated_hits(call):
    result, body = call("eNAM registration", {
        "scheme_search": {"status": "success", "resolved_scheme_code": "enam"},
        "hits": [{"scheme_code": "pk", "scheme_name": "PM Kisan", "text": "Other scheme details"}],
    }, tool="search_schemes")
    assert body == {"query": "eNAM registration", "document_kind": "scheme", "top_k": 10}
    assert "No scheme information found" in result
    assert "PM Kisan" not in result
    assert "Status check available" not in result


def test_a_transport_failure_is_distinct_from_no_matches(call):
    empty, _ = call("scheme", {"hits": []})
    failed, _ = call("scheme", httpx.Response(503))
    assert "No relevant documents found" in empty
    assert "service is unavailable" in failed


@pytest.mark.parametrize("language", get_catalog().manifest.agents["chat"].languages)
def test_active_scheme_and_advisory_workflows_advertise_only_current_tools(language):
    catalog = get_catalog()
    scheme = catalog.render_skill("schemes.information", language, {})
    assert 'search_schemes(query="PM Kisan registration process")' in scheme
    assert "`search_documents` for requests for agricultural manuals" in scheme
    assert "`call_bihar_vistaar_network`" in scheme
    assert "video_url" not in scheme and "returns related videos" not in scheme
    visible = SkillState(enabled_skills=["schemes.information", "crop.advice"]).allowed_tools
    assert visible == {
        "search_documents", "search_schemes", "search_advisory", "call_amul_vistaar_network",
        "call_maha_vistaar_network", "call_bihar_vistaar_network",
    }
    for skill in ("schemes.information", "crop.advice"):
        prompt = catalog.render_skill(skill, language, {})
        assert not any(name in prompt for name in ("search_pests_diseases", "search_video"))


def test_scheme_search_with_state_sends_preferred_area(call):
    _, body = call("farm pond subsidy", {"hits": []}, tool="search_schemes", state="Karnataka")
    assert body == {
        "query": "farm pond subsidy", "document_kind": "scheme", "top_k": 10,
        "preferred_area": {"codeScheme": "lgd", "areaCode": "29"},
    }


def test_scheme_search_without_or_with_unknown_state_sends_no_area(call):
    for state in (None, "", "Atlantis"):
        _, body = call("PM Kisan eligibility", {"hits": []}, tool="search_schemes", state=state)
        assert "preferred_area" not in body


def test_state_list_sends_hard_area_filter_one_chunk_per_document_and_lists_names_once(call):
    result, body = call("state agriculture schemes", {"hits": [
        {"scheme_name": "Krishi Bhagya Scheme", "text": "a"},
        {"scheme_name": "Krishi Bhagya Scheme", "text": "b"},
        {"name": "Seed Distribution", "text": "c"},
    ]}, tool="search_schemes", state="Karnataka", list_only=True)
    assert body["metadata_filters"] == {"area": {"codeScheme": "lgd", "areaCode": "29"}}
    assert body["max_chunks_per_doc"] == 1 and body["document_kind"] == "scheme" and "preferred_area" not in body
    assert result.count("- Krishi Bhagya Scheme") == 1 and "- Seed Distribution" in result
    assert "(2)" in result
    assert result.startswith("**Source: Government Scheme Information**")
    assert "Never name a tool as the source" in result


def test_state_list_with_no_documents_says_so(call):
    result, _ = call("state agriculture schemes", {"hits": []}, tool="search_schemes", state="Karnataka", list_only=True)
    assert "No scheme documents are recorded for Karnataka" in result


def test_state_list_without_a_known_state_makes_no_request(search):
    result = asyncio.run(search.search_schemes("state agriculture schemes", state="Atlantis", list_only=True))
    assert "could not match" in result


def test_document_search_with_state_sends_preferred_area_and_no_kind(call):
    _, body = call("seed treatment guide", {"hits": []}, state="Karnataka")
    assert body == {"query": "seed treatment guide", "top_k": 10, "preferred_area": {"codeScheme": "lgd", "areaCode": "29"}}


def test_document_search_without_state_is_unchanged(call):
    _, body = call("seed treatment guide", {"hits": []}, state=None)
    assert body == {"query": "seed treatment guide", "top_k": 10}


def test_document_state_list_filters_by_area_and_names_each_document_once(call):
    result, body = call("state documents", {"hits": [
        {"name": "Ragi package of practices", "text": "a"}, {"name": "Ragi package of practices", "text": "b"},
        {"name": "Coffee handbook", "text": "c"},
    ]}, list_only=True, state="Karnataka")
    assert body["document_kind"] == "document" and body["max_chunks_per_doc"] == 1
    assert body["metadata_filters"] == {"area": {"codeScheme": "lgd", "areaCode": "29"}}
    assert "Documents recorded for Karnataka (2):" in result and result.count("- Ragi package of practices") == 1
    assert result.startswith("**Source: Government Scheme Information**")
    assert "Never name a tool as the source" in result


def test_document_state_list_empty_and_unknown_state(call, search):
    result, _ = call("state documents", {"hits": []}, list_only=True, state="Karnataka")
    assert "No documents are recorded for Karnataka" in result
    assert "could not match" in asyncio.run(search.search_documents("x", state="Atlantis", list_only=True))


def test_state_list_drops_the_state_tag_the_heading_already_says(call):
    result, _ = call("state agriculture schemes", {"hits": [
        {"scheme_name": "Krishi Bhagya Scheme 2026-27 (Karnataka)", "text": "a"},
        {"scheme_name": "Seed Distribution 2026-27(Karnataka)", "text": "b"},
        {"scheme_name": "Soil Health Mission 2026-27 ( Karnataka)", "text": "c"},
        {"scheme_name": "Digital Crop Survey (2026-27) Karnataka", "text": "d"},
        {"scheme_name": "Mukhyamantri Raitha Chaitanya - Karnataka AgriTech Mission 2026-27 (Karnataka)", "text": "e"},
        {"scheme_name": "Micro Irrigation Programme 2026-27", "text": "f"},
    ]}, tool="search_schemes", state="Karnataka", list_only=True)
    lines = [line for line in result.splitlines() if line.startswith("- ")]
    assert lines == [
        "- Krishi Bhagya Scheme 2026-27",
        "- Seed Distribution 2026-27",
        "- Soil Health Mission 2026-27",
        "- Digital Crop Survey (2026-27)",
        "- Mukhyamantri Raitha Chaitanya - Karnataka AgriTech Mission 2026-27",
        "- Micro Irrigation Programme 2026-27",
    ]
