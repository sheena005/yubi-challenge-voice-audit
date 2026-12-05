from fastapi.testclient import TestClient

from helpers import POLICY
from voiceaudit.api import create_app
from voiceaudit.detectors import Detector
from voiceaudit.llm import ProviderJudge
from voiceaudit.service import AuditService
from voiceaudit.store import Store


def service_and_client():
    service = AuditService(Store(), POLICY, Detector())
    return service, TestClient(create_app(service))


def test_openai_text_response_is_normalized():
    seen = []

    def transport(url, body, headers, timeout):
        seen.append((url, body, headers))
        return {"choices": [{"message": {"content": '{"false_claim":"no"}'}}]}

    judge = ProviderJudge("openai", "secret-key", transport=transport)
    assert judge.judge("No police.", "agent", "", ["false_claim"]) == {"false_claim": "no"}
    assert seen[0][0] == "https://api.openai.com/v1/chat/completions"
    assert seen[0][2]["Authorization"] == "Bearer secret-key"
    assert seen[0][1]["response_format"] == {"type": "json_object"}


def test_openai_tool_calls_are_normalized_for_investigator():
    def transport(url, body, headers, timeout):
        assert body["tool_choice"] == "required"
        return {"choices": [{"message": {"tool_calls": [{"id": "call-1", "type": "function",
                "function": {"name": "submit", "arguments": '{"doubt_id":0,"answer":"no","quote":""}'}}]}}]}

    judge = ProviderJudge("openai", "secret-key", transport=transport)
    body = {"systemInstruction": {"parts": [{"text": "system"}]},
            "contents": [{"role": "user", "parts": [{"text": "check"}]}],
            "tools": [{"functionDeclarations": [{"name": "submit", "parameters": {
                "type": "OBJECT", "properties": {"doubt_id": {"type": "INTEGER"}}}}]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}
    content = judge.generate(body, lambda value: value)
    assert content["parts"][0]["functionCall"]["name"] == "submit"
    assert content["parts"][0]["functionCall"]["id"] == "call-1"
    assert content["parts"][0]["functionCall"]["args"]["doubt_id"] == 0


def test_anthropic_structured_json_uses_tool_schema():
    seen = []

    def transport(url, body, headers, timeout):
        seen.append((url, body, headers))
        return {"content": [{"type": "tool_use", "name": "voiceaudit_return_json",
                             "input": {"false_claim": "no"}}]}

    judge = ProviderJudge("anthropic", "secret-key", transport=transport)
    assert judge.judge("No police.", "agent", "", ["false_claim"]) == {"false_claim": "no"}
    assert seen[0][0] == "https://api.anthropic.com/v1/messages"
    assert seen[0][2]["x-api-key"] == "secret-key"
    assert seen[0][1]["tools"][0]["input_schema"]["properties"]["false_claim"]["enum"] == ["yes", "no", "unsure"]


def test_anthropic_tool_calls_are_normalized_for_investigator():
    def transport(url, body, headers, timeout):
        assert body["tool_choice"] == {"type": "any"}
        return {"content": [{"type": "tool_use", "id": "tool-1", "name": "submit",
                             "input": {"doubt_id": 0, "answer": "no", "quote": ""}}]}

    judge = ProviderJudge("anthropic", "secret-key", transport=transport)
    body = {"contents": [{"role": "user", "parts": [{"text": "check"}]}],
            "tools": [{"functionDeclarations": [{"name": "submit", "parameters": {
                "type": "OBJECT", "properties": {"doubt_id": {"type": "INTEGER"}}}}]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}
    content = judge.generate(body, lambda value: value)
    assert content["parts"][0]["functionCall"]["name"] == "submit"
    assert content["parts"][0]["functionCall"]["id"] == "tool-1"


def test_gemini_provider_uses_gemini_auth_and_response_shape():
    seen = []

    def transport(url, body, headers, timeout):
        seen.append((url, headers))
        return {"candidates": [{"content": {"parts": [{"text": '{"false_claim":"no"}'}]}}]}

    judge = ProviderJudge("gemini", "secret-key", transport=transport)
    assert judge.judge("No police.", "agent", "", ["false_claim"]) == {"false_claim": "no"}
    assert ":generateContent" in seen[0][0]
    assert seen[0][1]["x-goog-api-key"] == "secret-key"


def test_azure_openai_uses_resource_endpoint_and_deployment():
    seen = []

    def transport(url, body, headers, timeout):
        seen.append((url, body, headers))
        return {"choices": [{"message": {"content": '{"false_claim":"no"}'}}]}

    judge = ProviderJudge("azure_openai", "secret-key", endpoint="https://resource.openai.azure.com",
                          deployment="audit-deployment", transport=transport)
    assert judge.judge("No police.", "agent", "", ["false_claim"]) == {"false_claim": "no"}
    assert seen[0][0] == ("https://resource.openai.azure.com/openai/deployments/"
                          "audit-deployment/chat/completions?api-version=2024-10-21")
    assert seen[0][2]["api-key"] == "secret-key"
    assert seen[0][1]["model"] == "audit-deployment"


def test_configure_status_and_remove_provider(monkeypatch):
    service, api = service_and_client()

    class FakeJudge:
        provider = "openai"
        model = "test-model"

        def __init__(self, provider, key, **kwargs):
            assert provider == "openai"
            assert key == "secret-key"

        def judge(self, *args):
            return {"false_claim": "no"}

    monkeypatch.setattr("voiceaudit.api.ProviderJudge", FakeJudge)
    configured = api.post("/api/llm/configure", json={"provider": "openai", "key": "secret-key"})
    assert configured.status_code == 200
    assert configured.json() == {"configured": True, "provider": "openai", "model": "test-model"}
    assert api.get("/api/llm/status").json() == configured.json()
    assert service.detector.judge.provider == "openai"
    assert api.post("/api/llm/remove", json={}).json() == {
        "configured": False, "provider": None, "model": None}
    assert service.detector.judge is None


def test_azure_configuration_requires_resource_settings():
    _, api = service_and_client()
    missing = api.post("/api/llm/configure", json={"provider": "azure_openai", "key": "secret-key"})
    assert missing.status_code == 422
    unsafe_endpoint = api.post("/api/llm/configure", json={"provider": "azure_openai", "key": "secret-key",
                                 "endpoint": "http://resource.openai.azure.com", "deployment": "audit"})
    assert unsafe_endpoint.status_code == 422


def test_dashboard_has_provider_selection_and_never_renders_html():
    service, api = service_and_client()
    page = api.get("/").text
    assert all(value in page for value in ("gemini", "anthropic", "openai", "azure_openai"))
    assert not any(sink in page for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"))