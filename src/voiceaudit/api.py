"""HTTP API and the single-page dashboard."""
import hmac
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, model_validator

from .draft import DraftError, draft_policy
from .llm import GeminiJudge, LLMError, ProviderJudge
from .models import Event
from .service import AuditService

PAGE = Path(__file__).parent / "web" / "index.html"


class Batch(BaseModel):
    events: list[Event] = Field(min_length=1, max_length=1000)


class PolicyText(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class Addition(BaseModel):
    facts: dict[str, dict] = {}
    rules: list[dict] = Field([], max_length=60)


class Label(BaseModel):
    violation: bool


class GeminiKey(BaseModel):
    key: str = Field(min_length=20, max_length=256)


class GeminiStatus(BaseModel):
    configured: bool
    model: str | None = None


class LLMConfig(BaseModel):
    provider: Literal["gemini", "anthropic", "openai", "azure_openai"]
    key: str = Field(min_length=8, max_length=512)
    model: str | None = Field(None, min_length=1, max_length=160)
    endpoint: str | None = Field(None, max_length=300)
    deployment: str | None = Field(None, min_length=1, max_length=160)
    api_version: str = Field("2024-10-21", min_length=1, max_length=40)

    @model_validator(mode="after")
    def azure_settings(self):
        if self.provider != "azure_openai":
            return self
        if not self.endpoint or not self.deployment:
            raise ValueError("Azure OpenAI requires an endpoint and deployment name")
        parsed = urlsplit(self.endpoint)
        host = (parsed.hostname or "").lower()
        if (parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443)
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment
                or not (host.endswith(".openai.azure.com") or host.endswith(".services.ai.azure.com"))):
            raise ValueError("use an Azure OpenAI HTTPS resource endpoint")
        return self


def create_app(service: AuditService) -> FastAPI:
    app = FastAPI(title="voiceaudit")
    token = os.environ.get("VOICEAUDIT_TOKEN")

    @app.exception_handler(RequestValidationError)
    def refused(_, exc: RequestValidationError):
        # never echo the input: it may be impossible to encode, huge, or personal data
        clean = lambda text: str(text).encode("utf-8", "replace").decode()
        return JSONResponse({"detail": [{"loc": [clean(p) for p in e["loc"]], "msg": clean(e["msg"])}
                                        for e in exc.errors()]}, status_code=422)

    def writer(authorization: str = Header("")):
        if token and not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "bad token")

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE)

    @app.post("/api/events", dependencies=[Depends(writer)])
    def ingest(batch: Batch):
        new, results = service.ingest(batch.events)
        return {"accepted": new, "duplicates": len(batch.events) - new,
                "results": [r.to_dict() for r in results]}

    @app.get("/api/calls")
    def calls():
        return [{k: r[k] for k in ("call_id", "verdict", "agent_version")}
                for r in reversed(service.store.latest_results())]

    @app.get("/api/calls/{call_id}")
    def call(call_id: str):
        result = service.view(call_id)
        if result is None:
            raise HTTPException(404, "unknown call")
        return {"events": [e.model_dump(mode="json", exclude_defaults=True) for e in service.store.events(call_id)],
                "result": result}

    @app.post("/api/calls/{call_id}/label", dependencies=[Depends(writer)])
    def label(call_id: str, body: Label):
        if not service.store.events(call_id):
            raise HTTPException(404, "unknown call")
        service.store.set_label(call_id, body.violation)
        return {"ok": True}

    @app.get("/api/summary")
    def summary():
        return service.summary()

    @app.get("/api/policy")
    def policy():
        return service.policy.model_dump(mode="json", exclude_none=True)

    @app.post("/api/policy/draft", dependencies=[Depends(writer)])
    def draft(body: PolicyText):
        """Plain text to proposed rules. Changes nothing: a person has to apply them."""
        if service.detector.judge is None:
            raise HTTPException(503, "connect an LLM provider to draft policy")
        try:
            return draft_policy(body.text, service.base_policy, service.detector.judge)
        except DraftError as exc:
            raise HTTPException(422, str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(502, f"the model did not answer ({exc}); try again") from exc

    @app.post("/api/policy/apply", dependencies=[Depends(writer)])
    def apply(body: Addition):
        try:
            policy = service.apply_addition(body.facts, body.rules)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"rules": len(policy.rules), "added": len(body.rules), "policy_sha": policy.sha}

    @app.get("/api/log/verify")
    def verify():
        intact, entries, head = service.store.verify_chain()
        return {"intact": intact, "entries": entries, "head": head}

    def activate(judge):
        try:
            judge.judge("The agent makes no loan promise.", "agent", "", ["false_claim"])
        except LLMError as exc:
            raise HTTPException(502, f"The provider could not be verified ({exc}); check the key and model settings.") from exc
        service.detector.judge = judge
        if service.investigator is not None:
            service.investigator.judge = judge
            service.detector.settle = False
        else:
            service.detector.settle = True
        return {"configured": True, "provider": getattr(judge, "provider", "gemini"), "model": judge.model}

    def deactivate():
        service.detector.judge = None
        service.detector.settle = True
        return {"configured": False, "provider": None, "model": None}

    @app.post("/api/llm/configure", dependencies=[Depends(writer)])
    def configure_llm(body: LLMConfig):
        try:
            judge = ProviderJudge(body.provider, body.key, model=body.model, endpoint=body.endpoint,
                                  deployment=body.deployment, api_version=body.api_version)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return activate(judge)

    @app.get("/api/llm/status")
    def llm_status():
        judge = service.detector.judge
        return {"configured": judge is not None,
                "provider": getattr(judge, "provider", "gemini") if judge else None,
                "model": judge.model if judge else None}

    @app.post("/api/llm/remove", dependencies=[Depends(writer)])
    def remove_llm():
        return deactivate()

    @app.post("/api/gemini/key", dependencies=[Depends(writer)])
    def set_gemini_key(body: GeminiKey):
        judge = GeminiJudge(body.key)
        return activate(judge)

    @app.get("/api/gemini/status")
    def gemini_status():
        return GeminiStatus(configured=service.detector.judge is not None,
                            model=service.detector.judge.model if service.detector.judge else None)

    @app.post("/api/gemini/remove", dependencies=[Depends(writer)])
    def remove_llm():
        result = deactivate()
        return {"configured": result["configured"], "model": result["model"]}

    return app
