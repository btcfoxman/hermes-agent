from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator
from ai_marketing_api.operator_style import PERSONAL_ANALYSIS_GENRE, PUBLIC_TUTORIAL_ATTRIBUTION_RE, PUBLIC_TUTORIAL_GENRE, StyleReference, style_context
from ai_marketing_api.operator_surface_selection import PreparationEvidenceSelection, public_source_key


SCHEMA_VERSION = "operator.proposal.v1"
CONTENT_SCHEMA_VERSION = "operator.content.v1"
INDUSTRY_FACT_SELECTION_VERSION = "operator.industry_fact_selection.v1"
INDUSTRY_CONTEXT_FACT_SELECTION_VERSION = "operator.industry_fact_selection.v2"
INDUSTRY_FACT_SELECTION_FIELD = "_industry_fact_selection"
PROFILE_ROOT = Path(__file__).resolve().parent / "profiles"
PREFERENCE_CHANNEL_CONTENT_TYPES = {
    "wechat_moments": "post",
    "wechat_mp": "article",
    "wechat_channels": "video",
    "douyin": "short_video",
    "kuaishou": "short_video",
    "xiaohongshu": "graphic",
    "toutiao": "article",
    "weitoutiao": "weitoutiao",
}


class OperatorRole(str, Enum):
    COMMERCIAL = "commercial"
    INDUSTRY = "industry"
    PERSONAL_IP = "personal_ip"


class KnowledgeSpace(str, Enum):
    COMPANY_PUBLIC = "company_public"
    COMPANY_INTERNAL = "company_internal"
    INDUSTRY = "industry"
    PERSONAL_APPROVED = "personal_approved"
    PERSONAL_PRIVATE = "personal_private"
    CUSTOMER_SERVICE = "customer_service"


class OperatorAction(str, Enum):
    PROPOSE = "propose"
    REVISE = "revise"


class OutputStatus(str, Enum):
    PROPOSAL = "proposal"
    NEEDS_INPUT = "needs_input"
    EVIDENCE_INSUFFICIENT = "evidence_insufficient"


class ClaimKind(str, Enum):
    FACT = "fact"
    OPINION = "opinion"
    IDENTITY = "identity"
    EXPERIENCE = "experience"


class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    OPINION = "opinion"
    NEEDS_EVIDENCE = "needs_evidence"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)


class AuthorizedContext(StrictModel):
    """One record authorized and materialized by ai-orchestration.

    The runtime has no database or cache client.  The explicit role grant and
    lifecycle fields make the caller's authorization decision auditable and
    allow this edge service to fail closed if a record crosses a role boundary.
    """

    record_id: str = Field(min_length=1, max_length=160)
    space: KnowledgeSpace
    record_type: str = Field(min_length=1, max_length=80)
    title: str = Field(default="", max_length=300)
    content: str = Field(default="", max_length=20_000)
    structured_data: Dict[str, Any] = Field(default_factory=dict)
    status: Literal["approved"] = "approved"
    authorized_roles: List[OperatorRole] = Field(min_length=1)
    valid_from: Optional[datetime] = None
    valid_until: Optional[datetime] = None
    source_uri: Optional[str] = Field(default=None, max_length=2_000)
    source_tier: Literal["official", "primary", "trusted", "secondary", "unknown"] = "unknown"


class ApprovedPreference(StrictModel):
    """One owner-approved, versioned expression preference.

    Preferences may influence structure or tone only. They are never evidence
    and cannot authorize a factual, pricing, identity, or experience claim.
    """

    preference_version_id: str = Field(min_length=1, max_length=160)
    role_id: OperatorRole
    preference_key: str = Field(min_length=1, max_length=120)
    platform: str = Field(default="", max_length=80)
    account_id: str = Field(default="", max_length=160)
    content_type: str = Field(default="", max_length=80)
    title: str = Field(default="", max_length=300)
    guidance: str = Field(min_length=1, max_length=2_000)
    status: Literal["approved"] = "approved"
    version: int = Field(ge=1)


def _reporting_source_key(value: str) -> tuple[str, str, str, str]:
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
            or parsed.fragment):
        raise ValueError("reporting_context_source_invalid")
    return parsed.scheme, parsed.netloc.lower(), parsed.path.rstrip("/"), parsed.query


class ReportingContextFact(StrictModel):
    record_id: str = Field(min_length=1, max_length=160)
    record_version: int = Field(ge=1, strict=True)
    body_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    role: Literal["report_attribution"]


class ReportingContext(StrictModel):
    """A caller-validated annotation of existing facts, never another fact grant."""
    schema_version: Literal["operator.reporting_context.v1"]
    annotation_id: str = Field(min_length=1, max_length=160)
    annotation_version: int = Field(ge=1, strict=True)
    annotation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_uri: str = Field(min_length=1, max_length=2000)
    source_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    facts: List[ReportingContextFact] = Field(min_length=1, max_length=4)

    @field_validator("source_uri")
    @classmethod
    def valid_source(cls, value):
        _reporting_source_key(value)
        return value

    @model_validator(mode="after")
    def valid_binding(self):
        if len({fact.record_id for fact in self.facts}) != len(self.facts):
            raise ValueError("reporting_context_duplicate_fact")
        body = self.model_dump(mode="json", exclude={"annotation_sha256"})
        raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if hashlib.sha256(raw.encode("utf-8")).hexdigest() != self.annotation_sha256:
            raise ValueError("reporting_context_annotation_changed")
        return self


class OperatorProposeRequest(StrictModel):
    objective: str = Field(min_length=1, max_length=2_000)
    topic: str = Field(default="", max_length=2_000)
    audience: str = Field(default="", max_length=500)
    channels: List[str] = Field(default_factory=list, max_length=20)
    constraints: List[str] = Field(default_factory=list, max_length=30)
    authorized_context: List[AuthorizedContext] = Field(default_factory=list, max_length=100)
    approved_preferences: List[ApprovedPreference] = Field(default_factory=list, max_length=100)
    as_of: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    decision_thread_id: Optional[str] = Field(default=None, max_length=160)
    genre: str = Field(default="", max_length=80, pattern=r"^[a-z0-9_\-]*$")
    style_references: List[StyleReference] = Field(default_factory=list, max_length=12)
    reporting_context: Optional[ReportingContext] = None
    preparation_evidence_selection: Optional[PreparationEvidenceSelection] = None

    @model_serializer(mode="wrap")
    def serialize_reporting_context(self, handler):
        data = handler(self)
        if self.reporting_context is None:
            data.pop("reporting_context", None)
        if self.preparation_evidence_selection is None:
            data.pop("preparation_evidence_selection", None)
        elif self.preparation_evidence_selection.source_bindings is None:
            data["preparation_evidence_selection"].pop("source_bindings", None)
        return data


class ProposalOutline(StrictModel):
    title: str = Field(min_length=1, max_length=300)
    angle: str = Field(min_length=1, max_length=2_000)
    audience_value: str = Field(min_length=1, max_length=2_000)
    key_points: List[str] = Field(default_factory=list, max_length=12)
    suggested_formats: List[str] = Field(default_factory=list, max_length=12)
    cta: Optional[str] = Field(default=None, max_length=1_000)
    first_person: bool = False


class OperatorClaim(StrictModel):
    text: str = Field(min_length=1, max_length=4_000)
    kind: ClaimKind
    evidence_ids: List[str] = Field(default_factory=list, max_length=20)
    verification_status: VerificationStatus


class OperatorQuestion(StrictModel):
    question: str = Field(min_length=1, max_length=1_000)
    reason: str = Field(min_length=1, max_length=1_000)
    blocking: bool = True


class OperatorRisk(StrictModel):
    code: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=1_000)
    blocking: bool = False


class OperatorOutput(StrictModel):
    schema_version: Literal[SCHEMA_VERSION] = SCHEMA_VERSION
    role_id: OperatorRole
    action: OperatorAction
    status: OutputStatus
    profile_version: str = Field(min_length=1, max_length=40)
    system_prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    proposal: Optional[ProposalOutline] = None
    claims: List[OperatorClaim] = Field(default_factory=list, max_length=50)
    evidence_refs: List[str] = Field(default_factory=list, max_length=100)
    questions: List[OperatorQuestion] = Field(default_factory=list, max_length=20)
    risk_flags: List[OperatorRisk] = Field(default_factory=list, max_length=30)
    requires_human_review: bool = True
    model: str = Field(default="fallback", max_length=200)
    generation_trace: Optional[Dict[str, Any]] = None


class OperatorReviseRequest(OperatorProposeRequest):
    change_request: str = Field(min_length=1, max_length=4_000)
    previous: OperatorOutput


class ContextAuthorizationError(ValueError):
    def __init__(self, code: str, record_id: str, message: str):
        super().__init__(message)
        self.code = code
        self.record_id = record_id


def reporting_context_records(role, request, contexts):
    """Resolve complete approved attribution facts; do not infer one from dates or titles.

    The caller checks live record versions. This stateless edge rechecks the
    content/source hashes and explicit authorization supplied in this request.
    """
    binding = request.reporting_context
    if binding is None:
        return []
    if _enum_value(role) != "industry" or request.genre != "industry_analysis":
        raise ContextAuthorizationError("reporting_context_scope_denied", "reporting_context",
            "Reporting context is limited to industry analysis.")
    by_id = {context.record_id: context for context in contexts}
    result = []
    for fact in binding.facts:
        context = by_id.get(fact.record_id)
        document = context.structured_data.get("source_document", {}) if context else {}
        source_text = document.get("source_text") if isinstance(document, dict) else None
        valid = bool(context and _enum_value(context.space) == "industry"
            and context.record_type == "source_fact" and context.status == "approved"
            and context.source_tier in {"official", "primary"}
            and context.structured_data.get("publishable") is not False
            and context.structured_data.get("e2e_only") is not True
            and 1 <= len(context.content) <= 4000
            and hashlib.sha256(context.content.encode("utf-8")).hexdigest() == fact.body_sha256
            and isinstance(source_text, str) and source_text
            and document.get("source_text_hash") == binding.source_text_sha256
            and hashlib.sha256(source_text.encode("utf-8")).hexdigest() == binding.source_text_sha256)
        try:
            valid = valid and _reporting_source_key(context.source_uri or "") == _reporting_source_key(binding.source_uri)
            if valid and document.get("url"):
                valid = _reporting_source_key(document["url"]) == _reporting_source_key(binding.source_uri)
        except (ValueError, TypeError, AttributeError):
            valid = False
        if not valid:
            raise ContextAuthorizationError("reporting_context_fact_unavailable", fact.record_id,
                "The attribution dependency must bind this exact approved same-source public fact.")
        result.append(context)
    return result


def preparation_evidence_records(role, request, contexts, *, action=None):
    """Keep whole selected facts; this input conveys no approval or new facts.

    Main checks current record versions and the frozen planner catalog before
    this authenticated request. Verify each public fact against its complete
    source bytes and, for multi-document proposals, its exact caller binding.
    """
    binding = request.preparation_evidence_selection
    if binding is None:
        return []
    if (_enum_value(role) != "industry" or request.genre != "industry_analysis"
            or (action is not None and _enum_value(action) != "propose")):
        raise ContextAuthorizationError("preparation_evidence_scope_denied", "preparation_evidence_selection",
            "Planner evidence selection is limited to a fresh industry analysis proposal.")
    by_id = {context.record_id: context for context in contexts}
    records, source_bindings = [], set()
    for identity in binding.required_evidence_ids:
        context = by_id.get(identity)
        document = context.structured_data.get("source_document", {}) if context else {}
        source_text = document.get("source_text") if isinstance(document, dict) else None
        source_hash = document.get("source_text_hash") if isinstance(document, dict) else None
        valid = bool(context and _enum_value(context.space) == "industry"
            and context.record_type == "source_fact" and context.status == "approved"
            and context.source_tier in {"official", "primary"}
            and context.structured_data.get("publishable") is not False
            and context.structured_data.get("e2e_only") is not True
            and context.content.strip() and 1 <= len(context.content) <= 4000
            and isinstance(source_text, str) and 80 <= len(source_text) <= 24000
            and isinstance(source_hash, str)
            and hashlib.sha256(source_text.encode("utf-8")).hexdigest() == source_hash)
        try:
            source_key = public_source_key(context.source_uri or "") if context else None
            valid = valid and source_key == public_source_key(document.get("url") or "")
            if valid and binding.source_bindings is not None:
                source_binding = binding.source_bindings[identity]
                valid = (source_key == public_source_key(source_binding.source_uri)
                         and source_hash == source_binding.source_text_sha256)
            if valid and request.reporting_context is not None:
                reporting_source = public_source_key(request.reporting_context.source_uri)
                if binding.source_bindings is None or source_key == reporting_source:
                    valid = (source_key == reporting_source
                             and source_hash == request.reporting_context.source_text_sha256)
        except (ValueError, TypeError, AttributeError):
            valid = False
        if not valid:
            raise ContextAuthorizationError("preparation_evidence_fact_unavailable", identity,
                "The selected evidence must be a complete approved atomic public fact from its bound source.")
        source_bindings.add((source_key, source_hash))
        records.append(context)
    if binding.source_bindings is None and len(source_bindings) != 1:
        raise ContextAuthorizationError("preparation_evidence_source_changed", "preparation_evidence_selection",
            "Selected facts must bind the same original source document.")
    return records


@dataclass(frozen=True)
class OperatorProfile:
    role_id: OperatorRole
    profile_id: str
    version: str
    soul_bytes: bytes
    system_prompt: str
    prompt_sha256: str
    allowed_actions: frozenset[str]
    allowed_spaces: frozenset[str]
    allowed_record_types: Dict[str, frozenset[str]]
    allowed_tools: tuple[str, ...]
    denied_capabilities: tuple[str, ...]


def _enum_value(value: Any) -> str:
    return str(value.value if isinstance(value, Enum) else value)


def _model_dump(model: BaseModel) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json")
    return json.loads(model.json())


def _load_profile(profile_dir: Path) -> OperatorProfile:
    soul_path = profile_dir / "SOUL.md"
    permission_path = profile_dir / "operator.json"
    distribution_path = profile_dir / "distribution.yaml"
    config_path = profile_dir / "config.yaml"
    missing = [
        str(path.name)
        for path in (soul_path, permission_path, distribution_path, config_path)
        if not path.is_file()
    ]
    if missing:
        raise RuntimeError(f"operator profile {profile_dir.name!r} is incomplete: {', '.join(missing)}")

    soul_bytes = soul_path.read_bytes()
    try:
        system_prompt = soul_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"operator profile {profile_dir.name!r} SOUL.md must be UTF-8") from exc
    if not system_prompt.strip():
        raise RuntimeError(f"operator profile {profile_dir.name!r} has an empty SOUL.md")

    raw = json.loads(permission_path.read_text(encoding="utf-8"))
    role_id = OperatorRole(str(raw["role_id"]))
    if profile_dir.name != role_id.value:
        raise RuntimeError(
            f"operator profile directory {profile_dir.name!r} does not match role {role_id.value!r}"
        )
    allowed_record_types = {
        str(space): frozenset(str(record_type) for record_type in record_types)
        for space, record_types in dict(raw.get("allowed_record_types") or {}).items()
    }
    allowed_spaces = frozenset(str(value) for value in raw.get("allowed_knowledge_spaces") or [])
    if not allowed_spaces or set(allowed_record_types) != set(allowed_spaces):
        raise RuntimeError(
            f"operator profile {role_id.value!r} must declare record types for every allowed space"
        )
    known_spaces = {space.value for space in KnowledgeSpace}
    if not allowed_spaces.issubset(known_spaces) or any(not values for values in allowed_record_types.values()):
        raise RuntimeError(f"operator profile {role_id.value!r} has an invalid knowledge permission")
    profile_id = str(raw["profile_id"])
    version = str(raw["version"])
    allowed_actions = frozenset(str(value) for value in raw.get("allowed_actions") or [])
    denied_capabilities = tuple(str(value) for value in raw.get("denied_capabilities") or [])
    if profile_id != role_id.value or not version:
        raise RuntimeError(f"operator profile {role_id.value!r} has invalid identity metadata")
    expected_actions = {
        OperatorAction.PROPOSE.value,
        OperatorAction.REVISE.value,
        "compose",
    }
    if allowed_actions != expected_actions:
        raise RuntimeError(
            f"operator profile {role_id.value!r} must support propose, revise, and compose only"
        )
    required_denials = {
        "direct_database",
        "direct_cache",
        "filesystem_knowledge",
        "cross_profile_memory",
        "publish",
        "approve",
    }
    if not required_denials.issubset(denied_capabilities):
        raise RuntimeError(f"operator profile {role_id.value!r} is missing a required denial")
    if raw.get("allowed_tools"):
        raise RuntimeError(
            f"operator profile {role_id.value!r} must not have direct tools; knowledge is API-injected"
        )

    return OperatorProfile(
        role_id=role_id,
        profile_id=profile_id,
        version=version,
        soul_bytes=soul_bytes,
        system_prompt=system_prompt,
        prompt_sha256=hashlib.sha256(soul_bytes).hexdigest(),
        allowed_actions=allowed_actions,
        allowed_spaces=allowed_spaces,
        allowed_record_types=allowed_record_types,
        allowed_tools=tuple(str(value) for value in raw.get("allowed_tools") or []),
        denied_capabilities=denied_capabilities,
    )


class OperatorRegistry:
    """Immutable, process-lifetime registry for byte-stable role prompts."""

    def __init__(self, root: Path = PROFILE_ROOT):
        profiles = [_load_profile(root / role.value) for role in OperatorRole]
        if len({profile.profile_id for profile in profiles}) != len(profiles):
            raise RuntimeError("operator profile_id values must be unique")
        if len({profile.prompt_sha256 for profile in profiles}) != len(profiles):
            raise RuntimeError("operator SOUL prompts must be distinct")
        self._profiles = {profile.role_id: profile for profile in profiles}

    def get(self, role_id: OperatorRole | str) -> OperatorProfile:
        role = role_id if isinstance(role_id, OperatorRole) else OperatorRole(role_id)
        return self._profiles[role]

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "schema_versions": {
                "proposal": SCHEMA_VERSION,
                "content": CONTENT_SCHEMA_VERSION,
            },
            "roles": {
                role.value: {
                    "ready": True,
                    "profile_id": profile.profile_id,
                    "profile_version": profile.version,
                    "system_prompt_sha256": profile.prompt_sha256,
                    "supported_actions": sorted(profile.allowed_actions),
                }
                for role, profile in sorted(self._profiles.items(), key=lambda item: item[0].value)
            },
        }

    def authorize(
        self,
        role_id: OperatorRole | str,
        contexts: Sequence[AuthorizedContext],
        as_of: datetime,
    ) -> List[AuthorizedContext]:
        profile = self.get(role_id)
        role = profile.role_id.value
        now = as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
        authorized: List[AuthorizedContext] = []
        seen: Set[str] = set()
        for context in contexts:
            record_id = context.record_id
            if record_id in seen:
                raise ContextAuthorizationError(
                    "duplicate_context", record_id, f"duplicate authorized context record: {record_id}"
                )
            seen.add(record_id)
            granted_roles = {_enum_value(value) for value in context.authorized_roles}
            if role not in granted_roles:
                raise ContextAuthorizationError(
                    "role_not_granted", record_id, f"record {record_id!r} is not authorized for role {role!r}"
                )
            space = _enum_value(context.space)
            if space not in profile.allowed_spaces:
                raise ContextAuthorizationError(
                    "knowledge_space_denied",
                    record_id,
                    f"role {role!r} cannot read knowledge space {space!r}",
                )
            allowed_types = profile.allowed_record_types.get(space, frozenset())
            if context.record_type not in allowed_types:
                raise ContextAuthorizationError(
                    "record_type_denied",
                    record_id,
                    f"role {role!r} cannot read record type {context.record_type!r} in {space!r}",
                )
            public_offer_text = str(context.structured_data.get("public_text") or "").strip()
            if not context.title.strip() and not context.content.strip() and not public_offer_text:
                raise ContextAuthorizationError(
                    "empty_context",
                    record_id,
                    f"record {record_id!r} has no authorized content",
                )
            valid_from = context.valid_from
            if valid_from is not None:
                valid_from = valid_from if valid_from.tzinfo else valid_from.replace(tzinfo=timezone.utc)
                if now < valid_from:
                    raise ContextAuthorizationError(
                        "record_not_active", record_id, f"record {record_id!r} is not active yet"
                    )
            valid_until = context.valid_until
            if valid_until is not None:
                valid_until = valid_until if valid_until.tzinfo else valid_until.replace(tzinfo=timezone.utc)
                if now >= valid_until:
                    raise ContextAuthorizationError(
                        "record_expired", record_id, f"record {record_id!r} has expired"
                    )
            authorized.append(context)
        return authorized

    def authorize_preferences(
        self,
        role_id: OperatorRole | str,
        preferences: Sequence[ApprovedPreference],
    ) -> List[ApprovedPreference]:
        role = self.get(role_id).role_id.value
        authorized: List[ApprovedPreference] = []
        seen: Set[str] = set()
        for preference in preferences:
            preference_id = preference.preference_version_id
            if preference_id in seen:
                raise ContextAuthorizationError(
                    "duplicate_preference",
                    preference_id,
                    f"duplicate approved preference version: {preference_id}",
                )
            seen.add(preference_id)
            if _enum_value(preference.role_id) != role:
                raise ContextAuthorizationError(
                    "preference_role_denied",
                    preference_id,
                    f"preference {preference_id!r} is not authorized for role {role!r}",
                )
            if not preference.preference_key.startswith(f"{role}."):
                raise ContextAuthorizationError(
                    "preference_scope_denied",
                    preference_id,
                    f"preference {preference_id!r} crosses the role namespace",
                )
            authorized.append(preference)
        return authorized


def _context_text(context: AuthorizedContext, limit: int = 480) -> str:
    value = context.content.strip() or context.title.strip()
    # Content claims are later reused by operator.content.v1. Preserve their
    # exact source bytes (apart from surrounding whitespace) so the composer
    # can prove that every factual block is a verbatim authorized excerpt.
    return value[:limit]


def _context_publisher_identity(context: AuthorizedContext) -> str:
    for key in ("publisher_id", "publisher", "source_domain"):
        identity = str(context.structured_data.get(key) or "").strip().lower()
        if identity:
            return identity.removeprefix("www.")
    return (
        str(urlsplit(context.source_uri or "").hostname or "")
        .strip()
        .lower()
        .removeprefix("www.")
    )


def _title(request: OperatorProposeRequest) -> str:
    return (request.topic.strip() or request.objective.strip())[:300]


def _personal_title(
    request: OperatorProposeRequest,
    cards: Sequence[AuthorizedContext],
) -> str:
    """Use owner-approved identity material instead of echoing a raw brief.

    The daily objective may contain third-party facts, promotion language, or
    a very long pasted headline.  It is useful for topic selection but it is
    not an authorized first-person title.  Prefer the reviewed card title and
    fall back to a compact excerpt of its exact approved content.
    """

    for card in cards:
        title = str(card.title or "").strip()
        if title:
            return title[:300]
    for card in cards:
        content = _context_text(card, limit=72).strip()
        if content:
            return content[:72]
    return _title(request)


def _evidence_title(
    request: OperatorProposeRequest,
    contexts: Sequence[AuthorizedContext],
    *,
    role: OperatorRole,
) -> str:
    """Anchor proposal framing to a title supplied by authorized evidence.

    The daily objective is an editorial intent, not a source.  Echoing it as
    the proposal title can make an unrelated model topic look evidence-backed
    even when the normalized claims correctly point somewhere else.
    """

    candidates = list(contexts)
    if role is OperatorRole.COMMERCIAL:
        candidates = [
            context
            for context in candidates
            if context.record_type != "business_offer"
        ]
    elif role is OperatorRole.INDUSTRY:
        candidates = [
            context
            for context in candidates
            if _enum_value(context.space) == "industry"
        ]
    for context in candidates:
        title = str(context.title or "").strip()
        if title:
            return title[:300]
    for context in candidates:
        content = _context_text(context, limit=96).strip()
        if content:
            return content[:96]
    return _title(request)


def _formats(request: OperatorProposeRequest) -> List[str]:
    return [str(channel).strip() for channel in request.channels if str(channel).strip()][:12]


def _risk(code: str, message: str, *, blocking: bool = False) -> OperatorRisk:
    return OperatorRisk(code=code, message=message, blocking=blocking)


def _question(question: str, reason: str, *, blocking: bool = True) -> OperatorQuestion:
    return OperatorQuestion(question=question, reason=reason, blocking=blocking)


def _fact_claim(
    context: AuthorizedContext,
    *,
    kind: ClaimKind = ClaimKind.FACT,
    text: Optional[str] = None,
) -> OperatorClaim:
    return OperatorClaim(
        text=(text or _context_text(context)).strip(),
        kind=kind,
        evidence_ids=[context.record_id],
        verification_status=VerificationStatus.VERIFIED,
    )


_OFFER_INTENT_RE = re.compile(
    r"(?:报价|价格|售价|费用|折扣|优惠|多少钱|活动|促销|交付(?:承诺|周期|日期)|"
    r"price|pricing|quote|discount|cost|offer|promotion|campaign|delivery commitment)",
    re.IGNORECASE,
)
_OFFER_INTENT_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[，,；;。.!！？?\n]+|但(?:是)?|不过|然而|\bbut\b|\bhowever\b)",
    re.IGNORECASE,
)
_NEGATED_OFFER_INTENT_RE = re.compile(
    r"(?:不(?:得|涉及|包含|含|添加|需要|要|提及|写|发布|使用|讨论)?|"
    r"无|无需|禁止|排除|避免|"
    r"\b(?:no|not|without|exclude|omit|avoid|do\s+not|don't)\b)",
    re.IGNORECASE,
)
_PRICE_VALUE_RE = re.compile(
    r"(?:[¥￥$€£]\s*\d|\d+(?:\.\d+)?\s*(?:元|万元|美元|usd|rmb|%\s*(?:off|折)))",
    re.IGNORECASE,
)
_PROMISE_RE = re.compile(
    r"(?:保证|必然|百分之百|无风险|承诺.{0,12}(?:效果|交付)|guaranteed|risk[- ]?free)",
    re.IGNORECASE,
)


def _active_offers(contexts: Sequence[AuthorizedContext]) -> List[AuthorizedContext]:
    return [
        context
        for context in contexts
        if context.record_type == "business_offer"
        and context.structured_data.get("publicly_quoteable") is True
        and str(context.structured_data.get("public_text") or "").strip()
    ]


def _commercial_offer_requested(request: OperatorProposeRequest) -> bool:
    """Treat explicit no-offer wording as a constraint, not a request.

    On revise, a human change request that mentions offer terms is the latest
    intent and therefore overrides the earlier objective.
    """

    change_request = str(getattr(request, "change_request", "") or "").strip()
    intent_text = (
        change_request
        if _OFFER_INTENT_RE.search(change_request)
        else f"{request.objective}\n{request.topic}"
    )
    for clause in _OFFER_INTENT_CLAUSE_SPLIT_RE.split(intent_text):
        if _OFFER_INTENT_RE.search(clause) and not _NEGATED_OFFER_INTENT_RE.search(clause):
            return True
    return False


def _commercial_fallback(
    request: OperatorProposeRequest,
    contexts: Sequence[AuthorizedContext],
) -> Dict[str, Any]:
    offers = _active_offers(contexts)
    price_requested = _commercial_offer_requested(request)
    claims = [_fact_claim(context) for context in contexts if context.record_type != "business_offer"][:8]
    for offer in offers[:1] if price_requested and len(offers) == 1 else []:
        public_text = str(offer.structured_data.get("public_text") or "").strip()
        claim = _fact_claim(offer, text=public_text[:4_000])
        claims.append(claim)
    risks: List[OperatorRisk] = []
    questions: List[OperatorQuestion] = []
    status = OutputStatus.PROPOSAL
    if price_requested and len(offers) != 1:
        status = OutputStatus.NEEDS_INPUT
        risks.append(
            _risk(
                "missing_unique_active_offer",
                "A price or discount may be quoted only when ai-orchestration "
                "supplies exactly one active BusinessOffer.",
                blocking=True,
            )
        )
        questions.append(
            _question(
                "请确认本次内容适用的产品、客户范围、渠道，以及唯一有效的公开报价或活动。",
                "当前没有唯一有效的 BusinessOffer，操盘手不能自行生成价格或折扣。",
            )
        )
    if not contexts:
        status = OutputStatus.NEEDS_INPUT
        questions.append(
            _question(
                "今天最希望客户知道哪项已批准的产品能力、案例或活动？",
                "未收到任何经授权的商务事实，不能创建可信的商务提案。",
            )
        )
    return {
        "status": status.value,
        "proposal": {
            "title": _evidence_title(
                request,
                contexts,
                role=OperatorRole.COMMERCIAL,
            ),
            "angle": "把已批准的产品能力或案例证据连接到明确的客户场景和下一步沟通。",
            "audience_value": request.audience.strip() or "帮助潜在客户判断该能力是否适合自己的业务场景。",
            "key_points": [claim.text for claim in claims[:4]],
            "suggested_formats": _formats(request),
            "cta": "邀请读者提供具体场景，进入人工商务沟通。",
            "first_person": False,
        },
        "claims": [_model_dump(claim) for claim in claims],
        "questions": [_model_dump(item) for item in questions],
        "risk_flags": [_model_dump(item) for item in risks],
    }


def _industry_fallback(
    request: OperatorProposeRequest,
    contexts: Sequence[AuthorizedContext],
) -> Dict[str, Any]:
    attribution = reporting_context_records(OperatorRole.INDUSTRY, request, contexts)
    attribution_ids = {context.record_id for context in attribution}
    preparation = preparation_evidence_records(OperatorRole.INDUSTRY, request, contexts)
    preparation_ids = {context.record_id for context in preparation}
    whole_fact_ids = attribution_ids | preparation_ids
    industry_sources = [context for context in contexts if _enum_value(context.space) == "industry"]
    grouped_sources: Dict[str, List[AuthorizedContext]] = {}
    for context in industry_sources:
        text = context.content if context.record_id in whole_fact_ids else _context_text(context)
        if text:
            grouped_sources.setdefault(text, []).append(context)
    claims = [
        OperatorClaim(
            text=text,
            kind=ClaimKind.FACT,
            evidence_ids=[context.record_id for context in rows[:20]],
            verification_status=VerificationStatus.VERIFIED,
        )
        for index, (text, rows) in enumerate(grouped_sources.items())
        if index < 8 or any(context.record_id in whole_fact_ids for context in rows)
    ]
    if not attribution_ids.issubset({identity for claim in claims for identity in claim.evidence_ids}):
        raise ContextAuthorizationError("reporting_context_dependency_unrepresentable", "reporting_context",
            "The complete attribution dependency must fit the canonical evidence binding.")
    if (not preparation_ids.issubset({identity for claim in claims for identity in claim.evidence_ids})
            or (preparation_ids and len(claims) > 50)):
        raise ContextAuthorizationError("preparation_evidence_dependency_unrepresentable", "preparation_evidence_selection",
            "Every selected whole fact must fit the canonical evidence binding.")
    unsupported_claims = []
    for text, rows in grouped_sources.items():
        source_domains = {
            identity
            for context in rows
            if (identity := _context_publisher_identity(context))
        }
        has_first_party = any(
            context.source_tier in {"official", "primary"} for context in rows
        )
        if not has_first_party and len(source_domains) < 2:
            unsupported_claims.append(text)
    risks: List[OperatorRisk] = []
    questions: List[OperatorQuestion] = []
    status = OutputStatus.PROPOSAL
    if not industry_sources:
        status = OutputStatus.EVIDENCE_INSUFFICIENT
        risks.append(_risk("missing_industry_evidence", "No authorized industry source was supplied.", blocking=True))
        questions.append(
            _question(
                "请提供至少一个官方一手来源，或两个相互独立的可信来源。",
                "行业事实必须可回溯，当前没有可用于提案的行业证据。",
            )
        )
    elif unsupported_claims:
        status = OutputStatus.EVIDENCE_INSUFFICIENT
        risks.append(
            _risk(
                "single_source_unverified",
                "At least one fact has only one non-primary publisher and must remain a candidate until corroborated.",
                blocking=True,
            )
        )
        questions.append(
            _question(
                "能否补充官方一手来源或第二个独立来源？",
                "当前为非一手单源，不能把其陈述直接推进为终稿事实。",
            )
        )
    evidence_title = _evidence_title(
        request,
        industry_sources,
        role=OperatorRole.INDUSTRY,
    )
    return {
        "status": status.value,
        "proposal": {
            "title": evidence_title,
            "angle": (
                f"围绕“{evidence_title}”中的已核验行动，分析它如何改变直接相关方的资金、"
                "合同、成本、选择或议价位置，并形成一个明确的行业判断。"
            ),
            "audience_value": request.audience.strip() or "帮助读者看清已核验行动对相关方实际经营决策的影响。",
            "key_points": [claim.text for claim in claims[:4]],
            "suggested_formats": _formats(request),
            "cta": None,
            "first_person": False,
        } if industry_sources else None,
        "claims": [_model_dump(claim) for claim in claims],
        "questions": [_model_dump(item) for item in questions],
        "risk_flags": [_model_dump(item) for item in risks],
    }


_PERSONAL_TYPES = {
    "identity_fact": ClaimKind.IDENTITY,
    "experience": ClaimKind.EXPERIENCE,
    "opinion": ClaimKind.OPINION,
    "story": ClaimKind.EXPERIENCE,
    "signature_expression": ClaimKind.OPINION,
    "boundary": ClaimKind.IDENTITY,
}


def public_tutorial_contexts(contexts: Sequence[AuthorizedContext]) -> List[AuthorizedContext]:
    """Explicit personal-role public facts, never testimony or image inference."""
    return [context for context in contexts
        if _enum_value(context.space) in {"company_public", "industry"}
        and "personal_ip" in context.authorized_roles
        and context.structured_data.get("publishable") is not False
        and context.structured_data.get("e2e_only") is not True
        and (_enum_value(context.space) != "industry" or context.source_tier in {
            "official", "official_primary", "primary", "first_party", "first-party"})
        and _context_text(context)
        and not PUBLIC_TUTORIAL_ATTRIBUTION_RE.search(_context_text(context))]


def _public_tutorial_fallback(request, contexts):
    sources = public_tutorial_contexts(contexts)
    if not sources:
        return {"status": OutputStatus.NEEDS_INPUT.value, "proposal": None, "claims": [],
            "questions": [_model_dump(_question("请补充已授权个人内容使用的官方工具说明或已批准企业公开事实。",
                "公共教程不需要个人经历卡，但每个工具步骤或功能必须有可核验的公开事实；来源截图不能证明本人实测。"))],
            "risk_flags": [_model_dump(_risk("public_tutorial_public_evidence_required",
                "Public tutorials require authorized public facts, without personal attribution or unverified tests.", blocking=True))]}
    claims = [_fact_claim(source) for source in sources[:8]]
    return {"status": OutputStatus.PROPOSAL.value, "proposal": {
        "title": _evidence_title(request, sources, role=OperatorRole.PERSONAL_IP),
        "angle": "基于已授权的公开说明，解释工具用法、适用条件与可核验的操作步骤。",
        "audience_value": request.audience.strip() or "帮助读者理解有公开依据的工具用法和选择条件。",
        "key_points": [claim.text for claim in claims[:4]], "suggested_formats": _formats(request),
        "cta": None, "first_person": False}, "claims": [_model_dump(claim) for claim in claims],
        "questions": [], "risk_flags": []}


def _personal_fallback(
    request: OperatorProposeRequest,
    contexts: Sequence[AuthorizedContext],
) -> Dict[str, Any]:
    if request.genre == PUBLIC_TUTORIAL_GENRE:
        return _public_tutorial_fallback(request, contexts)
    if request.genre == PERSONAL_ANALYSIS_GENRE:
        sources = public_tutorial_contexts(contexts)
        if not sources:
            return {"status": OutputStatus.NEEDS_INPUT.value, "proposal": None, "claims": [],
                "questions": [_model_dump(_question("这次解读依据哪条已核验的一手消息？", "个人解读需要可靠的公开事实。"))],
                "risk_flags": [_model_dump(_risk("personal_analysis_public_evidence_required",
                    "Personal analysis requires approved primary public reporting.", blocking=True))]}
        # The selected headline is also canonical evidence and makes the
        # short-feed version feasible when an RSS description is very long.
        claims = []
        for source in sources[:4]:
            excerpt = _context_text(source)
            if len(excerpt) > 85:
                first_sentence = re.split(r"(?<=[。！？!?])|(?<=\.)\s+|\n", excerpt, maxsplit=1)[0].strip()
                excerpt = first_sentence if 0 < len(first_sentence) <= 85 else source.title.strip()
            if excerpt and len(excerpt) <= 85:
                claims.append(_fact_claim(source, text=excerpt))
        if not claims:
            return {"status": OutputStatus.NEEDS_INPUT.value, "proposal": None, "claims": [],
                "questions": [_model_dump(_question("这条报道中哪一句最能交代事件？", "短平台稿需要一句可直接核对的事实。"))],
                "risk_flags": [_model_dump(_risk("personal_analysis_short_fact_required",
                    "A short canonical headline or sentence is required for the feed variants.", blocking=True))]}
        return {"status": OutputStatus.PROPOSAL.value, "proposal": {
            "title": _evidence_title(request, sources, role=OperatorRole.PERSONAL_IP),
            "angle": "从作者口吻切入已核验的当前事件，说明它改变了哪项判断、可能付出什么代价，以及在什么条件下判断会改变。",
            "audience_value": request.audience.strip() or "理解热点对读者实际判断的影响。",
            "key_points": [claim.text for claim in claims], "suggested_formats": _formats(request),
            "cta": None, "first_person": False}, "claims": [_model_dump(claim) for claim in claims],
            "questions": [], "risk_flags": []}
    cards = [
        context
        for context in contexts
        if _enum_value(context.space) == "personal_approved"
        and context.record_type in _PERSONAL_TYPES
        and context.record_type != "boundary"
    ]
    if not cards:
        return {
            "status": OutputStatus.NEEDS_INPUT.value,
            "proposal": None,
            "claims": [],
            "questions": [
                _model_dump(
                    _question(
                        "这件事发生在什么时间和场景，当时你具体做了什么？",
                        "缺少已批准的个人经历卡，不能生成第一人称经历。",
                    )
                ),
                _model_dump(
                    _question(
                        "你当时最真实的矛盾、判断或意外是什么？",
                        "需要由本人提供叙事冲突和观点，模型不能代替本人推断。",
                    )
                ),
                _model_dump(
                    _question(
                        "哪些细节可以公开，哪些人物、关系或数据必须隐藏？",
                        "个人内容需要先确认公开边界，再创建身份卡。",
                    )
                ),
            ],
            "risk_flags": [
                _model_dump(
                    _risk(
                        "missing_approved_identity_cards",
                        "No approved PersonalIdentityCard supports a first-person proposal.",
                        blocking=True,
                    )
                )
            ],
        }
    claims = [_fact_claim(card, kind=_PERSONAL_TYPES[card.record_type]) for card in cards[:8]]
    return {
        "status": OutputStatus.PROPOSAL.value,
        "proposal": {
            "title": _personal_title(request, cards),
            "angle": "只使用已批准个人卡片中的经历或观点，围绕真实矛盾、判断和变化组织叙事。",
            "audience_value": request.audience.strip() or "以真实经历提供可验证、可共鸣的个人判断。",
            "key_points": [claim.text for claim in claims[:4]],
            "suggested_formats": _formats(request),
            "cta": None,
            "first_person": True,
        },
        "claims": [_model_dump(claim) for claim in claims],
        "questions": [],
        "risk_flags": [],
    }


def build_fallback(
    role_id: OperatorRole | str,
    action: OperatorAction,
    request: OperatorProposeRequest,
    contexts: Sequence[AuthorizedContext],
) -> Dict[str, Any]:
    role = role_id if isinstance(role_id, OperatorRole) else OperatorRole(role_id)
    reporting_context_records(role, request, contexts)
    preparation_evidence_records(role, request, contexts, action=action)
    if role is OperatorRole.COMMERCIAL:
        payload = _commercial_fallback(request, contexts)
    elif role is OperatorRole.INDUSTRY:
        payload = _industry_fallback(request, contexts)
    else:
        payload = _personal_fallback(request, contexts)
    if action is OperatorAction.REVISE and isinstance(request, OperatorReviseRequest):
        proposal = payload.get("proposal")
        if isinstance(proposal, dict):
            proposal["angle"] = f"{proposal['angle']} 修订要求：{request.change_request.strip()}"[:2_000]
    return payload


def _safe_model_proposal(
    role: OperatorRole,
    fallback: Optional[Dict[str, Any]],
    candidate: Any,
    contexts: Sequence[AuthorizedContext],
    genre: str = "",
) -> Optional[Dict[str, Any]]:
    if fallback is None or not isinstance(candidate, dict):
        return fallback
    merged = dict(fallback)
    for key in ("title", "angle", "audience_value", "cta"):
        value = candidate.get(key)
        if isinstance(value, str) and value.strip():
            merged[key] = value.strip()
    for key in ("key_points", "suggested_formats"):
        value = candidate.get(key)
        if isinstance(value, list):
            cleaned = [str(item).strip() for item in value if str(item).strip()]
            if cleaned:
                merged[key] = cleaned[:12]
    if isinstance(candidate.get("first_person"), bool):
        merged["first_person"] = candidate["first_person"]

    if role in {OperatorRole.COMMERCIAL, OperatorRole.INDUSTRY}:
        # These fields are visible to the owner and later seed the content
        # package.  Keep their prose on the deterministic evidence-backed
        # frame; otherwise a model can pair a Seedance headline with a Ctrip
        # evidence manifest while the exact-claim gate still appears green.
        for key in ("title", "angle", "audience_value", "cta", "first_person"):
            merged[key] = fallback.get(key)

    rendered = json.dumps(merged, ensure_ascii=False)
    if role is OperatorRole.COMMERCIAL:
        if _PROMISE_RE.search(rendered):
            return fallback
        if _PRICE_VALUE_RE.search(rendered):
            # Pricing text is emitted only by the deterministic BusinessOffer
            # claim path, never through free-form model prose.
            return fallback
    if role is OperatorRole.PERSONAL_IP:
        if genre in {PUBLIC_TUTORIAL_GENRE, PERSONAL_ANALYSIS_GENRE}:
            return fallback if public_tutorial_contexts(contexts) else None
        cards = [context for context in contexts if _enum_value(context.space) == "personal_approved"]
        if not cards:
            return None
        # Semantic equivalence is not a sufficient authorization check for an
        # identity claim. Keep all personal prose deterministic and card-backed;
        # the model may help plan internally, but cannot add words attributed to
        # the person at this boundary.
        return fallback
    return merged


def _normalize_model_claims(
    role: OperatorRole,
    candidate: Any,
    fallback_claims: List[Dict[str, Any]],
    contexts: Sequence[AuthorizedContext],
) -> tuple[List[OperatorClaim], List[OperatorRisk]]:
    context_by_id = {context.record_id: context for context in contexts}
    risks: List[OperatorRisk] = []
    if role in {OperatorRole.COMMERCIAL, OperatorRole.PERSONAL_IP}:
        # Business offers and personal identity are high-integrity claims.  Use
        # only exact text copied from the authorized records.
        return [OperatorClaim(**claim) for claim in fallback_claims], risks
    if not isinstance(candidate, list):
        return [OperatorClaim(**claim) for claim in fallback_claims], risks

    fallback_objects = [OperatorClaim(**claim) for claim in fallback_claims]
    fallback_facts = [claim for claim in fallback_objects if claim.kind == ClaimKind.FACT.value]
    fallback_opinions = [
        claim for claim in fallback_objects if claim.kind == ClaimKind.OPINION.value
    ]
    claims: List[OperatorClaim] = list(fallback_facts)
    for raw in candidate[:50]:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text") or "").strip()
        kind = str(raw.get("kind") or "fact")
        if not text or kind not in {ClaimKind.FACT.value, ClaimKind.OPINION.value}:
            continue
        evidence_ids = [
            str(value) for value in raw.get("evidence_ids") or [] if str(value) in context_by_id
        ][:20]
        if kind == ClaimKind.OPINION.value:
            # A model-selected "opinion" label cannot prove that a sentence is
            # non-factual.  Keep only the deterministic editorial direction
            # already present in the frozen fallback contract.
            if any(
                text == fallback_opinion.text and not evidence_ids
                for fallback_opinion in fallback_opinions
            ):
                claims.append(
                    OperatorClaim(
                        text=text,
                        kind=ClaimKind.OPINION,
                        evidence_ids=[],
                        verification_status=VerificationStatus.OPINION,
                    )
                )
            else:
                risks.append(
                    _risk(
                        "discarded_unapproved_model_opinion",
                        "A model-labelled opinion was not part of the deterministic approved editorial contract and was discarded.",
                    )
                )
            continue
        exact_source_text = any(
            text == _context_text(context_by_id[record_id]) for record_id in evidence_ids
        )
        if not evidence_ids or not exact_source_text:
            risks.append(
                _risk(
                    "discarded_unsupported_fact",
                    "A model-proposed industry fact was not an exact authorized source statement and was discarded before approval.",
                )
            )
    if not any(claim.kind == ClaimKind.OPINION.value for claim in claims):
        claims.extend(
            claim for claim in fallback_objects if claim.kind == ClaimKind.OPINION.value
        )
    return claims or fallback_objects, risks


def _industry_proposal_fact_selection(fallback_claims, candidate, *, required_evidence_ids=(),
        version=INDUSTRY_FACT_SELECTION_VERSION):
    """Select whole canonical facts only after an explicit new raw opt-in.

    Old provider JSON has no marker and keeps the complete legacy fact pool.
    Invalid or empty selections are rejected as a whole, never partly applied.
    Already normalized receipts are not inputs to this raw-response boundary.
    """
    marker = candidate.get(INDUSTRY_FACT_SELECTION_FIELD)
    code = "industry_fact_selection_missing" if marker is None else "industry_fact_selection_invalid"

    def unchanged():
        return fallback_claims, [_risk(code,
            "No valid versioned fact subset was supplied; the complete original fact pool was retained.")]

    raw_claims = candidate.get("claims")
    if (marker != version or candidate.get("_error")
            or not isinstance(raw_claims, list) or not 1 <= len(raw_claims) <= 50):
        return unchanged()
    by_text = {claim["text"]: (index, claim) for index, claim in enumerate(fallback_claims)
               if claim.get("kind") == ClaimKind.FACT.value}
    selected = set()
    for raw in raw_claims:
        if not isinstance(raw, dict):
            return unchanged()
        if (raw.get("kind") != ClaimKind.FACT.value
                or not isinstance(raw.get("text"), str) or raw["text"] not in by_text):
            return unchanged()
        index, canonical = by_text[raw["text"]]
        identifiers = raw.get("evidence_ids")
        if (not isinstance(identifiers, list) or not 1 <= len(identifiers) <= 20
                or not all(isinstance(item, str) and item for item in identifiers)
                or len(set(identifiers)) != len(identifiers)
                or not set(identifiers) <= set(canonical["evidence_ids"])
                or index in selected):
            return unchanged()
        selected.add(index)
    if not selected:
        return unchanged()
    selected.update(index for index, claim in enumerate(fallback_claims)
        if set(claim.get("evidence_ids") or []).intersection(required_evidence_ids))
    # Copy original objects, including every original corroborating reference.
    return [dict(claim) for index, claim in enumerate(fallback_claims)
            if claim.get("kind") != ClaimKind.FACT.value or index in selected], []


def normalize_output(
    registry: OperatorRegistry,
    role_id: OperatorRole | str,
    action: OperatorAction,
    request: OperatorProposeRequest,
    contexts: Sequence[AuthorizedContext],
    fallback: Dict[str, Any],
    candidate: Dict[str, Any],
) -> OperatorOutput:
    role = role_id if isinstance(role_id, OperatorRole) else OperatorRole(role_id)
    profile = registry.get(role)
    fallback_claims = list(fallback.get("claims") or [])
    selection_risks = []
    raw_claims = candidate.get("claims")
    proposal_fallback = fallback.get("proposal")
    preparation = preparation_evidence_records(role, request, contexts, action=action)
    if (role is OperatorRole.INDUSTRY and action is OperatorAction.PROPOSE
            and request.genre == "industry_analysis"):
        attribution = reporting_context_records(role, request, contexts)
        fallback_claims, selection_risks = _industry_proposal_fact_selection(fallback_claims, candidate,
            required_evidence_ids={context.record_id for context in [*attribution, *preparation]},
            version=(INDUSTRY_CONTEXT_FACT_SELECTION_VERSION if attribution else INDUSTRY_FACT_SELECTION_VERSION))
        if not selection_risks:
            if attribution or preparation:
                # Selection already validated every whole canonical object.
                # Avoid the legacy 480-character raw parser reinterpreting a
                # complete attribution dependency as an unsupported new fact.
                raw_claims = None
            selected_ids = {identity for claim in fallback_claims for identity in claim.get("evidence_ids") or []}
            selected_contexts = [context for context in contexts if context.record_id in selected_ids]
            # Re-anchor only the deterministic outline. Original authorization
            # status, questions and source-risk gates are retained below.
            proposal_fallback = _industry_fallback(request, selected_contexts).get("proposal")
        elif INDUSTRY_FACT_SELECTION_FIELD in candidate:
            # Malformed new selection data must not reach the permissive
            # legacy raw parser. Unmarked old raw keeps its original path.
            raw_claims = None
    claims, claim_risks = _normalize_model_claims(
        role, raw_claims, fallback_claims, contexts
    )
    proposal = _safe_model_proposal(role, proposal_fallback, candidate.get("proposal"), contexts, request.genre)
    if proposal is not None:
        proposal = dict(proposal)
        # Key points are presented to the owner as the factual basis of the
        # direction.  They must never retain prose whose corresponding model
        # claim was discarded by the evidence normalizer.
        proposal["key_points"] = [claim.text for claim in claims[:4]]

    questions = [OperatorQuestion(**item) for item in fallback.get("questions") or []]
    risks = [OperatorRisk(**item) for item in fallback.get("risk_flags") or []]
    risks.extend(claim_risks)
    risks.extend(selection_risks)
    risk_codes = {risk.code for risk in risks}
    if role is OperatorRole.INDUSTRY:
        facts = [claim for claim in claims if claim.kind == ClaimKind.FACT.value]
        if any(claim.verification_status == VerificationStatus.NEEDS_EVIDENCE.value for claim in facts):
            if "unsupported_fact" not in risk_codes:
                risks.append(_risk("unsupported_fact", "Industry facts require authorized evidence.", blocking=True))

    evidence_refs: List[str] = []
    valid_ids = {context.record_id for context in contexts}
    for claim in claims:
        for record_id in claim.evidence_ids:
            if record_id in valid_ids and record_id not in evidence_refs:
                evidence_refs.append(record_id)

    status = str(fallback.get("status") or OutputStatus.PROPOSAL.value)
    if any(risk.blocking for risk in risks) and status == OutputStatus.PROPOSAL.value:
        status = OutputStatus.EVIDENCE_INSUFFICIENT.value
    model = str(candidate.get("_model") or candidate.get("model") or "fallback")[:200]
    return OperatorOutput(
        role_id=role,
        action=action,
        status=status,
        profile_version=profile.version,
        system_prompt_sha256=profile.prompt_sha256,
        proposal=ProposalOutline(**proposal) if proposal else None,
        claims=claims,
        evidence_refs=evidence_refs,
        questions=questions,
        risk_flags=risks,
        requires_human_review=True,
        model=model,
    )


def request_payload(request: OperatorProposeRequest, *, role_id=None, action=None, fallback=None) -> Dict[str, Any]:
    """Serialize only user/context data; the SOUL remains a stable system message."""

    payload = _model_dump(request)
    payload.pop("genre", None)
    payload.pop("style_references", None)
    payload["style_context"] = style_context(request)
    channels = {str(item or "").strip().lower() for item in request.channels}
    payload["approved_preferences"] = [
        _model_dump(preference)
        for preference in request.approved_preferences
        if not preference.account_id
        and (not preference.platform or preference.platform.lower() in channels)
        and (
            not preference.content_type
            or preference.content_type.lower()
            in {
                PREFERENCE_CHANNEL_CONTENT_TYPES.get(channel, "")
                for channel in channels
            }
        )
    ]
    payload["preference_usage_contract"] = [
        "Use approved_preferences only for expression, structure, tone, or format choices.",
        "A preference is not evidence and cannot introduce a fact, number, price, promise, identity, event, or experience.",
        "A platform-scoped preference applies only to its matching platform; an account-scoped preference is ignored unless the request explicitly targets that account.",
    ]
    payload["response_contract"] = {
        "schema_version": SCHEMA_VERSION,
        "proposal": {
            "title": "string",
            "angle": "string",
            "audience_value": "string",
            "key_points": ["string"],
            "suggested_formats": ["string"],
            "cta": "string|null",
            "first_person": "boolean",
        },
        "claims": [
            {
                "text": "string",
                "kind": "fact|opinion|identity|experience",
                "evidence_ids": ["authorized record_id"],
            }
        ],
    }
    if (role_id is OperatorRole.INDUSTRY and action is OperatorAction.PROPOSE
            and request.genre == "industry_analysis" and isinstance(fallback, dict)):
        payload["selectable_facts"] = [
            {"text": claim["text"], "evidence_ids": list(claim["evidence_ids"])}
            for claim in fallback.get("claims") or [] if claim.get("kind") == ClaimKind.FACT.value]
        payload["response_contract"][INDUSTRY_FACT_SELECTION_FIELD] = (
            INDUSTRY_CONTEXT_FACT_SELECTION_VERSION if request.reporting_context else INDUSTRY_FACT_SELECTION_VERSION)
        payload["fact_selection_contract"] = [
            "For this new industry proposal, explicitly echo the requested fact-selection version and return "
            "a nonempty subset of selectable_facts through the existing claims field. Copy whole fact text "
            "exactly and cite its supplied evidence IDs; never create or rewrite a fact to make it fit.",
            "Work out one concrete reader problem, the justified choice or understanding and its reasonable "
            "alternative. Select only facts needed to support that argument and preserve conditions that "
            "can change its meaning. Do not turn every available parameter into a separate section.",
            "Evidence selection grants no position, factual authority, measured benefit, approval or score. "
            "If a useful conclusion needs an unsupported premise, state the material gap rather than inventing it. "
            "The existing factual verification and independent editorial review still decide validity.",
            "Missing, invalid or empty versioned selection retains the complete legacy fact pool and a diagnostic; "
            "it never authorizes an empty EvidenceManifest or silently drops a required canonical fact."]
        if request.reporting_context:
            payload["reporting_context_rule"] = (
                "The bound report_attribution facts are mandatory dependencies of the selected argument. "
                "The server retains these complete canonical facts alongside your evidence subset. "
                "This annotation grants no additional event, date, experience, conclusion or permission.")
        if request.preparation_evidence_selection is not None:
            payload["preparation_evidence_selection_rule"] = (
                "The independent planner's selected anchors, reported-case facts and protected conditions "
                "are caller-validated drafting dependencies. The server retains each whole canonical fact "
                "alongside your subset. Do not rewrite a fact, remove its source references, infer a case "
                "that was not supplied, or treat this selection as owner feedback or publication authority.")
    return payload
