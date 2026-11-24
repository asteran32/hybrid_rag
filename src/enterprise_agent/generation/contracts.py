from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    computed_field,
    model_validator,
)

from enterprise_agent.agent.contracts import AgentTrace
from enterprise_agent.validation.citations import Citation, PassageRef

ClaimKind = Literal["fact", "inference"]
GenerationIssue = Literal["model_refusal", "output_limit", "invalid_model_output"]
Limitation = (
    Literal[
        "insufficient_evidence",
        "incomplete_evidence",
        "conflicting_evidence",
        "invalid_citation",
        "evidence_changed",
        "unsupported_claim",
        "unverified_conflict",
        "agent_budget_exhausted",
    ]
    | GenerationIssue
)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ]
    method: Literal[
        "keyword",
        "dense",
        "hybrid",
        "agentic",
        "corpus-keyword",
        "corpus-hybrid",
        "linked",
        "linked-mapped",
        "linked-phrase",
    ] = "hybrid"
    top_k: int = Field(default=10, ge=1, le=500)
    source_type: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    candidates: int = Field(default=50, ge=1, le=500)
    rrf_constant: int = Field(default=60, ge=0)


class AnswerRequest(SearchRequest):
    document_depth: int = Field(default=10, ge=1, le=20)
    context_chars: int = Field(default=12000, ge=1, le=12000)
    top_k: int = Field(default=5, ge=1, le=20)
    reread: bool = False
    preserve_facts: bool = False

    @model_validator(mode="after")
    def check_reread_method(self):
        if self.reread and self.method not in {
            "linked",
            "linked-mapped",
            "linked-phrase",
        }:
            raise ValueError("reread requires a linked retrieval method")
        return self


class DraftClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: ClaimKind
    text: str
    citations: list[PassageRef] = Field(max_length=8)


class DraftConflict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    left: PassageRef
    right: PassageRef


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    coverage: Literal["complete", "partial", "insufficient"]
    claims: list[DraftClaim] = Field(max_length=8)
    conflicts: list[DraftConflict] = Field(max_length=4)


class GenerationInfo(BaseModel):
    provider: str
    model: str
    prompt_version: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class Generation(BaseModel):
    outcome: AnswerDraft | GenerationIssue
    info: GenerationInfo


class ClaimPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parent: int = Field(ge=0, lt=8)
    text: str = Field(min_length=1)


class RepairDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parts: list[ClaimPart] = Field(max_length=8)


class RepairGeneration(BaseModel):
    outcome: RepairDraft | GenerationIssue
    info: GenerationInfo


class Claim(BaseModel):
    kind: ClaimKind
    text: str
    citations: list[Citation] = Field(min_length=1)


class Conflict(BaseModel):
    left: Citation
    right: Citation


class GroundedAnswer(BaseModel):
    status: Literal["answered", "partial", "abstained"]
    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    limitations: list[Limitation] = Field(default_factory=list)
    generation: GenerationInfo | None = None
    repair_generation: GenerationInfo | None = None

    @computed_field
    @property
    def answer(self) -> str | None:
        lines = [
            ("[inference] " if claim.kind == "inference" else "") + claim.text
            for claim in self.claims
        ]
        return "\n".join(lines) or None


class DisputedAnswer(GroundedAnswer):
    """Render each verified side so a plain-text consumer can see the disagreement."""

    @computed_field
    @property
    def answer(self) -> str | None:
        lines = [super().answer] if super().answer else []
        for conflict in self.conflicts:
            left, right = conflict.left, conflict.right
            lines.append(
                f"Unresolved conflict. {left.title or left.document_id} reports “{left.quote}” "
                f"while {right.title or right.document_id} reports “{right.quote}”."
            )
        return "\n".join(lines) or None


class AgenticAnswer(GroundedAnswer):
    trace: AgentTrace
