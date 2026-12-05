"""Shared data contracts (Pydantic v2).

Every artifact exchanged between modules is one of these models, serialised as JSONL/Parquet.
Changing a field here is a cross-team change: see docs/team_workflow.md.

Provenance is explicit everywhere: ``data_provenance`` distinguishes real collected data,
weak labels, human annotations and synthetic demonstration fixtures.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# --------------------------------------------------------------------------- vocabularies

ClaimCategory = Literal[
    "coding",
    "math_reasoning",
    "general_reasoning",
    "research",
    "instruction_following",
    "agentic",
    "tool_calling",
    "long_context",
    "multimodal",
    "latency",
    "cost_efficiency",
    "reliability",
]
CLAIM_CATEGORIES: tuple[str, ...] = ClaimCategory.__args__  # type: ignore[attr-defined]

SourceType = Literal["provider_official", "expert", "public"]
Independence = Literal["independent", "provider", "provider_funded", "unknown"]
AlignmentLabel = Literal["support", "contradiction", "insufficient"]
ALIGNMENT_LABELS: tuple[str, ...] = ("support", "contradiction", "insufficient")
DataProvenance = Literal["real_collected", "manual_import", "weak_label", "human_annotated", "synthetic_fixture"]
ConstraintStatus = Literal["pass", "fail", "unknown"]
Priority = Literal["high", "medium", "low"]
Tier = Literal["high", "medium", "low"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# --------------------------------------------------------------------------- catalog


class SourceRef(_Base):
    url: str | None = None
    title: str | None = None
    accessed: date | None = None
    note: str | None = None
    # Verbatim text from the official page that supports `fields` (checked by `verify-catalog`).
    excerpt: str | None = None
    fields: list[str] = Field(default_factory=list)


class DeploymentOption(_Base):
    """A concrete way of running a model. Privacy terms belong to the offering, not the model."""

    name: str  # e.g. "first-party API", "cloud platform X", "self-hosted"
    kind: Literal["api", "cloud_platform", "local"]
    deployment_provider: str | None = None
    available: bool | None = None
    zero_data_retention_available: bool | None = None
    trains_on_customer_data_by_default: bool | None = None
    data_retention_notes: str | None = None
    min_vram_gb: float | None = None  # local only
    source_refs: list[SourceRef] = Field(default_factory=list)


class ModelRecord(_Base):
    model_id: str
    model_name: str
    provider: str
    aliases: list[str] = Field(default_factory=list)  # surface forms used for mention detection
    model_family: str | None = None
    predecessor_id: str | None = None
    release_date: date | None = None
    knowledge_cutoff: str | None = None  # as stated by the provider (e.g. "Oct 01, 2023", "Jun 2026")
    retirement_date: str | None = None  # provider-stated (e.g. "Not sooner than September 22, 2027")
    model_version: str | None = None
    api_model_id: str | None = None  # identifier used on the provider's API (may differ from model_id)
    announcement_urls: list[str] = Field(default_factory=list)  # official release posts (claim sources)
    availability: Literal["available", "deprecated", "retired", "preview", "unknown"] = "unknown"
    official_doc_url: str | None = None
    api_available: bool | None = None
    open_weight: bool | None = None
    local_deployment: bool | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    modalities_input: list[str] | None = None
    modalities_output: list[str] | None = None
    input_price_per_mtok: float | None = None  # USD per 1M input tokens (first-party API)
    output_price_per_mtok: float | None = None
    pricing_snapshot_date: date | None = None
    tool_calling: bool | None = None
    structured_output: bool | None = None
    deployment_options: list[DeploymentOption] = Field(default_factory=list)
    # Provider-stated positioning per task (from official docs); null = not stated.
    capability_tiers: dict[str, Tier | None] = Field(default_factory=dict)
    latency_tier: Literal["fast", "medium", "slow"] | None = None
    capability_notes: dict[str, str] = Field(default_factory=dict)
    metadata_verified_on: date | None = None
    # how specs were verified: "official_page_extraction" = parsed from fetched official pages with a
    # verbatim excerpt per value (re-checked by verify-catalog); "human" = checked by a team member.
    verification_method: str | None = None
    source_refs: list[SourceRef] = Field(default_factory=list)
    recommendation_candidate: bool = True  # False for historical-only releases
    data_provenance: DataProvenance = "real_collected"
    notes: str | None = None

    @property
    def is_synthetic(self) -> bool:
        return self.data_provenance == "synthetic_fixture"


# --------------------------------------------------------------------------- sources/claims/evidence


class SourceDocument(_Base):
    source_id: str
    source_type: SourceType
    url: str | None = None
    title: str | None = None
    author_or_org: str | None = None
    publication_date: date | None = None
    retrieved_at: datetime | None = None
    collector: str | None = None  # e.g. "arxiv", "manual_import"
    independence: Independence = "unknown"
    license_note: str | None = None
    text: str = ""
    content_hash: str | None = None
    model_mentions: list[str] = Field(default_factory=list)
    data_provenance: DataProvenance = "real_collected"
    extra: dict[str, Any] = Field(default_factory=dict)


ClaimType = Literal["comparative", "absolute", "benchmark_score", "capability", "efficiency"]


class Claim(_Base):
    claim_id: str
    model_id: str
    provider: str
    claim_text: str
    original_excerpt: str | None = None
    category: ClaimCategory
    benchmark: str | None = None
    comparison_target: str | None = None
    conditions: list[str] = Field(default_factory=list)
    numeric_values: list[str] = Field(default_factory=list)
    claim_type: ClaimType = "capability"
    source_id: str | None = None
    source_url: str | None = None
    publication_date: date | None = None
    verification_status: Literal["pending", "accepted", "edited", "rejected"] = "pending"
    extraction_method: str | None = None  # "llm:<model>", "rule_based", "manual"
    data_provenance: DataProvenance = "real_collected"


class SourceQualityFeatures(_Base):
    """Interpretable credibility features. Agreement with the provider is deliberately NOT a feature."""

    independent: bool | None = None
    methodology_described: bool | None = None
    reproducible: bool | None = None
    correct_model_version: bool | None = None
    conditions_specified: bool | None = None
    measurable_observations: bool | None = None
    duplicated_elsewhere: bool | None = None


class Evidence(_Base):
    evidence_id: str
    source_id: str
    source_type: SourceType
    evidence_text: str
    model_ids: list[str] = Field(default_factory=list)  # catalog model ids referenced
    model_version_mentions: list[str] = Field(default_factory=list)
    category: ClaimCategory | None = None
    source_url: str | None = None
    title: str | None = None
    publication_date: date | None = None
    author_or_org: str | None = None
    independence: Independence = "unknown"
    benchmark: str | None = None
    evaluation_conditions: list[str] = Field(default_factory=list)
    quality: SourceQualityFeatures = Field(default_factory=SourceQualityFeatures)
    quality_score: float | None = None
    retrieved_at: datetime | None = None
    content_hash: str | None = None
    duplicate_of: str | None = None
    chunk_index: int = 0
    data_provenance: DataProvenance = "real_collected"


class ClaimEvidencePair(_Base):
    pair_id: str
    claim_id: str
    evidence_id: str
    model_id: str
    provider: str | None = None
    claim_text: str
    evidence_text: str
    source_type: SourceType
    source_url: str | None = None
    category: ClaimCategory | None = None
    candidate_method: str | None = None  # how the pair was generated (e.g. "hybrid@5")
    candidate_rank: int | None = None
    relevance_label: int | None = None  # 0/1/2 (gold, after adjudication)
    alignment_label: AlignmentLabel | None = None
    alignment_score: float | None = None  # 0-10 graded, null when insufficient
    mixed_evidence: bool | None = None
    source_quality_score: float | None = None
    annotation_status: Literal["unannotated", "assigned", "single", "double", "adjudicated"] = "unannotated"
    label_provenance: DataProvenance | None = None
    split: Literal["train", "dev", "test", "model_heldout", "challenge"] | None = None
    data_provenance: DataProvenance = "real_collected"


class Annotation(_Base):
    pair_id: str
    annotator_id: str
    relevance: int = Field(ge=0, le=2)
    alignment_label: AlignmentLabel | None = None  # required when relevance > 0
    alignment_score: float | None = Field(default=None, ge=0, le=10)
    mixed_evidence: bool = False
    confidence: int | None = Field(default=None, ge=1, le=5)
    source_quality: int | None = Field(default=None, ge=1, le=5)
    qualification_mismatch: bool = False
    version_mismatch: bool = False
    rationale: str | None = None
    annotated_at: datetime | None = None
    label_provenance: DataProvenance = "human_annotated"

    @model_validator(mode="after")
    def _consistency(self) -> Annotation:
        if self.relevance == 0 and self.alignment_label not in (None, "insufficient"):
            raise ValueError("irrelevant evidence (relevance=0) can only be labelled 'insufficient' or left empty")
        if self.alignment_label == "insufficient" and self.alignment_score is not None:
            raise ValueError("insufficient evidence must have a null graded score (not 5)")
        return self


# --------------------------------------------------------------------------- retrieval / alignment


class RetrievalResult(_Base):
    query_id: str | None = None
    evidence_id: str
    evidence_text: str
    rank: int
    score: float
    method: str
    source_url: str | None = None
    source_type: SourceType | None = None
    model_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AlignmentPrediction(_Base):
    pair_id: str | None = None
    claim_id: str
    evidence_id: str
    method: str  # embedding | nli | llm_judge | finetuned
    method_version: str | None = None  # checkpoint / prompt version
    label: AlignmentLabel
    probabilities: dict[str, float] | None = None
    alignment_score: float | None = None  # 0-10, null when insufficient
    confidence: float | None = None  # self-reported for llm_judge; max prob for nli
    raw_similarity: float | None = None
    rationale: str | None = None
    qualification_mismatch: bool | None = None
    version_mismatch: bool | None = None
    created_at: datetime | None = None


class AggregatedAlignment(_Base):
    """Weighted alignment of one claim against one evidence category."""

    claim_id: str
    model_id: str
    category: str | None = None
    view: Literal["claim_expert", "claim_public", "expert_public"]
    score: float | None = None  # in [-1, 1]; None = no usable evidence (NOT contradiction)
    n_support: int = 0
    n_contradiction: int = 0
    n_insufficient: int = 0
    n_effective: float = 0.0  # sum of weights after de-duplication
    coverage: float = 0.0  # fraction of evidence that was usable
    source_diversity: int = 0  # number of distinct sources
    disagreement: float | None = None  # weighted variance of signed labels
    confidence: float | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    missing: bool = True


# --------------------------------------------------------------------------- recommendation


TaskType = Literal[
    "coding",
    "debugging",
    "research",
    "document_analysis",
    "math_reasoning",
    "rag",
    "tool_calling",
    "agent_development",
    "customer_support",
    "information_extraction",
    "general",
]
TASK_TYPES: tuple[str, ...] = TaskType.__args__  # type: ignore[attr-defined]


class UserRequirements(_Base):
    task_type: TaskType = "general"
    secondary_tasks: list[TaskType] = Field(default_factory=list)
    task_description: str = ""
    monthly_budget_usd: float | None = None
    budget_is_hard: bool = True
    estimated_input_tokens_monthly: int | None = None
    estimated_output_tokens_monthly: int | None = None
    requests_per_day: int | None = None
    accuracy_priority: Priority | None = None
    latency_priority: Priority | None = None
    cost_priority: Priority | None = None
    privacy_requirement: Literal["none", "confidential", "strict_offline"] | None = None
    local_deployment_required: bool | None = None
    required_modalities: list[str] = Field(default_factory=lambda: ["text"])
    required_capabilities: list[str] = Field(default_factory=list)
    min_context_tokens: int | None = None
    available_vram_gb: float | None = None  # local hardware memory the user states they have
    workload_hint: Literal["light", "medium", "heavy"] | None = None
    mandatory_constraints: list[str] = Field(default_factory=list)
    preferred_constraints: list[str] = Field(default_factory=list)
    unknown_requirements: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    extraction_method: str = "rule_based"

    @field_validator("monthly_budget_usd")
    @classmethod
    def _non_negative(cls, v: float | None) -> float | None:
        if v is not None and v < 0:
            raise ValueError("budget must be non-negative")
        return v


class ConstraintCheck(_Base):
    constraint: str
    status: ConstraintStatus
    detail: str


class CostEstimate(_Base):
    monthly_cost_usd: float | None
    input_tokens_monthly: int
    output_tokens_monthly: int
    assumption: str
    pricing_snapshot_date: date | None = None


class FactorScore(_Base):
    factor: str
    weight: float
    score: float  # normalised to [0, 1]
    contribution: float
    missing: bool = False
    explanation: str = ""


class EvidenceSnippet(_Base):
    evidence_id: str
    claim_id: str | None = None
    claim_text: str | None = None
    evidence_text: str
    source_type: SourceType
    source_url: str | None = None
    title: str | None = None
    label: AlignmentLabel
    alignment_score: float | None = None
    confidence: float | None = None
    method: str
    quality_score: float | None = None
    synthetic: bool = False


class EvidenceSummary(_Base):
    """Expert-opinion or public-perception summary for one candidate (proposal: summarised separately)."""

    source_type: Literal["expert", "public"]
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    n_passages: int = 0
    n_support: int = 0
    n_contradiction: int = 0
    n_insufficient: int = 0
    method: str = "extractive"
    removed_citations: list[str] = Field(default_factory=list)


class CandidateScore(_Base):
    model_id: str
    model_name: str
    provider: str
    eligible: bool
    # eligible: every mandatory constraint passes; unverified: none fail but >=1 is unknown; excluded: >=1 fails
    eligibility: Literal["eligible", "unverified", "excluded"] = "excluded"
    deployment: str | None = None
    total_score: float | None = None
    factors: list[FactorScore] = Field(default_factory=list)
    constraint_checks: list[ConstraintCheck] = Field(default_factory=list)
    cost: CostEstimate | None = None
    supporting_evidence: list[EvidenceSnippet] = Field(default_factory=list)
    contradicting_evidence: list[EvidenceSnippet] = Field(default_factory=list)
    alignment: dict[str, float | None] = Field(default_factory=dict)
    evidence_confidence: float | None = None
    missing_evidence_factors: list[str] = Field(default_factory=list)
    expert_summary: EvidenceSummary | None = None
    public_summary: EvidenceSummary | None = None


class Recommendation(_Base):
    query: str
    requirements: UserRequirements
    ranked: list[CandidateScore]
    unverified: list[CandidateScore] = Field(default_factory=list)
    excluded: list[CandidateScore]
    top_k: int
    implementation_strategies: list[str] = Field(default_factory=list)
    narrative: str = ""
    synthesis_method: str = "template"
    citations: dict[str, str | None] = Field(default_factory=dict)  # evidence_id -> url
    removed_citations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    no_eligible_reason: str | None = None
    data_mode: str = "demo"
    system: str = "full"
    latency_ms: float | None = None


# --------------------------------------------------------------------------- evaluation


class Scenario(_Base):
    scenario_id: str
    group: Literal["coding", "research", "agent_development"]
    query: str
    overrides: dict[str, Any] = Field(default_factory=dict)  # structured requirement overrides
    template_id: str | None = None
    notes: str | None = None


class ScenarioGold(_Base):
    """Human gold for a scenario. Produced by annotators BEFORE viewing system output."""

    scenario_id: str
    annotator_id: str
    acceptable_models: list[str]  # empty list = "no model should be recommended"
    preferred_model: str | None = None
    # optional: mandatory requirements as judged by the annotator (used for constraint-violation rate)
    mandatory_overrides: dict[str, Any] = Field(default_factory=dict)
    rationale: str | None = None
    label_provenance: DataProvenance = "human_annotated"


class RunManifest(_Base):
    experiment_id: str
    experiment: str
    timestamp: datetime
    git_commit: str | None = None
    data_mode: str
    dataset_version: str | None = None
    split: str | None = None
    models: dict[str, Any] = Field(default_factory=dict)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    seed: int
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    ranking_weights: dict[str, float] | None = None
    hardware: dict[str, Any] = Field(default_factory=dict)
    execution_time_s: float | None = None
    sample_counts: dict[str, Any] = Field(default_factory=dict)
    metrics_file: str | None = None
    predictions_file: str | None = None
    synthetic: bool = False
    status: Literal["completed", "failed", "skipped"] = "completed"
    known_limitations: list[str] = Field(default_factory=list)
    notes: str | None = None
