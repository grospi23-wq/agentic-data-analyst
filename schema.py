from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing import Annotated, List, Literal, Optional, TypedDict

from lib.joins import JoinAudit, JoinInstruction, JoinRejection
from lib.measurements import ScalarClaim
from lib.population import Population
from generated_modules.data_profiler import ProfilerReport


class SpecialistType(str, Enum):
    """Domain classification used to select the analyst specialist prompt."""
    RETAIL = "RETAIL"
    FINANCE = "FINANCE"
    SPORTS = "SPORTS"
    HEALTHCARE = "HEALTHCARE"
    LOGISTICS = "LOGISTICS"
    GENERAL = "GENERAL"


class AnalysisStrategy(BaseModel):
    run_outlier_detection: bool
    target_columns_for_outliers: List[str]
    run_correlation_matrix: bool
    business_hypothesis: str
    primary_questions: List[str]
    reasoning: str
    id_like_columns: List[str]
    excluded_from_profiling: List[str]
    correlation_columns: List[str]
    specialist_type: SpecialistType = SpecialistType.GENERAL


class InsightScore(BaseModel):
    """Per-insight quality score produced by the Critic's Track 2 evaluation."""
    insight_id: str = Field(..., description="Short slug identifier (e.g. 'insight_1').")
    insight_summary: str = Field(..., description="One-sentence summary of the insight being scored.")
    statistical_strength: float = Field(..., ge=0.0, le=1.0, description="How statistically robust (effect size, sample size)?")
    novelty_score: float = Field(..., ge=0.0, le=1.0, description="How surprising relative to domain baseline expectations?")
    decision_leverage: float = Field(..., ge=0.0, le=1.0, description="How directly actionable for business decisions?")
    value_score: float = Field(..., ge=0.0, le=1.0, description="0.4*statistical_strength + 0.3*novelty_score + 0.3*decision_leverage.")
    value_tier: Literal["low_value", "moderate_value", "high_value"]


class RevisionRewrite(BaseModel):
    """Structured fix instruction emitted by the Critic for a single failing insight."""
    insight_id: str = Field(..., description="Which insight needs to be revised.")
    issue_type: str = Field(..., description="Category: 'math_error', 'id_misuse', 'hallucination', 'direction_error'.")
    fix_instruction: str = Field(..., description="Specific, actionable instruction for the Analyst.")


class CriticalFinding(BaseModel):
    finding_type: Literal[
        "id_column_misuse",
        "correlation_causation_error",
        "unsupported_claim",
        "missing_data_inflation",
        "outlier_misinterpretation",
        "redundancy",
        "weak_signal_overstatement",
        "missing_limitations",
        "omitted_obligation",
        "inadequate_obligation_evidence",
    ]
    affected_insight: str
    reason: str
    severity: Literal["block", "warn"]


class CriticReport(BaseModel):
    approved: bool
    score: float = Field(ge=0, le=1, allow_inf_nan=False, strict=True)
    findings: List[CriticalFinding]
    # Track 2: insight value scoring
    insight_scores: List[InsightScore] = Field(default_factory=list)
    overall_value_score: float = Field(default=0.0, ge=0, le=1, allow_inf_nan=False, description="Mean value_score across all scored insights.")
    low_value_insights: List[str] = Field(default_factory=list, description="insight_ids with value_tier == 'low_value'.")
    structural_failures: List[str] = Field(default_factory=list, description="Descriptions of hard structural errors (math, ID misuse, hallucination).")
    required_rewrites: List[RevisionRewrite] = Field(default_factory=list, description="Structured revision instructions for retry attempts.")
    revision_instructions: Optional[str] = None

    @model_validator(mode="after")
    def enforce_score_consistency(self) -> "CriticReport":
        has_block = any(f.severity == "block" for f in self.findings)
        if has_block or self.structural_failures:
            self.approved = False
        if has_block and self.score > 0.3:
            self.score = 0.0
        if not self.approved and self.score > 0.5:
            self.score = min(self.score, 0.4)
        if self.approved and self.findings and self.score > 0.85:
            self.score = 0.85
        return self


class ChartDataPoint(BaseModel):
    label: str = Field(..., description="The category or x-axis label (e.g., 'Bikes', '2023').")
    value: float = Field(strict=True, allow_inf_nan=False, description="The numerical value for this point.")

    @field_validator("value", mode="before")
    @classmethod
    def preserve_integer(cls, value):
        if isinstance(value, int) and (value.bit_length() > 1023 or float(value) != value):
            raise ValueError("The chart cannot preserve this integer.")
        return value

class ChartSpec(BaseModel):
    """Analyst-proposed chart. Only supported category/value pairs are checked."""
    chart_type: Literal["bar", "line", "pie"]
    title: str = Field(..., description="A short, descriptive title for the chart.")
    x_label: Optional[str] = Field(default=None, description="Label for the X axis (if applicable).")
    y_label: Optional[str] = Field(default=None, description="Label for the Y axis (if applicable).")
    claim_refs: list[Annotated[int, Field(strict=True, ge=1)]] = Field(default_factory=list, max_length=7)
    group_series: Literal["measure", "share", "cumulative"] = "measure"
    data_points: List[ChartDataPoint] = Field(
        default_factory=list,
        max_length=7, 
        description="Limit to max 7 data points for visual clarity on the slide."
    )

class AggregateClaim(BaseModel):
    """A whole-frame row count or column missing count, optionally expressed as a percent."""
    model_config = ConfigDict(extra="forbid")
    population: str = Field(default="analytical_rows", description="Use analytical_rows for source frames and joined_rows for audited join output.")
    table: str
    missing_column: str | None = None
    unit: Literal["count", "percent"]
    numerator: int = Field(ge=0, strict=True)
    denominator: int = Field(ge=0, strict=True)
    value: float = Field(allow_inf_nan=False)
    evidence_id: str

    @property
    def label(self) -> str:
        metric = "rows" if self.missing_column is None else f"missing {self.missing_column}"
        if self.population == "joined_rows":
            metric = "joined rows" if self.missing_column is None else f"missing {self.missing_column} among joined rows"
        return f"{self.table}: {metric} ({self.unit})"


class DraftChart(BaseModel):
    """The application derives all chart content from the selected evidence."""
    model_config = ConfigDict(extra="forbid", strict=True)
    chart_type: Literal["bar", "line", "pie"]
    evidence_refs: list[str] = Field(min_length=1, max_length=7)
    group_series: Literal["measure", "share", "cumulative"] = "measure"


ObligationKind = Literal["business_hypothesis", "cross_sheet_hypothesis", "primary_question"]
ObligationStatus = Literal["answered", "unresolved", "infeasible"]


class AnalyticalObligation(BaseModel):
    """Application-owned immutable definition of one original CDO analytical obligation."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    obligation_id: str = Field(min_length=1)
    kind: ObligationKind
    prompt: str = Field(min_length=1)


class DraftObligation(BaseModel):
    """Model-authored accounting for one original CDO obligation."""
    model_config = ConfigDict(extra="forbid", strict=True)
    obligation_id: str = Field(min_length=1)
    status: ObligationStatus
    evidence_refs: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1)


class ObligationResponse(BaseModel):
    """Application-compiled obligation disposition bound to original prompt and verified claims."""
    model_config = ConfigDict(extra="forbid")
    obligation_id: str = Field(min_length=1)
    kind: ObligationKind
    prompt: str = Field(min_length=1)
    status: ObligationStatus
    claim_refs: list[Annotated[int, Field(strict=True, ge=1)]] = Field(default_factory=list)
    summary: str = Field(min_length=1)


class AnalystDraft(BaseModel):
    """Model-authored fields. Only the application can construct an AnalystOutput."""
    model_config = ConfigDict(extra="forbid", strict=True)
    selected_evidence: list[str] = Field(description="Distinct current report_refs cited in the narrative.")
    obligations: list[DraftObligation] = Field(
        default_factory=list,
        description="One entry per original CDO obligation_id, distinguishing answered, unresolved, and infeasible.",
    )
    unsupported_claims: list[str] = Field(default_factory=list)
    material_limitations: list[str] = Field(default_factory=list)
    validation_notes: list[str]
    hypothesis_validation: str
    final_report_markdown: str
    charts: list[DraftChart] = Field(default_factory=list)


class CorrectedLine(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    target: str
    text: str = Field(min_length=1)


class DraftCorrection(BaseModel):
    """Only the lines requested by the application may be supplied."""
    model_config = ConfigDict(extra="forbid", strict=True)
    base_digest: str
    edits: list[CorrectedLine] = Field(min_length=1)
    reason: str = Field(min_length=1)


class AnalystOutput(BaseModel):
    claims: list[AggregateClaim | ScalarClaim] = Field(default_factory=list)
    obligations: list[ObligationResponse] = Field(
        default_factory=list,
        description="Application-compiled accounting for every original CDO obligation.",
    )
    unsupported_claims: list[str] = Field(default_factory=list, description="Unresolved material claims or required checks.")

    join_limitations: list[str] = Field(default_factory=list, description="Application-owned joined-row scope.")
    numeric_limitations: list[str] = Field(default_factory=list, description="Application-owned profile and measurement limitations.")
    population_limitations: list[str] = Field(default_factory=list, description="Application-owned source population scope.")
    material_limitations: list[str] = Field(
        default_factory=list, description="Every material caveat needed to interpret the report. Use claim references for quantities."
    )
    validation_notes: List[str] = Field(
        ..., description="Analyst assertions about checks performed; these require independent support."
    )
    hypothesis_validation: str = Field(
        ..., description="Confirmation or rejection of the CDO's hypothesis."
    )
    final_report_markdown: str = Field(
        ..., description="The final business-centric report."
    )
    charts: List[ChartSpec] = Field(
        default_factory=list, 
        description="Structured charts generated directly by the analyst."
    )


class SheetAnalysisPlan(BaseModel):
    sheet_name: str
    should_profile: bool
    id_like_columns: List[str]
    excluded_from_profiling: List[str]
    correlation_columns: List[str]
    primary_focus: str
    run_correlation_matrix: bool = True
    run_outlier_detection: bool = True
    target_columns_for_outliers: List[str] | None = None


class MultiSheetStrategy(BaseModel):
    business_hypothesis: str
    primary_questions: List[str]
    analysis_mode: Literal["separate", "joined", "both"]
    per_sheet_plans: List[SheetAnalysisPlan]
    joins_to_execute: List[JoinInstruction]
    cross_sheet_hypothesis: str
    reasoning: str
    specialist_type: SpecialistType = SpecialistType.GENERAL


class SlideContent(BaseModel):
    slide_type: Literal["title", "hypothesis", "finding", "limitation", "action_plan", "conclusion"]
    title: str
    body_bullets: List[str] = Field(default_factory=list)
    metric_callout: Optional[str] = None
    speaker_notes: str = ""
    chart: Optional[ChartSpec] = Field(
        default=None, 
        description="Optional chart to visualize the finding. Use only when numeric trends or comparisons are central to the insight."
    )    


class FormatterLayout(BaseModel):
    """Deterministic order of whole application-owned presentation sections."""
    model_config = ConfigDict(extra="forbid", strict=True)
    section_order: list[str] = Field(min_length=1)


class PresentationSpec(BaseModel):
    deck_title: str
    subtitle: str
    hypothesis_verdict: Literal["CONFIRMED", "PARTIALLY CONFIRMED", "REJECTED"] | None = None
    slides: List[SlideContent]
    critic_score: float
    analysis_mode: str


MissionRoute = Literal["single-sheet", "multi-sheet", "sql", "undetermined"]


class MissionResult(TypedDict):
    """Shared return value for direct missions, the router, the CLI and the GUI."""

    route: MissionRoute
    backend: str | None
    memory_status: Literal["not_used", "available", "unavailable", "partial", "updated", "write_failed"]
    memory_notices: list[str]
    preflight: Literal["not_run", "passed", "failed"]
    analysis_status: Literal["completed", "rejected", "incomplete"]
    validation_status: Literal["not_checked", "failed", "scoped_checks_passed"]
    critic_decision: Literal["approved", "rejected", "unavailable"]
    critic_score: float | None
    presentation_status: Literal["generated", "failed", "skipped"]
    pptx_path: str | None
    narrative: str
    reason: str | None
    strategy: MultiSheetStrategy | None
    join_failure: JoinRejection | None
    join_audits: dict[str, JoinAudit]
    populations: dict[str, Population]
    profile_results: dict[str, ProfilerReport]
    revision_history: list[dict]


def mission_result(route: MissionRoute, source_error: str | None = None) -> MissionResult:
    return MissionResult(
        memory_status="not_used", memory_notices=[],
        route=route, backend=None, preflight="failed" if source_error else "not_run", analysis_status="incomplete",
        validation_status="not_checked", critic_decision="unavailable", critic_score=None, presentation_status="skipped",
        revision_history=[], pptx_path=None, narrative="", reason=source_error, strategy=None, profile_results={}, populations={}, join_audits={}, join_failure=None,
    )
