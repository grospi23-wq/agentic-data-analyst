from enum import Enum
from fractions import Fraction
from statistics import mean

from typing import Annotated, List, Literal, Optional, TypedDict

from pydantic import (
    BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, computed_field, field_validator, model_validator,
)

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


UnitScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)]
ValueTier = Literal["low_value", "moderate_value", "high_value"]

# Older Critic responses and serialized reviews include derived fields. Keep
# validating their types and bounds, but always derive the published values.
_value_score = TypeAdapter(UnitScore)
_value_tier = TypeAdapter(ValueTier)
_overall_score = TypeAdapter(Optional[UnitScore])
_low_ids = TypeAdapter(List[str])


class InsightScore(BaseModel):
    """Track 2 judgments supplied by the Critic and their computed value."""
    model_config = ConfigDict(revalidate_instances="always", validate_assignment=True)
    insight_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="Unique short slug identifier (e.g. 'insight_1').")
    insight_summary: str = Field(..., description="One-sentence summary of the insight being scored.")
    statistical_strength: UnitScore = Field(description="How statistically robust (effect size, sample size)?")
    novelty_score: UnitScore = Field(description="How surprising relative to domain baseline expectations?")
    decision_leverage: UnitScore = Field(description="How directly actionable for business decisions?")

    @model_validator(mode="before")
    @classmethod
    def validate_supplied_values(cls, data):
        if isinstance(data, dict):
            if "value_score" in data:
                _value_score.validate_python(data["value_score"])
            if "value_tier" in data:
                _value_tier.validate_python(data["value_tier"])
        return data

    @property
    def _exact_value_score(self) -> Fraction:
        # Use decimal inputs and exact weights so binary arithmetic cannot
        # nudge a boundary value into a neighboring tier.
        strength = Fraction(str(self.statistical_strength))
        novelty = Fraction(str(self.novelty_score))
        leverage = Fraction(str(self.decision_leverage))
        return (4 * strength + 3 * novelty + 3 * leverage) / 10

    @computed_field
    @property
    def value_score(self) -> float:
        return float(self._exact_value_score)

    @computed_field
    @property
    def value_tier(self) -> ValueTier:
        score = self._exact_value_score
        if score < Fraction(3, 10):
            return "low_value"
        return "high_value" if score > Fraction(6, 10) else "moderate_value"


class RevisionRewrite(BaseModel):
    """Structured fix instruction emitted by the Critic for a single failing insight."""
    insight_id: str = Field(..., description="Which insight needs to be revised.")
    issue_type: str = Field(..., description="Category: 'math_error', 'id_misuse', 'hallucination', 'direction_error'.")
    fix_instruction: str = Field(..., description="Specific, actionable instruction for the Analyst.")


class BlockingFindingResolution(BaseModel):
    """Structured Critic determination for one application-owned original blocking finding."""
    model_config = ConfigDict(extra="forbid", strict=True)
    finding_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="Exact application-owned blocking finding_id from revision_resolution_request (e.g. 'BF1')."
    )
    resolved: bool = Field(
        strict=True,
        description="True only if the revised text genuinely resolves this original blocking finding using verified current evidence.",
    )
    rationale: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="Concise explanation of why the original blocking finding is or is not resolved."
    )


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
    model_config = ConfigDict(revalidate_instances="always")
    approved: bool = Field(strict=True)
    score: UnitScore = Field(description="Analytical quality of the report, independent of business value.")
    findings: List[CriticalFinding]
    # Track 2: insight value scoring
    insight_scores: List[InsightScore] = Field(default_factory=list, max_length=10)
    structural_failures: List[str] = Field(default_factory=list, description="Descriptions of hard structural errors (math, ID misuse, hallucination).")
    required_rewrites: List[RevisionRewrite] = Field(default_factory=list, description="Structured revision instructions for retry attempts.")
    revision_instructions: Optional[str] = None
    blocking_resolutions: List[BlockingFindingResolution] = Field(
        default_factory=list,
        description=(
            "Required when revision_resolution_request is present in the review payload: "
            "exactly one resolution entry per listed blocking finding_id. Leave empty on ordinary reviews."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def validate_supplied_aggregates(cls, data):
        if isinstance(data, dict):
            if "overall_value_score" in data:
                _overall_score.validate_python(data["overall_value_score"])
            if "low_value_insights" in data:
                _low_ids.validate_python(data["low_value_insights"])
        return data

    @field_validator("insight_scores")
    @classmethod
    def distinct_insights(cls, scores: List[InsightScore]) -> List[InsightScore]:
        if len({s.insight_id for s in scores}) != len(scores):
            raise ValueError("Scored insight IDs must be unique.")
        return scores

    @field_validator("blocking_resolutions")
    @classmethod
    def distinct_blocking_resolutions(cls, items: List[BlockingFindingResolution]) -> List[BlockingFindingResolution]:
        if len({item.finding_id for item in items}) != len(items):
            raise ValueError("Blocking finding resolution IDs must be unique.")
        return items

    @computed_field
    @property
    def overall_value_score(self) -> Optional[float]:
        if not self.insight_scores:
            return None
        return float(mean(s._exact_value_score for s in self.insight_scores))

    @computed_field
    @property
    def low_value_insights(self) -> List[str]:
        return [s.insight_id for s in self.insight_scores if s.value_tier == "low_value"]

    @model_validator(mode="after")
    def enforce_score_consistency(self) -> "CriticReport":
        has_block = any(f.severity == "block" for f in self.findings)
        has_unresolved = any(not item.resolved for item in self.blocking_resolutions)
        if has_block or has_unresolved or self.structural_failures:
            self.approved = False
        if not self.approved:
            self.score = min(self.score, 0.30 if (has_block or has_unresolved) else 0.50)
        elif self.findings:
            self.score = min(self.score, 0.85)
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
    """A legacy whole-frame row count or column missing count, optionally expressed as a percent."""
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
    evidence_refs: list[str] = Field(
        min_length=1,
        max_length=7,
        description=(
            "Distinct selected report_refs. Use exactly one grouped report_ref for a grouped chart "
            "(never combine multiple grouped claims in one chart), or 1-7 compatible scalar report_refs "
            "measuring the same quantity for a scalar bar chart."
        ),
    )
    group_series: Literal["measure", "share", "cumulative"] = Field(
        default="measure",
        description=(
            "Series to plot for a single grouped claim (measure, share, or cumulative). "
            "Keep the default 'measure' for scalar bar charts."
        ),
    )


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
    selected_evidence: list[str] = Field(
        description="Distinct exact current report_refs (from Current evidence or measure_table) cited in the narrative."
    )
    obligations: list[DraftObligation] = Field(
        default_factory=list,
        description="One entry per original CDO obligation_id, distinguishing answered, unresolved, and infeasible.",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description=(
            "Only genuinely unresolved CDO business obligations, failed mandatory checks, or unsupported "
            "material claims (any non-empty entry blocks publication). Do NOT place methodological caveats "
            "or already application-disclosed mathematical limitations (such as a permitted narrow undefined "
            "ratio_of_sums limitation) here when obligations are otherwise answered."
        ),
    )
    material_limitations: list[str] = Field(
        default_factory=list,
        description=(
            "Methodological caveats, missingness/coverage scope, non-causal framing, and disclosures of "
            "permitted mathematical limitations (such as an undefined ratio group with zero denominator) "
            "that bound interpretation without leaving an obligation unresolved."
        ),
    )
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
    measurement_replay: list[dict]


def mission_result(route: MissionRoute, source_error: str | None = None) -> MissionResult:
    return MissionResult(
        memory_status="not_used", memory_notices=[],
        route=route, backend=None, preflight="failed" if source_error else "not_run", analysis_status="incomplete",
        validation_status="not_checked", critic_decision="unavailable", critic_score=None, presentation_status="skipped",
        revision_history=[], measurement_replay=[], pptx_path=None, narrative="", reason=source_error, strategy=None, profile_results={}, populations={}, join_audits={}, join_failure=None,
    )
