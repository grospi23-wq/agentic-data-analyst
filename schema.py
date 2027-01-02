from enum import Enum
from fractions import Fraction
from statistics import mean

from typing import Annotated, List, Literal, Optional, TypedDict, get_args

from pydantic import (
    BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, computed_field, field_validator, model_validator,
)

from lib.joins import JoinAudit, JoinInstruction, JoinRejection
from lib.measurements import Predicate, PredicateOperand, ScalarClaim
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


class StrategyExploration(BaseModel):
    """Optional, compact CDO exploratory check for a competing explanation. Outside mandatory obligations."""
    model_config = ConfigDict(extra="forbid")
    competing_explanation: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="Plausible alternative explanation (such as mix or coverage differences) that could change the decision."
    )
    discriminating_check: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="Feasible check using existing schema columns and supported methods that could distinguish the alternative."
    )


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


ColumnPair = Annotated[
    list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]],
    Field(min_length=2, max_length=2),
]

GroupKeyList = Annotated[
    list[Optional[PredicateOperand]],
    Field(min_length=1, max_length=3),
]

InteractionMethod = Literal[
    "pearson",
    "ratio_of_sums",
    "event_rate",
    "mean",
    "median",
    "sum",
    "min",
    "max",
    "variance_population",
    "variance_sample",
    "std_population",
    "std_sample",
    "q1",
    "q3",
    "iqr",
    "outlier_rate",
]


class AssertedRatio(BaseModel):
    """One ratio or margin asserted in report prose, bound to its full verified ratio_of_sums contract."""
    model_config = ConfigDict(extra="forbid")
    numerator_column: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(strict=True)] = Field(
        description="Exact numerator column name of the asserted ratio/margin."
    )
    denominator_column: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(strict=True)] = Field(
        description="Exact denominator column name of the asserted ratio/margin."
    )
    ratio_scale: Literal["ratio", "percent"] = Field(
        description="Asserted scale: 'percent' for percentage/margin or 'ratio' for unscaled ratio.",
    )
    population: Literal["analytical_rows", "joined_rows"] = Field(
        description="Population grain of the asserted ratio.",
    )
    filters: list[Predicate] = Field(
        default_factory=list,
        description="Exact filter predicates defining the asserted ratio's population (empty if unfiltered).",
    )
    grouping_columns: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(strict=True)]] = Field(
        default_factory=list,
        description="Exact ordered grouping column names for a grouped ratio (empty if ungrouped).",
    )
    grouping_missing: Optional[Literal["include", "exclude"]] = Field(
        default=None,
        description="Required ('include' or 'exclude') when grouping_columns is non-empty; None when ungrouped.",
    )
    missing_policy: Literal["complete_pairs", "all_eligible"] = Field(
        description="Missingness policy for the asserted ratio ('complete_pairs' or 'all_eligible').",
    )
    claim_ref: Optional[Annotated[int, Field(strict=True, ge=1)]] = Field(
        default=None,
        description="One-based claim number of the verified ratio_of_sums claim matching all fields above (None if unmeasured).",
    )

    @model_validator(mode="after")
    def validate_ratio_fields(self) -> "AssertedRatio":
        if self.numerator_column == self.denominator_column:
            raise ValueError("Asserted ratio numerator and denominator columns must be distinct.")
        if bool(self.grouping_columns) != (self.grouping_missing is not None):
            raise ValueError("grouping_missing must be set if and only if grouping_columns is non-empty.")
        if len(set(self.grouping_columns)) != len(self.grouping_columns):
            raise ValueError("Asserted ratio grouping_columns must be distinct.")
        return self


class AssertedInteraction(BaseModel):
    """One subgroup interaction asserted in report prose, bound to the actual measured relationship and dimensions."""
    model_config = ConfigDict(extra="forbid", strict=True)
    method: InteractionMethod = Field(
        description="Measurement method of the relationship/outcome asserted to interact (never row_count or missingness)."
    )
    outcome_columns: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]] = Field(
        min_length=1,
        max_length=2,
        description=(
            "Exact measured outcome/relationship column(s): [col_a, col_b] for pearson, "
            "[numerator, denominator] for ratio_of_sums, or [column] for single-column outcomes/event_rate."
        ),
    )
    dimensions: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]] = Field(
        min_length=1,
        max_length=3,
        description=(
            "Exact interacting/moderating dimension column(s) across which the relationship is asserted to vary "
            "(>=1 moderating dimension for pearson; >=2 interacting dimensions for non-pearson outcomes)."
        ),
    )
    population: Literal["analytical_rows", "joined_rows"] = Field(
        description="Population grain across which the interaction is asserted."
    )
    claim_refs: list[Annotated[int, Field(strict=True, ge=1)]] = Field(
        default_factory=list,
        description="One-based claim numbers measuring this exact relationship across the asserted dimensions (empty if unsupported).",
    )

    @model_validator(mode="after")
    def validate_interaction_fields(self) -> "AssertedInteraction":
        if len(set(self.outcome_columns)) != len(self.outcome_columns):
            raise ValueError("Asserted interaction outcome_columns must be distinct.")
        if len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("Asserted interaction dimensions must be distinct.")
        if set(self.outcome_columns) & set(self.dimensions):
            raise ValueError("Asserted interaction outcome_columns and dimensions must be disjoint.")
        if self.method in {"pearson", "ratio_of_sums"}:
            if len(self.outcome_columns) != 2:
                raise ValueError(f"Asserted interaction for {self.method} requires exactly two outcome_columns.")
        elif len(self.outcome_columns) != 1:
            raise ValueError(f"Asserted interaction for {self.method} requires exactly one outcome column.")
        if self.method != "pearson" and len(self.dimensions) < 2:
            raise ValueError("Non-pearson interaction requires at least two interacting dimensions.")
        if len(set(self.claim_refs)) != len(self.claim_refs):
            raise ValueError("Asserted interaction claim_refs must be unique.")
        return self


class AssertedAssociation(BaseModel):
    """One field-to-field association asserted in report text at a checked scope."""
    model_config = ConfigDict(extra="forbid")
    columns: Annotated[
        list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(strict=True)]],
        Field(min_length=2, max_length=2),
    ] = Field(
        description="The two distinct column names whose association is asserted in report prose."
    )
    direction: Literal["positive", "negative", "zero", "unspecified"] = Field(
        description=(
            "Direction asserted in prose: 'positive' or 'negative' when prose states that sign; "
            "'zero' ONLY when prose asserts a mathematically exact zero correlation (measured sign='zero'); "
            "'unspecified' when prose describes a negligible, near-zero, or non-directional association "
            "on a tiny nonzero coefficient or leaves sign unstated."
        ),
    )
    claim_refs: list[Annotated[int, Field(strict=True, ge=1)]] = Field(
        default_factory=list,
        description="One-based claim numbers cited in the report supporting this pair (empty if unsupported).",
    )
    group_scope: Literal["ungrouped", "specific_groups", "all_groups"] = Field(
        default="ungrouped",
        description=(
            "Use 'ungrouped' for ungrouped Pearson checks. For grouped Pearson checks, MUST be "
            "'specific_groups' (with exact typed group_keys) or 'all_groups' (only when prose asserts the "
            "direction holds across every group)."
        ),
    )
    group_keys: list[GroupKeyList] = Field(
        default_factory=list,
        description=(
            "Required when group_scope='specific_groups': exact typed group keys matching the grouping columns "
            "(e.g. [[{'kind': 'text', 'value': 'SegmentA'}]]). Must be empty for 'ungrouped' or 'all_groups'."
        ),
    )

    @model_validator(mode="after")
    def validate_pair(self) -> "AssertedAssociation":
        if self.columns[0] == self.columns[1]:
            raise ValueError("An asserted association must name two distinct columns.")
        if len(set(self.claim_refs)) != len(self.claim_refs):
            raise ValueError("Asserted association claim_refs must be unique.")
        if self.group_scope == "specific_groups" and not self.group_keys:
            raise ValueError("group_scope='specific_groups' requires at least one typed group key in group_keys.")
        if self.group_scope != "specific_groups" and self.group_keys:
            raise ValueError("group_keys may only be supplied when group_scope='specific_groups'.")
        return self


class ComparableSumsCheckResponse(BaseModel):
    """Typed Critic determination for one application-issued comparable_sums evidence check."""
    model_config = ConfigDict(extra="forbid")
    check_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(strict=True)] = Field(
        description="Exact application-owned check_id from evidence_checks (e.g. 'EC1')."
    )
    kind: Literal["comparable_sums"] = Field(default="comparable_sums")
    paired_claim_refs: list[Annotated[int, Field(strict=True, ge=1)]] = Field(
        default_factory=list,
        description="Claim numbers described in prose as using identical/paired rows (empty or at least 2).",
    )
    separate_claim_refs: list[Annotated[int, Field(strict=True, ge=1)]] = Field(
        default_factory=list,
        description="Claim numbers described in prose as separate/independently available totals.",
    )
    incomparable_claim_refs: list[Annotated[int, Field(strict=True, ge=1)]] = Field(
        default_factory=list,
        description="Claim numbers described in prose as incomparable or qualified as non-comparable.",
    )
    recommendation_respects_scope: bool = Field(
        strict=True,
        description="True only if the interpretation and recommendation respect actual row-support scope.",
    )
    asserts_margin: bool = Field(
        default=False,
        strict=True,
        description="True if prose asserts a ratio or margin derived from these sums (requires exact asserted_ratios entries).",
    )
    asserted_ratios: list[AssertedRatio] = Field(
        default_factory=list,
        description="Every ratio or margin asserted in prose for these amounts, bound to its exact verified ratio_of_sums contract.",
    )
    asserts_interaction: bool = Field(
        default=False,
        strict=True,
        description="True if prose asserts a multi-dimension interaction for these amounts (requires exact asserted_interactions entries).",
    )
    asserted_interactions: list[AssertedInteraction] = Field(
        default_factory=list,
        description="Every subgroup interaction asserted in prose for these amounts, bound to actual supporting measurements.",
    )
    rationale: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(strict=True)] = Field(
        description="Concise explanation of how prose characterizes these sums and whether recommendations respect scope."
    )

    @model_validator(mode="after")
    def validate_partition(self) -> "ComparableSumsCheckResponse":
        for refs in (self.paired_claim_refs, self.separate_claim_refs, self.incomparable_claim_refs):
            if len(set(refs)) != len(refs):
                raise ValueError("Claim references within each category must be unique.")
        paired, separate, incomparable = (
            set(self.paired_claim_refs),
            set(self.separate_claim_refs),
            set(self.incomparable_claim_refs),
        )
        if (paired & separate) or (paired & incomparable) or (separate & incomparable):
            raise ValueError("Each claim reference may appear in only one support category.")
        if len(paired) == 1:
            raise ValueError("paired_claim_refs must be empty or name at least two claims.")
        return self


class AssociationCheckResponse(BaseModel):
    """Typed Critic determination for one application-issued association evidence check."""
    model_config = ConfigDict(extra="forbid")
    check_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(strict=True)] = Field(
        description="Exact application-owned check_id from evidence_checks (e.g. 'EC2')."
    )
    kind: Literal["association"] = Field(default="association")
    asserted_associations: list[AssertedAssociation] = Field(
        default_factory=list,
        description="Each field-pair association asserted in prose at this scope, bound to direction, group scope/keys, and claim_refs.",
    )
    missing_pairs: list[ColumnPair] = Field(
        default_factory=list,
        description="Distinct column pairs whose association is asserted in prose without a defined Pearson claim at this scope.",
    )
    asserts_interaction: bool = Field(
        default=False,
        strict=True,
        description="True if prose asserts a subgroup interaction beyond pairwise associations (requires exact asserted_interactions entries).",
    )
    asserted_interactions: list[AssertedInteraction] = Field(
        default_factory=list,
        description="Every subgroup interaction asserted in prose at this scope, bound to actual supporting measurements.",
    )
    rationale: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1), Field(strict=True)] = Field(
        description="Concise explanation of asserted associations, group-bound directions, interactions, and any missing pair."
    )

    @model_validator(mode="after")
    def validate_missing_pairs(self) -> "AssociationCheckResponse":
        for left, right in self.missing_pairs:
            if left == right:
                raise ValueError("Each missing pair must name two distinct columns.")
        return self


EvidenceCheckResponse = Annotated[
    ComparableSumsCheckResponse | AssociationCheckResponse,
    Field(discriminator="kind"),
]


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
    approved: bool = Field(strict=True, description="Approval of the complete analytical report.")
    presentation_approved: bool | None = Field(
        default=None, strict=True,
        description="Explicit approval of proposed_presentation, false for a defective deck, null without a preview.",
    )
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
    evidence_check_responses: List[EvidenceCheckResponse] = Field(
        default_factory=list,
        description=(
            "Required when evidence_checks is present in the review payload: "
            "exactly one typed response per listed check_id. Leave empty when evidence_checks is absent."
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

    @field_validator("evidence_check_responses")
    @classmethod
    def distinct_evidence_check_responses(cls, items: List[EvidenceCheckResponse]) -> List[EvidenceCheckResponse]:
        if len({item.check_id for item in items}) != len(items):
            raise ValueError("Evidence check response IDs must be unique.")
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
        has_evidence_check_fail = any(
            (
                isinstance(item, ComparableSumsCheckResponse)
                and (
                    not item.recommendation_respects_scope
                    or (item.asserts_margin and not item.asserted_ratios)
                    or any(r.claim_ref is None for r in item.asserted_ratios)
                    or (item.asserts_interaction and not item.asserted_interactions)
                    or any(not inter.claim_refs for inter in item.asserted_interactions)
                )
            )
            or (
                isinstance(item, AssociationCheckResponse)
                and (
                    bool(item.missing_pairs)
                    or any(not assoc.claim_refs for assoc in item.asserted_associations)
                    or (item.asserts_interaction and not item.asserted_interactions)
                    or any(not inter.claim_refs for inter in item.asserted_interactions)
                )
            )
            for item in self.evidence_check_responses
        )
        if has_block or has_unresolved or has_evidence_check_fail or self.structural_failures:
            self.approved = False
        if not self.approved:
            self.score = min(
                self.score,
                0.30 if (has_block or has_unresolved or has_evidence_check_fail) else 0.50,
            )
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
    """Compiled claim selectors or their application-derived, chart-ready projection."""
    chart_type: Literal["bar", "line", "pie"]
    title: str = Field(..., description="A short, descriptive title for the chart.")
    x_label: Optional[str] = Field(default=None, description="Label for the X axis (if applicable).")
    y_label: Optional[str] = Field(default=None, description="Label for the Y axis (if applicable).")
    claim_refs: list[Annotated[int, Field(strict=True, ge=1)]] = Field(default_factory=list, max_length=7)
    group_series: Literal["measure", "share", "cumulative"] = "measure"
    value_format: str = Field(
        default="",
        description="Optional deterministic Excel/PowerPoint display format string without altering underlying values.",
    )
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
    chart_type: str = Field(default="", description="Optional visual type: bar, line or pie.")
    evidence_refs: list[str] = Field(
        default_factory=list,
        description=(
            "Distinct selected report_refs. Use exactly one grouped report_ref for a grouped chart "
            "(never combine multiple grouped claims in one chart), or 1-7 compatible scalar report_refs "
            "measuring the same quantity for a scalar bar chart."
        ),
    )
    group_series: str = Field(
        default="measure",
        description=(
            "Series to plot for a single grouped claim (measure, share, or cumulative). "
            "Keep the default 'measure' for scalar bar charts."
        ),
    )

    @field_validator("chart_type", "group_series", mode="before")
    @classmethod
    def normalize_selector(cls, value, info):
        allowed = get_args(ChartSpec.model_fields[info.field_name].annotation)
        return value if value in allowed else ""

    @field_validator("evidence_refs", mode="before")
    @classmethod
    def normalize_refs(cls, value):
        if isinstance(value, str):
            return [value]
        return [] if value is None else value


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
        description=(
            "One entry per original CDO obligation_id when Required analytical obligations are supplied "
            "(empty in autonomous open exploration), distinguishing answered, unresolved, and infeasible."
        ),
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description=(
            "Only genuinely unresolved CDO business obligations or unsupported material claims "
            "(any non-empty entry blocks publication). Do NOT place methodological caveats or "
            "unmeasured/undefined exploratory limitations (such as an undefined ratio_of_sums group "
            "with zero denominator) here when obligations are otherwise answered."
        ),
    )
    material_limitations: list[str] = Field(
        default_factory=list,
        description=(
            "Methodological caveats, missingness/coverage scope, non-causal framing, and disclosures of "
            "material unmeasured or undefined exploratory limitations (such as an undefined ratio group "
            "with zero denominator) that bound interpretation without leaving an obligation unresolved."
        ),
    )
    validation_notes: list[str] = Field(
        description=(
            "Concise record distinguishing checks actually performed from methodological reasoning "
            "(method fit, population, grain, denominator, assumptions, meaningful alternatives where applicable)."
        ),
    )
    hypothesis_validation: str
    final_report_markdown: str
    charts: list[DraftChart] = Field(default_factory=list)

    @field_validator("charts", mode="before")
    @classmethod
    def normalize_chart_list(cls, value):
        if value is None:
            return []
        if isinstance(value, dict):
            return [value]
        if isinstance(value, list):
            return [{} if item is None else item for item in value]
        return value

    @model_validator(mode="before")
    @classmethod
    def discard_retired_selectors(cls, data):
        # Older submissions can still carry layout instructions. Never bind them to evidence.
        if isinstance(data, dict) and "presentation_plan" in data:
            return {k: v for k, v in data.items() if k != "presentation_plan"}
        return data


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
        description="Application-compiled accounting for every imposed analytical obligation (empty in open exploration).",
    )
    unsupported_claims: list[str] = Field(default_factory=list, description="Unresolved material claims or required checks.")

    join_limitations: list[str] = Field(default_factory=list, description="Application-owned joined-row scope.")
    numeric_limitations: list[str] = Field(default_factory=list, description="Application-owned profile and measurement limitations.")
    population_limitations: list[str] = Field(default_factory=list, description="Application-owned source population scope.")
    material_limitations: list[str] = Field(
        default_factory=list, description="Every material caveat needed to interpret the report. Use claim references for quantities."
    )
    validation_notes: List[str] = Field(
        ...,
        description=(
            "Analyst assertions distinguishing checks performed from methodological reasoning; "
            "these require independent support."
        ),
    )
    hypothesis_validation: str = Field(
        ...,
        description=(
            "Confirmation or rejection of the CDO's hypothesis, or the overall evidence-backed "
            "analytical assessment in autonomous open exploration."
        ),
    )
    final_report_markdown: str = Field(
        ..., description="The final business-centric report."
    )
    charts: list[ChartSpec] = Field(default_factory=list)
    skipped_charts: list[str] = Field(default_factory=list)


class AnalyticalResult(BaseModel):
    """Detached release snapshot. Claim references are one-based positions in claims."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    review_digest: str
    narrative: str
    hypothesis_validation: str
    obligations: tuple[ObligationResponse, ...]
    claims: tuple[AggregateClaim | ScalarClaim, ...]
    source_fingerprints: dict[str, str]
    populations: dict[str, Population]
    join_audits: dict[str, JoinAudit]
    material_limitations: tuple[str, ...]
    numeric_limitations: tuple[str, ...]
    population_limitations: tuple[str, ...]
    join_limitations: tuple[str, ...]
    critic_warnings: tuple[CriticalFinding, ...]
    charts: tuple[ChartSpec, ...]
    skipped_charts: tuple[str, ...]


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
    exploration: Optional[StrategyExploration] = None


class TableSpec(BaseModel):
    """Deterministically derived, read-back validated compact evidence table."""
    model_config = ConfigDict(extra="forbid")
    caption: str = Field(min_length=1)
    headers: list[str] = Field(min_length=2)
    rows: list[list[str]] = Field(min_length=1)
    claim_refs: list[Annotated[int, Field(strict=True, ge=1)]] = Field(min_length=1)
    highlight_rows: list[int] = Field(default_factory=list)
    footnote: str = ""


class SlideContent(BaseModel):
    slide_type: Literal["opening", "evidence", "scope", "title", "hypothesis", "finding", "limitation", "action_plan", "conclusion"]
    title: str
    kicker: str = ""
    subtitle: str = ""
    body_bullets: List[str] = Field(default_factory=list)
    callout_heading: str = ""
    callout_bullets: List[str] = Field(default_factory=list)
    next_step: Optional[str] = None
    caveats: List[str] = Field(default_factory=list)
    metric_callout: Optional[str] = None
    speaker_notes: str = ""
    chart: Optional[ChartSpec] = Field(
        default=None, 
        description="Optional chart to visualize the finding. Use only when numeric trends or comparisons are central to the insight."
    )
    table: Optional[TableSpec] = Field(
        default=None,
        description="Optional deterministically verified compact evidence table.",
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
PlanningMode = Literal["cdo", "autonomous"]
VALID_PLANNING_MODES: tuple[PlanningMode, ...] = ("cdo", "autonomous")


def default_planning_mode(route: MissionRoute) -> PlanningMode:
    """Resolve the default planning mode for a route: autonomous for single-table, CDO for relational."""
    return "autonomous" if route == "single-sheet" else "cdo"


def resolve_planning_mode(
    route: MissionRoute,
    planning_mode: PlanningMode | None = None,
) -> tuple[PlanningMode, str | None]:
    """Resolve and validate planning_mode against a mission route without silent fallback."""
    if planning_mode is None:
        return default_planning_mode(route), None
    if planning_mode not in VALID_PLANNING_MODES:
        return default_planning_mode(route), "Unsupported planning mode. Use 'cdo' or 'autonomous'."
    if route == "single-sheet" and planning_mode == "cdo":
        return planning_mode, "CDO planning mode applies only to multi-sheet and SQL analyses."
    if route in {"multi-sheet", "sql"} and planning_mode == "autonomous":
        return planning_mode, "Autonomous planning mode applies only to single-table CSV and Excel analyses."
    return planning_mode, None


class MissionResult(TypedDict):
    """Shared return value for direct missions, the router, the CLI and the GUI."""

    route: MissionRoute
    planning_mode: PlanningMode
    backend: str | None
    memory_status: Literal["not_used", "available", "unavailable", "partial", "updated", "write_failed"]
    memory_notices: list[str]
    preflight: Literal["not_run", "passed", "failed"]
    analytical_result: AnalyticalResult | None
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


def mission_result(
    route: MissionRoute,
    source_error: str | None = None,
    *,
    planning_mode: PlanningMode | None = None,
) -> MissionResult:
    resolved_mode = default_planning_mode(route) if planning_mode is None else planning_mode
    return MissionResult(
        memory_status="not_used", memory_notices=[], analytical_result=None,
        route=route, planning_mode=resolved_mode, backend=None,
        preflight="failed" if source_error else "not_run", analysis_status="incomplete",
        validation_status="not_checked", critic_decision="unavailable", critic_score=None, presentation_status="skipped",
        revision_history=[], measurement_replay=[], pptx_path=None, narrative="", reason=source_error, strategy=None, profile_results={}, populations={}, join_audits={}, join_failure=None,
    )
