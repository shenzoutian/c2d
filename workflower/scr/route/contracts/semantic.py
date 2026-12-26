"""F2D VLM v6 and Host semantic contract. Requires Python >= 3.10 and Pydantic >= 2.

This is the authoritative F2D semantic boundary.
JSON Schemas cover structure; the model validators below also check references,
ID scopes, topology and cross-field invariants. No image/model accuracy is tested.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

VERSION = "f2d.vlm.v7"
# Trace/receipt label of this contract version, e.g. f2d_v6; derived so a
# contract bump cannot leave providers reporting the previous version.
TRACE_PREFIX = "f2d_" + VERSION.rsplit(".", 1)[-1]
Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
LocalId = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_.-]*$")]
PhysicalId = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_.:-]*$")]
Family = Literal["curve", "scatter", "bar"]


def require_unique(items, label):
    if len(items) != len(set(items)):
        raise ValueError(f"duplicate {label}")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Issue(StrictModel):
    path: str = Field(description="JSON Pointer relative to the owning task body.", pattern=r"^(?:/.*)?$")
    reason: Literal["unreadable", "ambiguous", "incomplete", "unsupported", "conflict", "out_of_view"]
    candidates: list[Text] = Field(default_factory=list)
    note: Text | None = None

    @model_validator(mode="after")
    def check_candidates(self):
        require_unique(self.candidates, "issue candidate")
        if self.candidates and len(self.candidates) < 2:
            raise ValueError("alternative candidates require at least two distinct choices")
        return self


class Envelope(StrictModel):
    schema_version: Literal["f2d.vlm.v7"]
    images_id: Text = Field(description="Exact input basename including extension, supplied by Host.")
    image_son_id: LocalId | None = Field(description="Host materialized view ID, including whole-source views; null before view creation (layout task).")


class ChartType(StrictModel):
    types: list[Family]
    other_types: list[Text]
    complete: bool
    issues: list[Issue] = Field(default_factory=list)

    @model_validator(mode="after")
    def distinct_families(self):
        require_unique(self.types, "chart type")
        require_unique(self.other_types, "other chart type")
        if set(self.other_types) & {"curve", "scatter", "bar", "cuver", "line"}:
            raise ValueError("supported families belong in types; canonical spelling is curve")
        if self.complete and not self.types and not self.other_types:
            raise ValueError("a complete empty inventory must instead identify non_chart or an other type")
        return self


class Color(StrictModel):
    description: Text | None = Field(description="Visual description; not printed raw text.")
    rgb_hint: Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")] | None = Field(
        description="Optional approximate RGB hint. Null is not black. Host stores provenance."
    )


class ComponentProvenance(StrictModel):
    source: Literal["iseg"]
    predicted_entry_id: LocalId
    group_id: PhysicalId
    child_id: PhysicalId


class ComponentBase(StrictModel):
    component_id: PhysicalId
    subseries_id: PhysicalId = Field(description="Unique local identity of this independently measured component, including same-family components within one legend series.")
    provenance: ComponentProvenance
    color: Color
    style_note: Text | None = None


    @model_validator(mode="after")
    def physical_identity(self):
        if self.component_id != self.provenance.child_id or self.subseries_id != self.provenance.child_id:
            raise ValueError("Host component and subseries identities must equal the ISeg child identity")
        return self


class Curve(ComponentBase):
    type: Literal["curve"]
    line_style: Literal["solid", "dash", "dot", "dashdot", "other", "unknown"]


class Marker(StrictModel):
    shape: Literal["circle", "square", "triangle", "diamond", "x", "plus", "other", "unknown"]
    filled: bool | None


class Scatter(ComponentBase):
    type: Literal["scatter"]
    marker: Marker


class Bar(ComponentBase):
    type: Literal["bar"]
    orientation: Literal["vertical", "horizontal", "unknown"]
    arrangement: Literal["simple", "grouped", "stacked", "grouped_stacked", "overlaid", "unknown"]


Component = Annotated[Union[Curve, Scatter, Bar], Field(discriminator="type")]


class Series(StrictModel):
    """Legend identity whose components are independently measured subseries."""
    series_id: LocalId
    predicted_entry_id: LocalId
    components: list[Component]

    @model_validator(mode="after")
    def physical_ownership(self):
        if self.series_id != self.predicted_entry_id:
            raise ValueError("Host series identity must derive from its ISeg entry")
        if any(c.provenance.predicted_entry_id != self.predicted_entry_id for c in self.components):
            raise ValueError("Host series cannot own another predicted entry's child")
        return self


class SeriesResolved(StrictModel):
    status: Literal["resolved"]
    series_ids: Annotated[list[LocalId], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_targets(self):
        require_unique(self.series_ids, "series binding target")
        return self


class UnknownBinding(StrictModel):
    status: Literal["unknown"]


SeriesBinding = Annotated[Union[SeriesResolved, UnknownBinding], Field(discriminator="status")]


class LegendEntry(StrictModel):
    entry_id: LocalId
    text: Text | None
    label_role: Literal["series"]
    binding: SeriesBinding

    @model_validator(mode="after")
    def observed_label_state(self):
        if isinstance(self.binding, SeriesResolved) != (self.text is not None):
            raise ValueError("Only a uniquely observed legend label has text and a resolved Host series")
        return self


class Legend(StrictModel):
    entries: list[LegendEntry]
    series: list[Series]
    complete: bool
    issues: list[Issue] = Field(default_factory=list)

    @model_validator(mode="after")
    def identities(self):
        sids = [s.series_id for s in self.series]
        eids = [e.entry_id for e in self.entries]
        cids = [c.component_id for s in self.series for c in s.components]
        require_unique(sids, "series_id")
        require_unique([s.predicted_entry_id for s in self.series], "series predicted entry")
        if set(eids) != {s.predicted_entry_id for s in self.series}:
            raise ValueError("Host legend must preserve every predicted entry and its physical series")
        require_unique(eids, "entry_id")
        require_unique(cids, "component_id")
        require_unique([c.subseries_id for c in self.all_components()], "subseries_id")
        series_labels = {}
        for e in self.entries:
            b = e.binding
            targets = b.series_ids if isinstance(b, SeriesResolved) else []
            if not set(targets).issubset(set(sids)):
                raise ValueError("legend entry references an unknown series")
            if isinstance(b, SeriesResolved) and b.series_ids != [e.entry_id]:
                raise ValueError("Host legend entry cannot bind another predicted entry's series")
            if e.label_role == "series" and isinstance(b, SeriesResolved):
                if len(b.series_ids) != 1:
                    raise ValueError("a resolved series label requires exactly one series")
                sid = b.series_ids[0]
                if sid in series_labels:
                    raise ValueError("different series-label entries cannot resolve to the same series")
                series_labels[sid] = e.entry_id
        return self

    def all_components(self):
        return [c for s in self.series for c in s.components]


class CategoryGroup(StrictModel):
    text: Text | None
    level: Annotated[int, Field(ge=1)]
    tick_indices: Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1)] | None


class Axis(StrictModel):
    axis_id: LocalId
    dimension: Literal["x", "y"]
    side: Literal["bottom", "top", "left", "right", "interior", "unknown"]
    title: Text | None
    unit_raw: Text | None
    scale_type: Literal["linear", "log", "symlog", "categorical", "other", "unknown"]
    increasing_towards: Literal["right", "left", "up", "down", "unknown"] = Field(
        description="Screen direction along which this axis's values increase, read from the printed axis itself. "
                    "x is right or left, y is up or down, unknown when the axis carries no readable value order. "
                    "Disagreement with the direction derived from printed labels is recorded as advisory evidence.")
    tick_labels_order: Literal["left_to_right", "top_to_bottom"] = Field(
        description="Mandatory screen order: x left_to_right, y top_to_bottom, including inverted and categorical axes. Never sort by numeric value.")
    tick_labels: list[Text | None] = Field(description="Printed label slots, in the declared tick_labels_order. Null preserves an unreadable slot.")
    sequence_complete: bool
    annotations: list[Text | None] = Field(description="Independent printed scale/multiplier/offset/unit notes. Null preserves a visible but unreadable note.")
    category_groups: list[CategoryGroup] = Field(default_factory=list)

    @model_validator(mode="after")
    def category_references(self):
        if self.dimension == "x" and self.side in {"left", "right"}:
            raise ValueError("x-axis cannot be assigned the left/right side role")
        if self.dimension == "y" and self.side in {"top", "bottom"}:
            raise ValueError("y-axis cannot be assigned the top/bottom side role")
        allowed = {"right", "left", "unknown"} if self.dimension == "x" else {"up", "down", "unknown"}
        if self.increasing_towards not in allowed:
            raise ValueError(f"{self.dimension}-axis value direction must be one of {sorted(allowed)}")
        orders = {"left_to_right"} if self.dimension == "x" else {"top_to_bottom"}
        if self.tick_labels_order not in orders:
            raise ValueError(f"{self.dimension}-axis label order must be one of {sorted(orders)}")
        for g in self.category_groups:
            if g.tick_indices is not None:
                require_unique(g.tick_indices, "category tick index")
                if g.tick_indices != sorted(g.tick_indices) or max(g.tick_indices) >= len(self.tick_labels):
                    raise ValueError("category tick indices must be ordered references to observed label slots")
        return self


class CoordinateSystem(StrictModel):
    coordinate_id: LocalId
    x_axis_id: LocalId | None
    y_axis_id: LocalId | None

    @model_validator(mode="after")
    def at_least_one_axis(self):
        if self.x_axis_id is None and self.y_axis_id is None:
            raise ValueError("without any observed axis, retain unknown binding instead of a fabricated coordinate pair")
        return self


class CoordinateResolved(StrictModel):
    status: Literal["resolved"]
    coordinate_id: LocalId


class CoordinateAmbiguous(StrictModel):
    status: Literal["ambiguous"]
    candidate_coordinate_ids: Annotated[list[LocalId], Field(min_length=2)]

    @model_validator(mode="after")
    def unique_candidates(self):
        require_unique(self.candidate_coordinate_ids, "coordinate candidate")
        return self


CoordinateBinding = Annotated[Union[CoordinateResolved, CoordinateAmbiguous, UnknownBinding], Field(discriminator="status")]


class ComponentBinding(StrictModel):
    component_id: PhysicalId
    binding: CoordinateBinding


class UnassignedAnnotation(StrictModel):
    text: Text | None
    candidate_axis_ids: list[LocalId] = Field(default_factory=list)

    @model_validator(mode="after")
    def alternative_axes(self):
        require_unique(self.candidate_axis_ids, "annotation axis candidate")
        if self.candidate_axis_ids and len(self.candidate_axis_ids) < 2:
            raise ValueError("use a known axis.annotations field for one established owner, otherwise zero or at least two candidates")
        return self


class CoordinateObservation(StrictModel):
    axes: list[Axis]
    systems: list[CoordinateSystem]
    unassigned_annotations: list[UnassignedAnnotation] = Field(default_factory=list)
    complete: bool
    issues: list[Issue] = Field(default_factory=list)

    @model_validator(mode="after")
    def references(self):
        require_unique([a.axis_id for a in self.axes], "axis_id")
        require_unique([s.coordinate_id for s in self.systems], "coordinate_id")
        require_unique([(s.x_axis_id, s.y_axis_id) for s in self.systems], "coordinate axis pair")
        axes = {a.axis_id: a for a in self.axes}
        for annotation in self.unassigned_annotations:
            if not set(annotation.candidate_axis_ids).issubset(set(axes)):
                raise ValueError("annotation references an unknown candidate axis")
        for s in self.systems:
            for dim, aid in (("x", s.x_axis_id), ("y", s.y_axis_id)):
                if aid is not None and (aid not in axes or axes[aid].dimension != dim):
                    raise ValueError(f"invalid {dim}-axis reference {aid}")
        return self


class ReviewedTick(StrictModel):
    position: float = Field(allow_inf_nan=False)
    status: Literal['anchor', 'extra', 'uncertain', 'unused']
    text: Text
    source_index: Annotated[int, Field(ge=0)] | None
    confidence: Literal['high', 'medium', 'low'] | None = None

    @model_validator(mode='after')
    def slot_value(self):
        if self.status == 'anchor' and self.text.lower() == 'nan':
            raise ValueError('A tick anchor must have readable text')
        if self.status == 'anchor' and self.confidence == 'low':
            raise ValueError('Low-confidence tick readings cannot serve as anchors')
        if self.status != 'anchor' and (self.text != 'nan' or self.source_index is not None):
            raise ValueError('Ignored tick slots require the nan placeholder and no source index')
        return self


class TickAudit(StrictModel):
    status: Literal['reviewed', 'failed']
    original_labels: list[Text | None]
    slots: list[ReviewedTick]
    missing_source_indices: list[Annotated[int, Field(ge=0)]]

    @model_validator(mode='after')
    def references(self):
        positions = [s.position for s in self.slots]
        matched = [s.source_index for s in self.slots if s.source_index is not None]
        missing = self.missing_source_indices
        if positions != sorted(set(positions)) or matched != sorted(set(matched)):
            raise ValueError('Reviewed tick anchors must preserve physical and original reading order')
        if len(missing) != len(set(missing)) or set(matched) & set(missing):
            raise ValueError('Original tick cannot be both missing and anchored')
        if any(i >= len(self.original_labels) for i in matched + missing):
            raise ValueError('Original tick index outside the input inventory')
        if self.status == 'failed' and (any(s.status != 'uncertain' for s in self.slots) or missing):
            raise ValueError('Failed tick audit cannot certify anchors or missing labels')
        return self


class ReviewedAxis(Axis):
    tick_audit: TickAudit | None = None
    category_unit: bool = False

    @model_validator(mode='after')
    def routed_tick_labels(self):
        audit = self.tick_audit
        if self.category_unit and not (self.dimension == 'x' and self.scale_type == 'categorical'
                                       and audit and audit.status == 'reviewed'):
            raise ValueError('A category-unit declaration requires a reviewed categorical x axis')
        if audit and self.scale_type == 'categorical':
            if self.tick_labels != audit.original_labels or any(
                s.status == 'anchor' and (s.source_index is None or s.text != self.tick_labels[s.source_index])
                for s in audit.slots
            ):
                raise ValueError('Category anchor must reference the ordered original category')
        elif audit and self.tick_labels != [s.text for s in audit.slots]:
            raise ValueError('Routed numeric labels must match reviewed physical slots')
        return self


class Coordinate(CoordinateObservation):
    """Host-derived component ownership; VLM observes axes/systems only."""
    axes: list[ReviewedAxis]
    bindings: list[ComponentBinding]

    @model_validator(mode="after")
    def component_references(self):
        require_unique([b.component_id for b in self.bindings], "component binding")
        systems = {s.coordinate_id for s in self.systems}
        for item in self.bindings:
            b = item.binding
            targets = [b.coordinate_id] if isinstance(b, CoordinateResolved) else (
                b.candidate_coordinate_ids if isinstance(b, CoordinateAmbiguous) else []
            )
            if not set(targets).issubset(systems):
                raise ValueError("binding references an unknown coordinate system")
        return self


class ChartTypeResponse(Envelope):
    chart_type: ChartType


class Layout(StrictModel):
    layout_type: Literal['single','inset','subplot','non_chart','unknown']
    complete: bool
    issues: list[Issue] = Field(default_factory=list)

    @model_validator(mode='after')
    def confirmed_layout(self):
        if self.layout_type=='unknown' and self.complete:
            raise ValueError('unknown layout cannot be complete')
        return self


class LayoutResponse(Envelope):
    layout: Layout


class CoordinateResponse(Envelope):
    coordinate: CoordinateObservation


class SemanticRecord(Envelope):
    chart_type: ChartType
    legend: Legend
    coordinate: Coordinate

    @model_validator(mode="after")
    def cross_task_references(self):
        components = {c.component_id: c for c in self.legend.all_components()}
        if {b.component_id for b in self.coordinate.bindings} != set(components):
            raise ValueError("coordinate bindings must cover every committed component exactly once; unknown is valid")
        return self


MODELS = {
    "layout": LayoutResponse,
    "chart_type": ChartTypeResponse,
    "coordinate": CoordinateResponse,
    "semantic_record": SemanticRecord,
}


def resolve_pointer(body, pointer):
    current = body
    if pointer:
        for part in pointer.split("/")[1:]:
            if re.search(r"~(?![01])", part):
                raise ValueError("invalid JSON Pointer escape")
            key = part.replace("~1", "/").replace("~0", "~")
            if isinstance(current, list):
                if re.fullmatch(r"0|[1-9][0-9]*", key) is None:
                    raise ValueError("array index must be a canonical nonnegative JSON Pointer index")
                current = current[int(key)]
            else:
                current = current[key]
    return current


def validate(task: str, obj: dict, expected_ids: dict | None = None):
    """Validate one response. Context is required for actual request/response binding checks."""
    model = MODELS[task].model_validate(obj)
    if expected_ids:
        for key in ("images_id", "image_son_id"):
            if key in expected_ids and getattr(model, key, None) != expected_ids[key]:
                raise ValueError(f"response {key} does not match its request")
    bodies = [obj[k] for k in ("layout", "chart_type", "legend", "coordinate") if k in obj]
    for body in bodies:
        for issue in body.get("issues", []):
            try:
                resolve_pointer(body, issue["path"])
            except (KeyError, IndexError, TypeError, ValueError) as e:
                raise ValueError(f"issue path does not exist: {issue['path']}") from e
    return model


def export_schemas(directory: Path):
    """Write every shipped schema from its contract class.

    The three observation/composition schemas carry the v5 task envelope; the
    binding schemas are the exact model schemas the release pins, so a contract
    change is one command away from the shipped files instead of a hand edit.
    """
    from .bindings import Association, InstanceBinding, LegendBinding, SymbolObservationResponse
    directory.mkdir(parents=True, exist_ok=True)
    for task, model in MODELS.items():
        schema = model.model_json_schema()
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = f"urn:f2d:vlm:{VERSION.rsplit(chr(46), 1)[-1]}:{task}"
        schema["description"] = "F2D VLM v5 observation and Host composition contract. Use semantic.validate for cross-reference/identity checks in addition to JSON Schema validation."
        (directory / f"{task}.schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    binding = {'association': Association, 'legend_binding': LegendBinding,
               'instance_binding': InstanceBinding, 'symbol_observation': SymbolObservationResponse}
    for name, model in binding.items():
        (directory / f"{name}.schema.json").write_text(
            json.dumps(model.model_json_schema(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sorted(f"{name}.schema.json" for name in (*MODELS, *binding))

