"""Frozen legend observations and program-derived ISeg graph identities."""
from copy import deepcopy
from typing import Literal
from pydantic import ConfigDict, Field, model_validator
from .boundaries import Contract
from .semantic import Color

KINDS=('curve','scatter','bar')
IDENTITY_FIELDS=('entry_id','series_id','component_id','subseries_id','coordinate_id')
STATES=Literal['resolved','ambiguous','unreadable','unassigned']


def _observation_schema(schema):
    original=deepcopy(schema);branches=[]
    for status,uniqueness in [('readable','unique'),('unreadable','none'),('unassigned','none'),('unassigned','ambiguous')]:
        branch=deepcopy(original)
        branch['properties']['status']={'type':'string','const':status}
        branch['properties']['uniqueness']={'type':'string','const':uniqueness}
        branch['properties']['observed_text']=(dict(type='string',minLength=1,pattern=r'\S')
            if status=='readable' else dict(type='null'))
        branch['properties']['candidate_texts'].update(minItems=2 if uniqueness=='ambiguous' else 0)
        if uniqueness!='ambiguous':branch['properties']['candidate_texts']['maxItems']=0
        branches.append(branch)
    schema.clear();schema.update(title='SymbolObservation',anyOf=branches)


class SymbolObservation(Contract):
    """One local symbol's visible label; ambiguity cannot establish a series."""
    model_config=ConfigDict(json_schema_extra=_observation_schema)
    observed_text: str | None
    candidate_texts: list[str] = Field(description="Distinct visible alternatives only; never semantic identities.")
    color: Color
    reason: str | None
    uniqueness: Literal['unique','ambiguous','none']
    status: Literal['readable','unreadable','unassigned']

    @model_validator(mode='after')
    def state(self):
        normalized=[' '.join(text.split()) for text in self.candidate_texts]
        if any(not text for text in normalized) or len(set(normalized))!=len(normalized):
            raise ValueError('Candidate texts must be nonempty and distinct after whitespace normalization')
        if self.status=='readable':
            if self.uniqueness!='unique' or self.candidate_texts or not isinstance(self.observed_text,str) or not self.observed_text.strip():
                raise ValueError('Readable symbol observation requires one unique label and no alternatives')
        elif self.observed_text is not None:
            raise ValueError('Unreadable or unassigned symbol observation text must be null')
        elif self.uniqueness=='ambiguous':
            if self.status!='unassigned' or len(self.candidate_texts)<2:
                raise ValueError('Ambiguous symbol observation requires unassigned status and multiple visible labels')
        elif self.uniqueness!='none' or self.candidate_texts:
            raise ValueError('Observation without a unique label or alternatives requires uniqueness none')
        return self


class SymbolObservationResponse(Contract):
    observation: SymbolObservation


class LegendIdentity(Contract):
    entry_id: str = Field(min_length=1)
    series_id: str = Field(min_length=1)


class BindingIdentity(LegendIdentity):
    component_id: str = Field(min_length=1)
    subseries_id: str = Field(min_length=1)
    coordinate_id: str = Field(min_length=1)


def _state(instance,fields):
    values=[getattr(instance,k) for k in fields]
    if instance.status=='resolved':
        if not all(isinstance(v,str) and v.strip() for v in values):
            raise ValueError('Resolved binding requires every semantic identity')
        if not isinstance(instance.observed_text,str) or not instance.observed_text.strip():
            raise ValueError('Resolved binding requires observed legend text')
    elif any(v is not None for v in values):
        raise ValueError('Unresolved binding identities must all be null')
    refs=[tuple(getattr(c,k) for k in fields) for c in instance.candidates]
    if len(refs)!=len(set(refs)):raise ValueError('Duplicate binding candidates')
    if instance.status!='ambiguous' and refs:raise ValueError('Only ambiguous binding carries candidates')
    if instance.status=='unreadable' and instance.observed_text is not None:
        raise ValueError('Unreadable binding text must be null')


class LegendBinding(Contract):
    predicted_entry_id: str = Field(min_length=1)
    status: STATES
    entry_id: str | None
    series_id: str | None
    observed_text: str | None
    candidates: list[LegendIdentity]
    reason: str | None

    @model_validator(mode='after')
    def state(self):
        _state(self,('entry_id','series_id'));return self


class InstanceBinding(Contract):
    target_id: str = Field(min_length=1)
    status: STATES
    entry_id: str | None
    series_id: str | None
    component_id: str | None
    subseries_id: str | None
    coordinate_id: str | None
    observed_text: str | None
    candidates: list[BindingIdentity]
    reason: str | None
    legend_binding: LegendBinding

    @model_validator(mode='after')
    def state(self):
        _state(self,IDENTITY_FIELDS)
        legend=self.legend_binding
        if self.observed_text!=legend.observed_text:raise ValueError('Instance changed frozen legend text')
        if self.status=='resolved':
            if legend.status!='resolved' or (self.entry_id,self.series_id)!=(legend.entry_id,legend.series_id):
                raise ValueError('Resolved instance requires its resolved parent legend identity')
        if self.status=='ambiguous' and legend.status not in ('resolved','ambiguous'):
            raise ValueError('Ambiguous instance requires a known or ambiguous parent legend')
        allowed=({(legend.entry_id,legend.series_id)} if legend.status=='resolved' else
            {(c.entry_id,c.series_id) for c in legend.candidates})
        if any((c.entry_id,c.series_id) not in allowed for c in self.candidates):
            raise ValueError('Instance candidates cannot change parent legend identity')
        return self


class Association(Contract):
    target_id: str
    group_id: str
    child_id: str | None
    kind: Literal['curve','scatter','bar']
    entry_id: str | None
    series_id: str | None
    component_id: str | None
    subseries_id: str | None
    coordinate_id: str | None
    status: STATES
    evidence: dict

    @model_validator(mode='after')
    def state(self):
        values=[getattr(self,k) for k in IDENTITY_FIELDS]
        if self.status=='resolved' and (not all(values) or self.child_id is None):
            raise ValueError('Resolved measurement association needs a child and all identities')
        if self.status!='resolved' and any(v is not None for v in values):
            raise ValueError('Unresolved association cannot claim identities')
        if self.target_id != (self.child_id or self.group_id):raise ValueError('Target identity mismatch')
        return self


def allowed_identities(semantic,kind):
    """Explicit semantic graph edges only; never invent unknown coordinates."""
    systems={s['coordinate_id'] for s in semantic['coordinate']['systems']}
    coordinates={b['component_id']:b['binding'] for b in semantic['coordinate']['bindings']}
    identities={}
    for entry in semantic['legend']['entries']:
        for series in semantic['legend']['series']:
            if series.get('predicted_entry_id') != entry['entry_id']:continue
            for component in series['components']:
                if component['type']!=kind:continue
                binding=coordinates.get(component['component_id'],{'status':'unknown'})
                coords=([binding['coordinate_id']] if binding['status']=='resolved' else
                    binding.get('candidate_coordinate_ids',[]) if binding['status']=='ambiguous' else [])
                for coordinate in coords:
                    if coordinate not in systems:continue
                    item=dict(entry_id=entry['entry_id'],series_id=series['series_id'],
                        component_id=component['component_id'],subseries_id=component['subseries_id'],coordinate_id=coordinate)
                    identities[tuple(item[k] for k in IDENTITY_FIELDS)]=item
    return [identities[key] for key in sorted(identities)]


def resolve_legend_binding(predicted_entry_id,observation_receipt,semantic):
    """Bind the same predicted entry once, using its frozen local observation."""
    result=dict(predicted_entry_id=predicted_entry_id,status='unassigned',entry_id=None,series_id=None,
        observed_text=None,candidates=[],reason=None)
    if not isinstance(observation_receipt,dict):raise ValueError('Invalid symbol observation receipt')
    entries=[entry for entry in semantic['legend']['entries'] if entry['entry_id']==predicted_entry_id]
    series=[series for series in semantic['legend']['series'] if series['predicted_entry_id']==predicted_entry_id]
    if len(entries)!=1 or len(series)!=1:raise ValueError('Host legend must preserve one series per predicted entry')
    entry,series=entries[0],series[0]
    if series['series_id']!=predicted_entry_id:raise ValueError('Host series identity changed predicted entry')
    if 'error' in observation_receipt:
        if ('observation' in observation_receipt or not isinstance(observation_receipt['error'],str)
                or not observation_receipt['error'].strip()):
            raise ValueError('Failed symbol observation requires only an explicit error')
        if entry['text'] is not None or entry['binding']!={'status':'unknown'}:
            raise ValueError('Failed local observation cannot establish a Host label')
        result['reason']=observation_receipt['error']
        return LegendBinding.model_validate(result).model_dump()
    if 'observation' not in observation_receipt:raise ValueError('Symbol observation receipt lacks observation or error')
    observation=SymbolObservation.model_validate(observation_receipt['observation'])
    result['observed_text']=observation.observed_text
    if observation.status!='readable':
        if entry['text'] is not None or entry['binding']!={'status':'unknown'}:
            raise ValueError('Unresolved local observation cannot establish a Host label')
        result.update(status='ambiguous' if observation.uniqueness=='ambiguous' else observation.status,
            reason=observation.reason or 'symbol_'+observation.uniqueness)
        return LegendBinding.model_validate(result).model_dump()
    if entry['text']!=observation.observed_text:raise ValueError('Host entry changed frozen local legend text')
    if (entry['binding']!={'status':'resolved','series_ids':[series['series_id']]}
            or series['series_id']!=predicted_entry_id):
        raise ValueError('Unique local observation requires its own Host physical series')
    result.update(status='resolved',entry_id=predicted_entry_id,series_id=series['series_id'],
        reason='unique_local_observation_iseg_entry')
    return LegendBinding.model_validate(result).model_dump()


def validate_legend_binding(binding,observation_receipt,semantic):
    value=LegendBinding.model_validate(binding)
    expected=resolve_legend_binding(value.predicted_entry_id,observation_receipt,semantic)
    if value.model_dump()!=expected:raise ValueError('Legend binding differs from frozen observation derivation')
    return value


def derive_instance_binding(target,legend_binding,semantic,*,preflight_reason=None):
    """Use exactly this ISeg child and its Host component; never choose by kind."""
    legend=LegendBinding.model_validate(legend_binding)
    if target['predicted_entry_id']!=legend.predicted_entry_id:raise ValueError('Instance parent legend identity changed')
    if target['kind'] not in KINDS:raise ValueError('Unsupported predicted instance kind')
    result=dict(target_id=target['target_id'],status='unassigned',**{k:None for k in IDENTITY_FIELDS},
        observed_text=legend.observed_text,candidates=[],reason=None,legend_binding=legend.model_dump())
    if target['child_id'] is None:preflight_reason='predicted_parent_has_no_children'
    if preflight_reason is not None:
        if not isinstance(preflight_reason,str) or not preflight_reason.strip():raise ValueError('Invalid instance preflight reason')
        result['reason']=preflight_reason
    elif legend.status!='resolved':
        result.update(status=legend.status,reason=legend.reason)
    else:
        series=next((s for s in semantic['legend']['series'] if s['series_id']==legend.series_id),None)
        components=[c for c in series['components'] if c['component_id']==target['child_id']] if series else []
        if len(components)!=1:raise ValueError('Host graph must preserve exactly this ISeg child')
        component=components[0]
        provenance=dict(source='iseg',predicted_entry_id=target['predicted_entry_id'],
            group_id=target['group_id'],child_id=target['child_id'])
        if (component['provenance']!=provenance or component['subseries_id']!=target['child_id']
                or component['type']!=target['kind'] or target['target_id']!=target['child_id']):
            raise ValueError('Host component differs from native ISeg parent/child identity')
        coordinate=next((b['binding'] for b in semantic['coordinate']['bindings']
            if b['component_id']==target['child_id']),{'status':'unknown'})
        edges=[edge for edge in allowed_identities(semantic,target['kind'])
            if edge['entry_id']==legend.entry_id and edge['series_id']==legend.series_id
            and edge['component_id']==target['child_id']]
        if coordinate['status']=='resolved' and len(edges)==1:
            result.update(status='resolved',**edges[0],reason='iseg_child_host_component_unique_coordinate')
        elif coordinate['status']=='ambiguous':
            result.update(status='ambiguous',candidates=edges,reason='component_coordinate_ambiguous')
        else:result['reason']='component_coordinate_unassigned'
    return InstanceBinding.model_validate(result).model_dump()
