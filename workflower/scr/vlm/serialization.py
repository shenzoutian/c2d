"""Causal object order shared by decoding and final SFT answer serialization.

Canonical hashes remain sorted JSON elsewhere. This module controls generation
order only: observations precede interpretation, and identities precede grouping.
"""
from copy import deepcopy


def ordered_keys(mapping, *, coordinate_task=False):
    keys=set(mapping)
    if 'schema_version' in keys:
        priority=['schema_version','images_id','image_son_id','layout','chart_type','legend','coordinate','issues']
    elif {'series','entries'}<=keys:
        priority=['entries','series','complete','issues']
    elif {'axes','systems'}<=keys:
        priority=['axes','systems','bindings','unassigned_annotations','complete','issues']
    elif {'type','component_id'}<=keys:
        priority=['type','component_id','subseries_id','provenance','color','line_style','marker','orientation','arrangement','style_note']
    elif {'status','observed_text','uniqueness','candidate_texts'}<=keys:
        priority=['observed_text','candidate_texts','color','reason','uniqueness','status']
    elif {'slots','missing_source_indices','category_unit'}<=keys:
        priority=['slots','missing_source_indices','category_unit']
    elif keys and all(k.startswith('slot_') and k[5:].isdecimal() for k in keys):
        priority=sorted(keys, key=lambda k:int(k[5:]))
    elif {'status','text','confidence'}<=keys or {'status','text','source_index'}<=keys:
        priority=['status','text','confidence','source_index']
    elif keys=={'text','confidence'}:
        priority=['text','confidence']
    elif 'status' in keys:
        priority=['status','series_ids','coordinate_id','candidate_coordinate_ids']
    elif 'axis_id' in keys:
        priority=(['axis_id','dimension','side','tick_labels_order','tick_labels','sequence_complete','title','unit_raw','annotations','category_groups','scale_type','increasing_towards']
            if coordinate_task else
            ['axis_id','dimension','side','title','unit_raw','scale_type','increasing_towards','tick_labels_order','tick_labels','sequence_complete','annotations','category_groups'])
    elif 'coordinate_id' in keys:
        priority=['coordinate_id','x_axis_id','y_axis_id']
    elif 'series_id' in keys:priority=['series_id','predicted_entry_id','components']
    elif 'entry_id' in keys:priority=['entry_id','text','label_role','binding']
    elif 'component_id' in keys:priority=['component_id','binding']
    elif {'types','other_types'}<=keys:priority=['types','other_types','complete','issues']
    else:priority=[]
    return [k for k in [*priority,*sorted(keys-set(priority))] if k in keys]


def ordered_response(value):
    coordinate_task=isinstance(value,dict) and 'coordinate' in value
    def walk(item):
        if isinstance(item,dict):return {k:walk(item[k]) for k in ordered_keys(item,coordinate_task=coordinate_task)}
        if isinstance(item,list):return [walk(child) for child in item]
        return item
    return walk(value)


def ordered_schema(schema):
    schema=deepcopy(schema)
    coordinate_task='coordinate' in schema.get('properties',{})
    def walk(value):
        if isinstance(value,dict):
            if 'properties' in value:
                props=value['properties']
                value['properties']={k:props[k] for k in ordered_keys(props,coordinate_task=coordinate_task)}
            for child in value.values():walk(child)
        elif isinstance(value,list):
            for child in value:walk(child)
    walk(schema)
    return schema
