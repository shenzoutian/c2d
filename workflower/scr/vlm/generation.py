"""Compile existing Host invariants into the generation schema, without GT.

The canonical output schemas/validators are unchanged. These constraints avoid
letting the decoder generate combinations the canonical Host already rejects.
"""
from copy import deepcopy
from itertools import permutations


def unique_family_choices(original):
    """Exact finite enumeration of the existing Host uniqueness invariant.

    Prefix items preserve normal fixed-whitespace array serialization; array
    consts in the installed backend would generate incompatible compact JSON.
    All canonical permutations remain representable, without semantic guesses.
    """
    values=('curve','scatter','bar');branches=[]
    for size in range(4):
        for sequence in permutations(values,size):
            branch=dict(type='array',minItems=size,maxItems=size,items=False)
            if sequence:branch['prefixItems']=[dict(type='string',const=v) for v in sequence]
            branches.append(branch)
    result={k:deepcopy(v) for k,v in original.items() if k not in {'items','prefixItems','anyOf'}}
    result.update(maxItems=3,anyOf=branches)
    return result


def generation_invariants(schema,context=None):
    schema=deepcopy(schema)
    props=schema.get('properties',{})
    context=context or {}
    for key in ('images_id','image_son_id'):
        if key in props and key in context:
            props[key]['const']=context[key]
    defs=schema.get('$defs',{})
    if 'ChartType' in defs:
        properties=defs['ChartType']['properties']
        properties['types']=unique_family_choices(properties['types'])
    if 'Axis' in defs:
        original=defs['Axis'];branches=[]
        for dimension,sides in [('x',['bottom','top','interior','unknown']),('y',['left','right','interior','unknown'])]:
            branch=deepcopy(original)
            branch['properties']['dimension']={'type':'string','const':dimension}
            branch['properties']['side']={'type':'string','enum':sides}
            branches.append(branch)
        defs['Axis']={'anyOf':branches,'title':'Axis'}
    return schema
