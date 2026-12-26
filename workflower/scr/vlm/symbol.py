"""Independent visual text observation, without candidate semantic identities."""
from scr.route.contracts.bindings import SymbolObservationResponse
from scr.route.contracts.semantic import TRACE_PREFIX
from .focus import validate_symbol_focus
from .highlight import validate_symbol_highlight
from .messages import system_prompt


def observe_symbol(client,release,model,focus,highlight):
    """Read native RGB/L context and its derived cue, without candidate identities.

    The HTTP response uses an observation envelope. Source metadata is checked
    locally and never included in model context; no legend graph, candidates,
    target IDs, or other model masks enter this request. The client retains the
    actual image-byte hashes, roles, raw response and validation result in its
    ordinary response trace. This function does not repair generated text.
    """
    if not isinstance(model,str) or not model.strip() or client.max_attempts!=1:
        raise ValueError('Symbol observation requires a model and exactly one attempt')
    sources=focus.get('source_images') if isinstance(focus,dict) else None
    if (not isinstance(sources,list) or len(sources)!=2
            or any(not isinstance(item,dict) for item in sources)
            or [item.get('role') for item in sources]!=['original_rgb','symbol']
            or any(not isinstance(item.get('path'),str) for item in sources)):
        raise ValueError('Symbol observation requires original RGB/symbol source receipts')
    paths=validate_symbol_focus(focus,sources[0]['path'],sources[1]['path'])
    paths.append(validate_symbol_highlight(highlight,focus))
    def check(payload):return SymbolObservationResponse.model_validate(payload)
    result=client.complete_json(paths[0],additional_image_paths=paths[1:],
        image_roles=['symbol_context_rgb','symbol_context_mask','symbol_context_highlight'],image_canvas_groups=[0,0,0],
        system_prompt=system_prompt(release),user_prompt=release.prompts['symbol_observation'],
        model=model,response_schema=SymbolObservationResponse.model_json_schema(),
        response_schema_name=TRACE_PREFIX+'_symbol_observation',response_validator=check,
        max_tokens=768,training_message_format=True)
    if result.get('status')!='ok':
        raise ValueError('symbol observation inference failed: '+str(result.get('error')))
    payload={key:value for key,value in result.items() if key not in {'status','provenance'}}
    return check(payload).observation.model_dump()
