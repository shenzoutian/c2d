"""One non-spatial message contract for data, evaluation and inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scr.route.contracts.semantic import VERSION, ChartType, validate
from .serialization import ordered_response

ROOT = Path(__file__).parent
from .release import TASKS


def system_prompt(release=None):
    return release.prompts['system'] if release else (ROOT/'prompts/system.txt').read_text(encoding='utf-8').strip()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True, allow_nan=False)


def serialize_response(value):
    """Match the deployed fixed-whitespace JSON grammar's answer serialization."""
    return json.dumps(ordered_response(value),ensure_ascii=False,separators=(', ', ': '),allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def identity(images_id, image_son_id=None):
    if not isinstance(images_id, str) or Path(images_id).name != images_id or '\\' in images_id:
        raise ValueError('images_id must be the exact basename, not a path')
    # Reuse the actual strict envelope validator, including short-ID syntax.
    validate('chart_type', dict(schema_version=VERSION, images_id=images_id,
             image_son_id=image_son_id, chart_type=dict(types=[], other_types=[], complete=False)))
    return dict(images_id=images_id, image_son_id=image_son_id)


def build_user_text(task, *, images_id, image_son_id=None, context=None, release=None):
    if task not in TASKS:
        raise ValueError('not a supported observation task: ' + str(task))
    ids = identity(images_id, image_son_id)
    context = context or {}
    allowed = {'layout':set(), 'chart_type': set(), 'coordinate': {'chart_type'}}[task]
    if set(context) != allowed:
        raise ValueError(f'{task} requires exactly context keys {sorted(allowed)}')
    if task == 'coordinate':
        ChartType.model_validate(context['chart_type'])
    prompt = release.prompts[task] if release else (ROOT / 'prompts' / f'{task}.txt').read_text(encoding='utf-8').strip()
    text = prompt + '\n\nHOST_CONTEXT_JSON:\n' + canonical(ids)
    if context:
        text += '\n\nCOMMITTED_CONTEXT_JSON:\n' + canonical(context)
    if task=='coordinate':
        text += ('\n\n执行前最后核对：只根据当前图的实际文字槽转录。先读y轴，'
                 'tick_labels[0]必须是屏幕最上方实际印出的那个标签，不是数值最小的标签；'
                 '之后沿屏幕向下逐槽抄写，再读x轴从左到右。数值升降由图像决定。'
                 '不把x轴的0或其他标签抄到y轴，不补零、不补端点、不补等差数列。'
                 '完成原文转录后才组合systems；不输出实例身份或component bindings。')
    return text


def build_messages(task, image_path, *, response=None, **kwargs):
    text = build_user_text(task, **kwargs)
    messages = [{'role':'system','content':system_prompt(kwargs.get('release'))},
        {'role': 'user', 'content': [
        {'type': 'image', 'image': str(Path(image_path).resolve())},
        {'type': 'text', 'text': text}]}]
    if response is not None:
        validate(task, response, identity(kwargs['images_id'], kwargs.get('image_son_id')))
        messages.append({'role': 'assistant', 'content': serialize_response(response)})
    return messages


def verify_contract():
    from .release import verify_release
    return verify_release()
