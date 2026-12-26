"""Shared HTML escaping, CSV formula sanitization, URL encoding, and table primitives for F2D reports."""
from html import escape
from pathlib import Path
from urllib.parse import quote

REPORT_STYLE = (
    "*{box-sizing:border-box}"
    "body{margin:0;background:#f4f7fb;color:#172033;font:15px/1.65 system-ui,sans-serif}"
    "main{max-width:1700px;margin:auto;padding:32px 28px 80px}"
    "h1{font-size:26px}"
    "h2{margin-top:40px;color:#172554;font-size:20px;border-bottom:2px solid #dce3ed;padding-bottom:6px}"
    "h3{color:#172554}"
    "a,summary{color:#233876}summary{cursor:pointer}"
    "code{background:#f1f5f9;padding:1px 5px;overflow-wrap:anywhere}"
    ".meta,figcaption{font-size:13px;color:#5b6779}"
    ".cards6{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}"
    ".card6,.sample{background:white;border:1px solid #dce3ed;border-radius:12px;padding:16px;margin:12px 0}"
    ".card6 strong{display:block;font-size:28px;color:#2457d6}"
    ".scroll{overflow:auto}"
    "table{width:100%;border-collapse:collapse;background:white;margin:12px 0;font-size:13px}"
    "td,th{border:1px solid #dce3ed;padding:7px 10px;text-align:left;vertical-align:top;overflow-wrap:anywhere}"
    "th{background:#edf2ff;color:#233876}"
    "figure{margin:0}img{width:100%;object-fit:contain;max-height:350px}.original{max-width:500px}"
    ".mask-subplots{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px}"
    ".mask-subplots figure{background:#fafbfc;border:1px solid #dce3ed;padding:6px}"
    ".mask-subplots img{max-height:210px}"
    "pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:320px;overflow:auto}"
    "details{margin:8px 0}"
    "@media(max-width:750px){main{padding:14px}.cards6{grid-template-columns:repeat(2,1fr)}}"
)


def csv_safe(value):
    """Prevent spreadsheet formula injection on leading =, +, -, @ characters."""
    if isinstance(value, str) and value.startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def relative_url(path, root) -> str:
    """Return URL-quoted POSIX relative path inside report root."""
    relative = Path(path).resolve().relative_to(Path(root).resolve())
    return quote(relative.as_posix(), safe='/')


def fmt_cell(value) -> str:
    if value is None:
        return 'N/A'
    if isinstance(value, float):
        return f'{value:.5g}'
    return escape(str(value))


def html_link(path, root, caption) -> str:
    return f'<a href="{relative_url(path, root)}">{escape(str(caption))}</a>'


def html_figure(path, root, caption) -> str:
    url = relative_url(path, root)
    text = escape(str(caption))
    return f'<figure><figcaption>{text}</figcaption><a href="{url}"><img loading="lazy" src="{url}" alt="{text}"></a></figure>'


def html_table(headers, rows) -> str:
    first = ''.join(f'<th>{escape(str(name))}</th>' for name in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{fmt_cell(cell)}</td>' for cell in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{first}</tr></thead><tbody>{body}</tbody></table></div>'
