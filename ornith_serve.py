"""ornith-serve: the Ornith-1.5-35B-A3B engine for the GTX 1070 (8 GB, Pascal sm_61) as a local model server.

Any harness or client points at http://127.0.0.1:8000 and talks one of the common wire formats:
  OpenAI     GET /v1/models, POST /v1/chat/completions, POST /v1/completions   (stream or not, tools, reasoning)
  Anthropic  POST /v1/messages, POST /v1/messages/count_tokens                (stream or not, tools, thinking)
  Google     POST /v1beta/models/<id>:generateContent, :streamGenerateContent, :countTokens   (tools, thinking, files)
  Own        GET /, GET /health, GET /ornith/status, POST /ornith/config      (live settings: quality, RAM, languages)

Engine settings (expert RAM, quality mode, context, languages, snapshots) come from the command line or a JSON config file
and can be overridden per request with an extra field "ornith": {"quality": "exact"|"fast"|"turbo", "langs": ...}.

Harnesses resend the whole conversation on every call. The server keeps exact checkpoints of the engine state (DeltaNet
state, conv state, exact attention ring, logits) before the assistant header of every prompt and at the end of a long system
prompt, and only reads in what is new. Conversations it switches away from are parked exactly in RAM (LRU, --park-gb) and,
if enabled, as compressed snapshots on disk (kvsnap, --snapshots), so going back takes seconds instead of a long prefill.
Requests that arrive while one is running are answered at the same time (--agents, multi.py), one token each per pass; what does
not fit waits in a queue.

Threads: HTTP handler threads parse, validate and tokenize requests (own tokenizer copy); one worker thread owns the GPU.
"""
import argparse, collections, copy, hashlib, json, os, queue, re, shutil, sys, threading, time, traceback, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlsplit

__version__ = '2.0.0'
HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL = os.path.join(HERE, 'install.json')               # written by install.py: where the weights live
if os.path.isfile(INSTALL):
    try:
        _inst = json.load(open(INSTALL, encoding='utf-8'))
        for _k, _v in (('ORNITH_MODEL', _inst.get('model_dir')), ('ORNITH_EXPERTS_Q', _inst.get('experts_bin')), ('ORNITH_MTP', _inst.get('predictor'))):
            if _v and not os.environ.get(_k): os.environ[_k] = _v
    except (OSError, ValueError) as _ex:
        print(f'warning: cannot read {INSTALL}: {_ex}', file=sys.stderr)
os.environ.setdefault('KVB', '4')                           # K/V cache of old tokens in 4 bits (8 = as before): half the memory, no measurable loss
ENGINE_DIR = os.environ.get('ORNITH_ENGINE') or os.path.join(HERE, 'engine')
sys.path.insert(0, ENGINE_DIR)
if HERE not in sys.path: sys.path.insert(0, HERE)
import media                                                # video and audio attachments (ffmpeg + speech recognizer)
import multi                                                # parallel requests

MODEL_ID = 'ornith-1.5-35b-a3b'
QUALITY = {'exact': 0.0, 'fast': -0.10, 'turbo': -0.15}   # router mass below which non-VRAM experts are skipped (see README)
QUALITY_ALIAS = {'exakt': 'exact', 'schnell': 'fast'}
LANGS = ('auto', 'all', 'latin')
EFFORT = {'none': 0, 'minimal': 0, 'low': 1024, 'medium': 4096, 'high': -1, 'xhigh': -1, 'max': -1}   # thinking budget, -1 = the server's (--think-budget)
STUCK = '\n\nI have thought long enough. I take the simplest way that can work and check it by trying it out. If something in the task is contradictory or missing, I do not guess: I stop and report exactly that.'   # last words of a think block the server closes
NUDGES = ('\n\n(I have been thinking for a long time. I come to a conclusion now: I finish this thought, write down the decisions I need, and then I act. What is still open I think through at the next step, when I have seen the first results.)\n\n',
          '\n\n(Time to act. In one last line: what do I do right now?)\n\n')   # soft limit: said inside the thinking, which goes on
SUBAGENT = 'You are a subagent spawned by another session.'   # how OpenCode starts the first user message of a subagent
STATUS = {'state': 'starting', 'what': '', 'done': 0, 'total': 0, 'since': time.time()}
MAX_BODY = 256 * 2 ** 20                 # bytes per request body
KEEPALIVE_S = 10                         # streaming: ping while the prompt is read in, so clients do not time out
STEP_MAX = int(os.environ.get("STEP_MAX", "14"))             # pieces up to this length are stepped token by token; above, the prefill fetches only the experts it needs
SYS_KEEP = 8                                                # system prompts kept on the disk
CONFIG_KEYS = ('quality', 'langs', 'ram_gb', 'think', 'temperature', 'max_tokens', 'snap_mode', 'agents', 'takt', 'read_stall', 'read_share', 'read_min', 'verify')
VERIFY = ('off', 'ask', 'always')         # finished work of an agent: no check, ask the user, or always send the subagent `tester`
MAX_AGENTS = 8                           # slots MultiQ can have
SNAP_MODES = ('exact', 'packed')            # disk snapshots: bit-identical, or ~40 % of the size for 1-2 % perplexity


class BadRequest(ValueError):
    """the client's fault: answered with 400 and the message"""


class Cancelled(BadRequest):
    """the client left (or the server closes): what was read so far stays usable"""


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, file=sys.stderr, flush=True)


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]: i += 1
    return i


# control tokens written out as ordinary text (source code about chat formats, for example): kept as text, never as control tokens
_CTRL = re.compile(r'<\|(\w+)\|>')
_MARK = re.compile('(\ue0f0\\w+\ue0f1)')


def _quiet(x):
    """deep copy of messages in which <|name|> inside any text is marked (see Server._ids)"""
    if isinstance(x, str): return _CTRL.sub('\ue0f0\\1\ue0f1', x)
    if isinstance(x, list): return [_quiet(y) for y in x]
    if isinstance(x, dict): return {k: v if k in ('role', 'type', 'image_url', 'image', 'id', 'tool_call_id') else _quiet(v) for k, v in x.items()}
    return x


def ids_hash(ids):
    return hashlib.sha1(json.dumps(list(ids)).encode()).hexdigest()


def _held(s, tag):
    """length of s without a trailing piece that could be the start of tag (held back while streaming)"""
    for j in range(min(len(s), len(tag) - 1), 0, -1):
        if tag.startswith(s[-j:]): return len(s) - j
    return len(s)


# ====================================================================================================== request -> chat
def _text_of(content):
    """OpenAI / Anthropic content (string or list of parts) -> plain text; images are not supported yet"""
    if content is None: return ''
    if isinstance(content, str): return content
    if isinstance(content, dict): content = [content]
    if not isinstance(content, list): raise BadRequest(f'content must be a string or a list of parts, not {type(content).__name__}')
    out = []
    for p in content:
        if isinstance(p, str): out.append(p); continue
        if not isinstance(p, dict): continue
        t = p.get('type')
        if t in ('text', 'input_text', 'output_text'): out.append(p.get('text') or '')
        elif t in ('image', 'image_url', 'input_image'): out.append('[image omitted: this server does not read images yet]')
        elif t == 'tool_result': out.append(_text_of(p.get('content')))
    return '\n'.join(out)


MAX_IMAGE_BYTES = 20 * 2 ** 20


def _image_bytes(ref):
    """OpenAI image_url / Anthropic image source -> raw image bytes (data URL, base64 or http(s) URL)"""
    import base64, urllib.request
    try:
        if isinstance(ref, dict) and ref.get('type') == 'base64': return base64.b64decode(ref.get('data') or '')
        url = ref.get('url') if isinstance(ref, dict) else ref
        if not isinstance(url, str) or not url: raise BadRequest('image without data or url')
        if url.startswith('data:'):
            return base64.b64decode(url.split(',', 1)[1])
        if url.startswith(('http://', 'https://')):
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'ornith-serve'}), timeout=20) as r:
                data = r.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES: raise BadRequest(f'image larger than {MAX_IMAGE_BYTES // 2 ** 20} MB: {url[:80]}')
            return data
        raise BadRequest('image url must be a data: or http(s): URL')
    except BadRequest:
        raise
    except Exception as ex:
        raise BadRequest(f'cannot read image: {type(ex).__name__}: {ex}')


MAX_PDF_PAGES, MAX_PDF_SCANS = 200, 8        # pages read as text / pages without text shown as pictures (~10 s each)
PDF_LOCK = threading.Lock()                 # pdfium is not thread-safe
PDF_CACHE = collections.OrderedDict()       # sha1 -> parts; clients resend the file with every turn


def _pdf_parts(data, name='document.pdf'):
    """PDF bytes -> text parts, plus a picture of every page that has no text layer (scans). Deterministic, so the
    prefix cache still matches on the next turn"""
    key = (hashlib.sha1(data).hexdigest(), name)
    with PDF_LOCK:
        if key in PDF_CACHE: PDF_CACHE.move_to_end(key); return PDF_CACHE[key]
        try:
            import io
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(data)
            total, scans, out = len(pdf), 0, []
            out.append({'type': 'text', 'text': f'[PDF file "{name}", {total} pages]'})
            for i in range(min(total, MAX_PDF_PAGES)):
                page = pdf[i]
                txt = page.get_textpage().get_text_range().replace('\r\n', '\n').strip()
                if txt: out.append({'type': 'text', 'text': f'\n[page {i + 1}]\n{txt}'}); continue
                scans += 1
                if scans > MAX_PDF_SCANS:
                    out.append({'type': 'text', 'text': f'\n[page {i + 1}: no text layer, not shown (only the first {MAX_PDF_SCANS} such pages are)]'}); continue
                buf = io.BytesIO()
                page.render(scale=1240 / max(page.get_width(), 1)).to_pil().convert('RGB').save(buf, 'PNG')
                out += [{'type': 'text', 'text': f'\n[page {i + 1}, picture]\n'}, {'type': 'image', 'image': buf.getvalue()}]
            if total > MAX_PDF_PAGES: out.append({'type': 'text', 'text': f'\n[pages {MAX_PDF_PAGES + 1}-{total} left out]'})
            out.append({'type': 'text', 'text': '\n[end of PDF]\n'})
            pdf.close()
        except Exception as ex:
            raise BadRequest(f'cannot read PDF {name}: {type(ex).__name__}: {ex}')
        PDF_CACHE[key] = out
        while len(PDF_CACHE) > 16: PDF_CACHE.popitem(last=False)
        return out


def _media_parts(data, mime, name=''):
    try: return media.parts(data, mime, name)
    except media.MediaError as ex: raise BadRequest(f'cannot read {"audio" if mime.startswith("audio/") else "video"} file: {ex}')


def _av_part(p):
    """OpenAI input_audio {data, format} / video_url, audio_url, input_video {url: "data:..."} -> parts"""
    t = p['type']
    v = p.get(t) if isinstance(p.get(t), (dict, str)) else p
    ref = v if isinstance(v, str) else v.get('data') or v.get('url') or v.get('video_url') or ''
    mime = ref[5:ref.find(';')] if ref.startswith('data:') else f'audio/{v.get("format") or "wav"}' if t == 'input_audio' else ''
    if ref.startswith(('http://', 'https://', 'file:')): raise BadRequest(f'{t}: send the file itself as a data: URL (base64), not a link')
    return _inline_parts(mime or ('audio/' if 'audio' in t else 'video/'), ref.split(',', 1)[1] if ref.startswith('data:') and ',' in ref else ref)


TEXT_MIMES = ('application/json', 'application/xml', 'application/yaml', 'application/x-yaml', 'application/toml', 'application/javascript', 'application/x-sh')


def _inline_parts(mime, b64, name=''):
    """a file sent as base64 with its MIME type -> parts (image, PDF, audio, video, text)"""
    import base64
    mime = str(mime or '').split(';')[0].strip().lower()
    try: data = base64.b64decode(b64 or '')
    except (ValueError, TypeError) as ex: raise BadRequest(f'cannot read the attached file: {ex}')
    if not data: raise BadRequest('attached file without data')
    if mime.startswith('image/'):
        if len(data) > MAX_IMAGE_BYTES: raise BadRequest(f'image larger than {MAX_IMAGE_BYTES // 2 ** 20} MB')
        return [{'type': 'image', 'image': data}]
    if data[:1024].find(b'%PDF-') >= 0: return _pdf_parts(data, name or 'document.pdf')
    if mime.startswith(('audio/', 'video/')): return _media_parts(data, mime, name)
    if mime.startswith('text/') or mime in TEXT_MIMES: return [{'type': 'text', 'text': (f'[file "{name}"]\n' if name else '') + data.decode('utf-8', 'replace')}]
    raise BadRequest(f'files of type {mime[:80] or "unknown"} are not supported (image, PDF, audio, video and text are)')


def _file_parts(f, name=None):
    """OpenAI file part / Anthropic document source -> parts; PDF, plain text, audio and video"""
    import base64
    f = f if isinstance(f, dict) else {}
    name = f.get('filename') or name or 'document.pdf'
    if f.get('type') == 'text': return [{'type': 'text', 'text': f.get('data') or ''}]
    ref = f.get('file_data') or f.get('data') or ''
    mime = f.get('media_type') or (ref[5:ref.find(';')] if ref.startswith('data:') else '')
    try: data = base64.b64decode(ref.split(',', 1)[1] if ref.startswith('data:') else ref)
    except Exception as ex: raise BadRequest(f'cannot read file {name}: {ex}')
    if data[:1024].find(b'%PDF-') >= 0: return _pdf_parts(data, name)
    if mime.startswith('text/'): return [{'type': 'text', 'text': f'[file "{name}"]\n' + data.decode('utf-8', 'replace')}]
    if mime.startswith(('audio/', 'video/')): return _media_parts(data, mime, f.get('filename') or '')
    raise BadRequest(f'file {name}: only PDF, text, audio and video files are supported')


def _parts(content):
    """message content -> plain string, or a list of text / image parts for the chat template (images as raw bytes)"""
    if content is None or isinstance(content, str): return content or ''
    if isinstance(content, dict): content = [content]
    if not isinstance(content, list): raise BadRequest(f'content must be a string or a list of parts, not {type(content).__name__}')
    out = []
    for p in content:
        if isinstance(p, str): out.append({'type': 'text', 'text': p}); continue
        if not isinstance(p, dict): continue
        t = p.get('type')
        if t in ('text', 'input_text', 'output_text'): out.append({'type': 'text', 'text': p.get('text') or ''})
        elif t in ('image_url', 'input_image'): out.append({'type': 'image', 'image': _image_bytes(p.get('image_url'))})
        elif t == 'image': out.append({'type': 'image', 'image': _image_bytes(p.get('source') or {})})
        elif t in ('file', 'input_file'): out += _file_parts(p.get('file') or p)
        elif t == 'document': out += _file_parts(p.get('source'), p.get('title'))
        elif t == 'tool_result':
            sub = _parts(p.get('content'))
            out += sub if isinstance(sub, list) else [{'type': 'text', 'text': sub}]
        elif t in ('video_url', 'input_video', 'input_audio', 'audio_url'): out += _av_part(p)
        elif t == 'inline': out += _inline_parts(p.get('mime'), p.get('data'), p.get('name') or '')      # from the Google format
    if not any(q['type'] == 'image' for q in out): return '\n'.join(q['text'] for q in out)
    return out


def _images_of(msgs):
    """raw bytes of every image in the order the chat template renders them"""
    return [q['image'] for m in msgs if isinstance(m.get('content'), list) for q in m['content'] if q.get('type') == 'image']


def _args_dict(a):
    if isinstance(a, dict): return a
    try:
        v = json.loads(a or '{}')
        return v if isinstance(v, dict) else {'arguments': v}
    except (ValueError, TypeError):
        return {'arguments': a}


def _check_msgs(msgs):
    if not any(m['role'] == 'user' for m in msgs): raise BadRequest('messages must contain at least one user message')
    for m in msgs:
        if m['role'] not in ('system', 'user', 'assistant', 'tool'): raise BadRequest(f'unknown message role {m["role"]!r}')


def _json_note(rf):
    """OpenAI response_format -> instruction for the system prompt (the engine has no constrained decoding)"""
    if not isinstance(rf, dict): return ''
    if rf.get('type') == 'json_object': return 'Answer with one valid JSON object only, no other text.'
    if rf.get('type') == 'json_schema':
        sch = (rf.get('json_schema') or {}).get('schema') or {}
        return 'Answer with one valid JSON object only, no other text. It must follow this JSON schema:\n' + json.dumps(sch, ensure_ascii=False)
    return ''


def openai_to_chat(body):
    """OpenAI chat request -> (messages in the template's format, tools)"""
    raw = body.get('messages')
    if not isinstance(raw, list) or not raw: raise BadRequest('messages must be a non-empty list')
    system, msgs = [], []
    for m in raw:
        if not isinstance(m, dict) or 'role' not in m: raise BadRequest('every message needs a role')
        role = 'system' if m['role'] == 'developer' else m['role']
        if role == 'system': system.append(_text_of(m.get('content'))); continue   # the template wants one, at the start
        d = {'role': role, 'content': _parts(m.get('content')) if role in ('user', 'tool') else _text_of(m.get('content'))}
        if role == 'assistant':
            rc = m.get('reasoning_content') or m.get('reasoning')
            if isinstance(rc, str): d['reasoning_content'] = rc
            calls = [c for c in (m.get('tool_calls') or []) if isinstance(c, dict) and c.get('function')]
            if calls: d['tool_calls'] = [{'name': c['function'].get('name', ''), 'arguments': _args_dict(c['function'].get('arguments'))} for c in calls]
        msgs.append(d)
    note = _json_note(body.get('response_format'))
    if note: system.append(note)
    if system: msgs.insert(0, {'role': 'system', 'content': '\n\n'.join(s for s in system if s)})
    _check_msgs(msgs)
    tools = [t['function'] if 'function' in t else t for t in (body.get('tools') or []) if isinstance(t, dict) and t.get('type', 'function') == 'function']
    tools = [t for t in tools if t.get('name')]
    if body.get('tool_choice') == 'none': tools = []
    return msgs, tools


def anthropic_to_chat(body):
    """Anthropic messages request -> (messages, tools)"""
    raw = body.get('messages')
    if not isinstance(raw, list) or not raw: raise BadRequest('messages must be a non-empty list')
    msgs = []
    sysm = body.get('system')
    if sysm: msgs.append({'role': 'system', 'content': _text_of(sysm)})
    for m in raw:
        if not isinstance(m, dict) or m.get('role') not in ('user', 'assistant'): raise BadRequest('message roles must be user or assistant')
        c = m.get('content')
        if isinstance(c, str): msgs.append({'role': m['role'], 'content': c}); continue
        if not isinstance(c, list): raise BadRequest('content must be a string or a list of blocks')
        if m['role'] == 'assistant':
            d = {'role': 'assistant', 'content': '', 'tool_calls': []}
            for p in c:
                if not isinstance(p, dict): continue
                if p.get('type') == 'text': d['content'] += p.get('text') or ''
                elif p.get('type') == 'thinking': d['reasoning_content'] = p.get('thinking') or ''
                elif p.get('type') == 'tool_use': d['tool_calls'].append({'name': p.get('name', ''), 'arguments': p.get('input') or {}})
            if not d['tool_calls']: del d['tool_calls']
            msgs.append(d)
        else:                                                     # user: tool results become tool messages, the rest stays user
            rest = []
            for p in c:
                if isinstance(p, dict) and p.get('type') == 'tool_result':
                    res = _parts(p.get('content'))
                    if p.get('is_error'):
                        res = 'Error: ' + res if isinstance(res, str) else [{'type': 'text', 'text': 'Error: '}] + res
                    msgs.append({'role': 'tool', 'content': res})
                else:
                    rest.append(p)
            res = _parts(rest)
            if (isinstance(res, list) and res) or (isinstance(res, str) and res.strip()): msgs.append({'role': 'user', 'content': res})
    _check_msgs(msgs)
    tools = [{'name': t['name'], 'description': t.get('description', ''), 'parameters': t.get('input_schema') or {'type': 'object', 'properties': {}}}
             for t in (body.get('tools') or []) if isinstance(t, dict) and t.get('name')]
    if (body.get('tool_choice') or {}).get('type') == 'none': tools = []
    return msgs, tools


OLLAMA_EFFORT = {True: None, False: 'none', 'low': 'low', 'medium': 'medium', 'high': 'high'}


def ollama_to_openai(body, generate=False):
    """Ollama /api/chat or /api/generate request -> an OpenAI chat body (then the normal path)"""
    o = body.get('options') if isinstance(body.get('options'), dict) else {}
    if generate:
        msgs = []
        if body.get('system'): msgs.append({'role': 'system', 'content': body['system']})
        msgs.append({'role': 'user', 'content': body.get('prompt') or '', 'images': body.get('images') or []})
    else:
        msgs = body.get('messages')
        if not isinstance(msgs, list) or not msgs: raise BadRequest('messages must be a non-empty list')
    out = []
    for m in msgs:
        if not isinstance(m, dict): raise BadRequest('every message must be an object')
        d = {'role': m.get('role'), 'content': m.get('content') or ''}
        if m.get('images'):
            d['content'] = [{'type': 'text', 'text': d['content']}] + [
                {'type': 'image_url', 'image_url': {'url': im if str(im).startswith('data:') else 'data:image/png;base64,' + im}} for im in m['images']]
        if m.get('thinking'): d['reasoning_content'] = m['thinking']
        if m.get('tool_calls'):
            d['tool_calls'] = [{'type': 'function', 'function': {'name': (c.get('function') or {}).get('name', ''),
                                                                 'arguments': (c.get('function') or {}).get('arguments') or {}}} for c in m['tool_calls']]
        out.append(d)
    ob = {'messages': out, 'tools': body.get('tools'), 'temperature': o.get('temperature'), 'top_p': o.get('top_p'), 'top_k': o.get('top_k'),
          'min_p': o.get('min_p'), 'seed': o.get('seed'), 'stop': o.get('stop'), 'max_tokens': o.get('num_predict') if (o.get('num_predict') or 0) > 0 else None,
          'ornith': body.get('ornith')}
    th = body.get('think')
    if th in OLLAMA_EFFORT and OLLAMA_EFFORT[th]: ob['reasoning_effort'] = OLLAMA_EFFORT[th]
    elif th is True: ob['chat_template_kwargs'] = {'enable_thinking': True}
    fmt = body.get('format')
    if fmt == 'json': ob['response_format'] = {'type': 'json_object'}
    elif isinstance(fmt, dict): ob['response_format'] = {'type': 'json_schema', 'json_schema': {'schema': fmt}}
    return {k: v for k, v in ob.items() if v is not None}


G_PATH = re.compile(r'/(?:v1|v1beta|v1alpha)/models/([^/]+):(\w+)$')          # Google: /v1beta/models/<id>:<method>
G_TYPES = {'STRING', 'NUMBER', 'INTEGER', 'BOOLEAN', 'ARRAY', 'OBJECT', 'NULL'}


def _dict(v, what):
    if v is None: return {}
    if not isinstance(v, dict): raise BadRequest(f'{what} must be an object')
    return v


def _list(v, what):
    if v is None: return []
    if isinstance(v, dict): return [v]
    if not isinstance(v, list): raise BadRequest(f'{what} must be a list')
    return v


def _either(d, camel):
    """Google's JSON takes both spellings: inlineData and inline_data"""
    return d[camel] if camel in d else d.get(re.sub('([A-Z])', lambda m: '_' + m.group(1).lower(), camel))


def _g_schema(s):
    """Google's schema dialect ("type": "STRING") -> JSON schema"""
    if isinstance(s, list): return [_g_schema(x) for x in s]
    if not isinstance(s, dict): return s
    return {k: v.lower() if k == 'type' and isinstance(v, str) and v in G_TYPES else _g_schema(v) for k, v in s.items()}


def _g_blob(p):
    """a part with a file in it -> our 'inline' part, else None"""
    if _either(p, 'fileData') is not None: raise BadRequest('fileData is not supported: send the file itself as inlineData')
    d = _either(p, 'inlineData')
    if d is None: return None
    d = _dict(d, 'inlineData')
    return {'type': 'inline', 'mime': _either(d, 'mimeType'), 'data': d.get('data'), 'name': _either(d, 'displayName') or ''}


def _g_result(fr):
    """functionResponse -> content of a tool message; a client may add files (a picture that its read tool opened)"""
    r = fr.get('response')
    if isinstance(r, dict):
        keys = set(r) - {'name'}
        only = next((k for k in ('content', 'output', 'result', 'error') if keys == {k}), None)
        if only: r = ('Error: ' if only == 'error' else '') + (r[only] if isinstance(r[only], str) else json.dumps(r[only], ensure_ascii=False))
    text = r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) if r is not None else ''
    files = [b for b in (_g_blob(p) for p in _list(fr.get('parts'), 'functionResponse.parts') if isinstance(p, dict)) if b]
    return [{'type': 'text', 'text': text}] + files if files else text


def gemini_to_openai(body):
    """Google generateContent request -> an OpenAI chat body (then the normal path, so the prompt and the prefix cache are the same)"""
    msgs, sysm = [], _either(body, 'systemInstruction')
    if sysm:
        parts = [sysm] if isinstance(sysm, str) else _list(_dict(sysm, 'systemInstruction').get('parts'), 'systemInstruction.parts')
        msgs.append({'role': 'system', 'content': [p if isinstance(p, str) else {'type': 'text', 'text': _dict(p, 'part').get('text') or ''} for p in parts]})
    contents = _list(body.get('contents'), 'contents')
    if not contents: raise BadRequest('contents must be a non-empty list')
    for c in contents:
        c = _dict(c, 'every entry of contents')
        role = c.get('role') or 'user'
        if role not in ('user', 'model', 'function', 'tool'): raise BadRequest(f'unknown role {role!r} (user or model)')
        parts = [_dict(p, 'every part') for p in _list(c.get('parts'), 'parts')]
        if role == 'model':
            text = lambda th: ''.join(str(p.get('text') or '') for p in parts if bool(p.get('thought')) == th)
            d = {'role': 'assistant', 'content': text(False)}
            if text(True): d['reasoning_content'] = text(True)
            calls = [_dict(_either(p, 'functionCall'), 'functionCall') for p in parts if _either(p, 'functionCall')]
            if calls: d['tool_calls'] = [{'type': 'function', 'function': {'name': f.get('name') or '', 'arguments': f.get('args') or {}}} for f in calls]
            msgs.append(d); continue
        rest = []
        for p in parts:
            fr = _either(p, 'functionResponse')
            if fr is not None: msgs.append({'role': 'tool', 'content': _g_result(_dict(fr, 'functionResponse'))}); continue
            blob = _g_blob(p)
            if blob: rest.append(blob)
            elif p.get('text') is not None: rest.append({'type': 'text', 'text': str(p['text'])})
        if rest: msgs.append({'role': 'user', 'content': rest})
    g = _dict(_either(body, 'generationConfig'), 'generationConfig')
    fc = _dict(_either(_dict(_either(body, 'toolConfig'), 'toolConfig'), 'functionCallingConfig'), 'functionCallingConfig')
    allowed = _either(fc, 'allowedFunctionNames')
    tools = []
    for t in _list(body.get('tools'), 'tools'):
        for f in _list(_either(_dict(t, 'every tool'), 'functionDeclarations'), 'functionDeclarations'):
            f = _dict(f, 'every function declaration')
            if not f.get('name') or (allowed and f['name'] not in allowed): continue
            js = _either(f, 'parametersJsonSchema')
            tools.append({'type': 'function', 'function': {'name': f['name'], 'description': f.get('description') or '',
                                                           'parameters': js if isinstance(js, dict) else _g_schema(f.get('parameters')) or {'type': 'object', 'properties': {}}}})
    ob = {'messages': msgs, 'tools': tools, 'temperature': g.get('temperature'), 'top_p': _either(g, 'topP'), 'top_k': _either(g, 'topK'), 'seed': g.get('seed'),
          'stop': _either(g, 'stopSequences'), 'max_tokens': _either(g, 'maxOutputTokens'), 'n': _either(g, 'candidateCount'), 'ornith': body.get('ornith')}
    if str(fc.get('mode') or '').upper() == 'NONE': ob['tool_choice'] = 'none'
    tc = _dict(_either(g, 'thinkingConfig'), 'thinkingConfig')
    budget, level = _either(tc, 'thinkingBudget'), str(_either(tc, 'thinkingLevel') or '').lower()
    r = {}
    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int): raise BadRequest('thinkingBudget must be a whole number')
        r = {'enabled': False} if budget == 0 else {'max_tokens': max(-1, budget)}                   # -1 = the model decides
    elif level in EFFORT: r = {'effort': level}
    if _either(tc, 'includeThoughts') is False: r['exclude'] = True
    if r: ob['reasoning'] = r
    if _either(g, 'responseMimeType') == 'application/json':
        sch = _either(g, 'responseJsonSchema') or _g_schema(_either(g, 'responseSchema'))
        ob['response_format'] = {'type': 'json_schema', 'json_schema': {'schema': sch}} if sch else {'type': 'json_object'}
    return {k: v for k, v in ob.items() if v is not None}


def parse_calls(text, tools):
    """complete <tool_call><function=NAME><parameter=P>\\nVALUE\\n</parameter>...</function></tool_call> blocks -> [(name, args)].
    Values are JSON-decoded unless the tool schema says the parameter is a string. A call cut off by max_tokens is dropped
    (a harness would run it with missing arguments)."""
    schema = {t['name']: (t.get('parameters') or {}).get('properties') or {} for t in tools}
    calls = []
    for blk in re.findall(r'(?s)<tool_call>(.*?)</tool_call>', text):
        m = re.search(r'<function=([^>\s]+)>', blk)
        if not m: continue
        args = {}
        for pm in re.finditer(r'(?s)<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>', blk):
            k, v = pm.group(1), pm.group(2)
            if (schema.get(m.group(1), {}).get(k) or {}).get('type') != 'string':
                try: v = json.loads(v)
                except ValueError: pass
            args[k] = v
        calls.append((m.group(1), args))
    return calls


def _num(body, key, default, lo, hi, cast=float):
    v = body.get(key)
    if v is None: return default
    try: v = cast(v)
    except (TypeError, ValueError): raise BadRequest(f'{key} must be a number')
    return min(hi, max(lo, v))


def _think_settings(a, body, anthropic=False):
    """(think on/off, thinking token budget -1 = unlimited, hide reasoning) from the request; default = server setting"""
    think, budget, hide = a.think, -1, False
    if anthropic:
        t = body.get('thinking') or {}
        if t.get('type') == 'enabled': think, budget = True, int(t.get('budget_tokens') or -1)
        elif t.get('type') == 'disabled': think = False
    else:
        r = body.get('reasoning') if isinstance(body.get('reasoning'), dict) else {}   # OpenRouter: {effort, max_tokens, enabled, exclude}
        eff = body.get('reasoning_effort') or r.get('effort')
        if eff in EFFORT: think, budget = EFFORT[eff] != 0, EFFORT[eff]
        if r.get('enabled') is True: think = True
        if r.get('enabled') is False: think = False
        if isinstance(r.get('max_tokens'), int): think, budget = True, r['max_tokens']
        hide = r.get('exclude') is True or body.get('include_reasoning') is False
        ctk = body.get('chat_template_kwargs') or {}
        if 'enable_thinking' in ctk: think = bool(ctk['enable_thinking'])
    return think, budget, hide


# before the first answer to a new task the main agent takes the message apart, piece by piece, without tools (idea and tests: prompt_main/, 28 of 28 open
# requests found, 0 of 28 clear ones). What it wrote then opens its thinking; if the result is open it asks with the harness's `question` tool first
CHECK = '''A user sends a message to a coding assistant that can write files, run programs and start helpers. Do not carry it out. Take the message apart first, then judge it.

PARTS: go through the message piece by piece, in order. One line per piece, nothing left out:
- "<the exact words>" -> what the user means by them, in plain words. Say who or what the words are about: the assistant, the user, or a thing.
TOGETHER: one sentence: what the user wants to have or see at the end, so that EVERY piece above makes sense
KIND: one word, the first that fits
  question - the user wants something explained or looked up
  exact - it names what to change, run, show, write or repair; nothing important is left to choose. Finding and fixing a named problem is exact, even if the cause is unknown
  described - a program or text whose content or behavior is described, only details like looks, names or library are open
  open - the result itself is left open, could be several different things, or the user leaves the choice to the assistant
OTHER: a really different result that also fits the pieces. If KIND is not open: none
MISSING: a fact only the user knows, that cannot be found by looking at the files or running something, and without which the work cannot start, for example the target language of a translation. Otherwise: none
QUESTION: the one question that would settle it, in the user's language. If KIND is not open: none'''
CHECK_OPEN = 'So the result itself is open: it could become several different things, and files cannot tell me which one the user wants. I do not start and I do not look around first. I ask the user now with the `question` tool, as my only tool call, and offer 2 to 4 concrete results to choose from.\n\n'
CHECK_CLEAR = 'That is clear enough to start.\n\nPLAN: numbered steps, sub-steps (2a, 2b) only where a step is large, the last one checks the result.\n\n'
# later messages: taken apart inside the conversation, where all of it can be seen; subagents: a short look at the brief, then a plan (prompt_main/follow.py)
LATER = "New message. First I take it apart, then I change my plan. In this order:\nPARTS: each piece in the user's words -> what the user means by it, given what we did so far\nTOGETHER: what the user wants now\nPLAN: numbered steps; what stays, what changes, what is new. Sub-steps (2a, 2b) only where a step is large. If a piece could mean two really different things, step 1 is to ask with the `question` tool.\n\nPARTS:\n"
# a beginning that does not name the task made the model lose it (it planned a storybook instead of a test), so it starts with the task's own first words. No space at the
# end: it belongs to the next word. A tester gets none: with one it wanted to build what it should test
BRIEF = 'My task: "%s ..."\n\nFirst I say what has to exist at the end, what I have to check, what is missing or contradictory, then 3 to 6 short steps. Then I do it.\n\nGOAL:'


def _wants_check(a, req):
    """the text to take apart, or None: only the first message of a main agent that thinks and can ask"""
    if not a.ask_check or not req.get('think') or req.get('think_budget', 0) == 0 or not any(t.get('name') == 'question' for t in req.get('tools') or []): return None
    us = [m for m in req['messages'] if m['role'] != 'system']
    if len(us) != 1 or us[0]['role'] != 'user': return None
    c = us[0]['content']
    if isinstance(c, list): c = '\n'.join(p.get('text') or '' for p in c)
    c = c.strip()
    return c if 8 <= len(c) <= 6000 and not c.startswith((SUBAGENT, '<')) else None


def _opening(a, req):
    """fixed first words of the thinking for a later message of the user or for a subagent's task, or ''. Nothing for tool results and for what the
    harness itself writes (<background-result> ..), so an agent at work is not stopped between two steps"""
    if not a.ask_check or not req.get('think') or req.get('think_budget', 0) == 0 or not req.get('tools'): return ''
    us = [m for m in req['messages'] if m['role'] != 'system']
    if not us or us[-1]['role'] != 'user': return ''
    c = us[-1]['content']
    c = ('\n'.join(p.get('text') or '' for p in c) if isinstance(c, list) else c).strip()
    if len(us) == 1:
        if not c.startswith(SUBAGENT) or TESTER in _plain(req['messages'][0]['content'])[:4000]: return ''
        return BRIEF % ' '.join(c[len(SUBAGENT):].split()[:25]).replace('<', '< ')
    return LATER if len(c.split()) >= 4 and not c.startswith(('<', 'Your last response hit')) else ''


# When an agent built something and is about to end, the server itself adds the call that a rule in the prompt did not make reliable: a question to the
# user (ask) or the start of the subagent `tester` (always, or after "yes"). Everything is read from the messages, the server keeps no state for it
V_TEXT = {'de': dict(header='Prüfung', q='Das Ergebnis steht. Soll ein zweiter Agent es jetzt wie ein Nutzer ausprobieren und Fehler melden?', yes='Ja, prüfen', no='Nein, fertig',
                     yes_d='Dauert meist um die 10 Minuten. Gefundene Fehler werden danach behoben.', no_d='Es bleibt, wie es ist.', label='Ergebnis prüfen'),
          'en': dict(header='Check', q='The result is ready. Should a second agent try it out like a user now and report what does not work?', yes='Yes, check it', no='No, done',
                     yes_d='Usually takes about 10 minutes. Problems it finds are fixed afterwards.', no_d='It stays as it is.', label='Check the result')}
V_YES = 'The user wants the check. I change nothing now and send the tester.\n'
V_NO = 'The user does not want a check. I do nothing more and end with one short sentence.\n\n'
V_END = '\n</parameter>\n</function>\n</tool_call>'
TESTER = 'You test work that someone else has built.'      # how the prompt of the tester begins
REPORT_AT = 13                           # after so many steps the server begins its report: at the 16th OpenCode takes the tools away, and what is not reported by then is lost
R_NOW = 'My steps are used up. I write the report now, from what I really saw. What I did not see is NOT TESTED.\n\n'
V_ROUNDS = 2                             # most testers per message of the user
_DOC = re.compile(r'\.(md|txt|rst|log|png|jpe?g)$', re.I)


def _plain(c): return ('\n'.join(p.get('text') or '' for p in c) if isinstance(c, list) else c or '').strip()


def _from_user(m):
    """a message the person wrote: not a report of the harness (<background-result> ..) and not its note about a cut answer"""
    return m['role'] == 'user' and not _plain(m['content']).startswith(('<', 'Your last response hit'))


def _german(s): return bool(re.search('[äöüß]', s, re.I)) or len(re.findall(r'\b(ich|und|der|die|das|nicht|ist|bitte|ein|eine|mir|mach|soll)\b', s, re.I)) >= 2


def _v_call(name, params, close=True):
    s = '\n\n<tool_call>\n<function=' + name + '>' + '\n</parameter>'.join(f'\n<parameter={k}>\n{v}' for k, v in params)
    return s + V_END if close else s


def _verify(a, req):
    """what an answer without a tool call has to get at its end: None, ('ask', text) or ('start', text of the call as far as the server writes it);
    ('no', '') when the user has just declined. Conditions: a main agent that has `question` and `subagent` with a `tester`; it changed files (or
    a subagent did) since the last check; no subagent or script is still at work"""
    if a.verify == 'off': return None
    tools, msgs = {t['name']: t for t in req.get('tools') or []}, [m for m in req['messages'] if m['role'] != 'system']
    if 'subagent' not in tools or not msgs: return None
    tester = re.search(r'^- ((?:ornith-)?tester):', tools['subagent'].get('description') or '', re.M)
    if not tester: return None
    tester = tester[1]
    if msgs[0]['role'] == 'user' and _plain(msgs[0]['content']).startswith(SUBAGENT): return None
    if msgs[-1]['role'] != 'tool' and not _plain(msgs[-1]['content']).startswith('<background-result'): return None
    said = [i for i, m in enumerate(msgs) if _from_user(m)]
    if not said: return None
    files, edits, built, fresh = set(), 0, False, False          # changes since the last check; fresh: at least one since the last message of the user
    running, asked, wants, rounds, calls, answers = set(), False, False, 0, [], []
    qs = [v['q'] for v in V_TEXT.values()]
    for i, m in enumerate(msgs):
        if i == said[-1]: fresh = asked = wants = False; rounds = 0
        if m['role'] == 'assistant': calls = list(m.get('tool_calls') or []); continue
        text = _plain(m['content'])
        if m['role'] == 'user':
            for sid in re.findall(r'<background-result[^>]*?(?:sessionID|id)="(\w+)"', text): running.discard(sid)
            continue
        if not calls: continue
        c = calls.pop(0); name, arg = c['name'], c.get('arguments') or {}
        if text.startswith(('Error', 'Could not find')): continue
        if name in ('write', 'edit', 'patch', 'apply_patch'):
            path = str(arg.get('path') or arg.get('filePath') or '')
            if _DOC.search(path): continue
            fresh, edits = True, edits + 1
            if name == 'write': files.add(path)
        elif name == 'subagent':
            sid = re.search(r'sessionID: (\w+)', text)
            if not sid: continue
            running.add(sid[1])
            if arg.get('agent') == tester: files, edits, built, fresh = set(), 0, False, False; rounds += 1
            elif arg.get('agent') != 'explore': built = fresh = True
        elif name == 'shell':                                     # still running and not a server, which never ends: the result is not there yet
            sid = re.search(r'background \(shell ID: (\w+)\)', text)
            if sid and not re.search(r'serve|watch|\bdev\b|\bstart\b', str(arg.get('command'))): running.add(sid[1])
        elif name == 'question':
            if any(q in text or q in str(arg) for q in qs):
                asked, wants = True, any(f'="{v["yes"]}"' in text for v in V_TEXT.values())
                if not wants: files, edits, built, fresh = set(), 0, False, False
                if i == len(msgs) - 1 and not wants: return ('no', '') if any(f'="{v["no"]}"' in text for v in V_TEXT.values()) else None
            else: answers.append(text)
    if running or not fresh or rounds >= V_ROUNDS or not (files or built or edits >= 3 or rounds): return None
    first, v = _plain(msgs[said[0]]['content']), V_TEXT['de' if _german(' '.join(_plain(msgs[i]['content']) for i in said)) else 'en']
    if a.verify == 'ask' and not wants and not rounds:
        if asked or 'question' not in tools: return None
        opts = [{'label': v['yes'], 'description': v['yes_d']}, {'label': v['no'], 'description': v['no_d']}]
        return 'ask', _v_call('question', [('questions', json.dumps([{'header': v['header'], 'question': v['q'], 'multiple': False, 'options': opts}], ensure_ascii=False))])
    said_text = [first[:4000]] + [_plain(msgs[i]['content'])[:1500] for i in said[1:][-3:]] + ['(answers to questions) ' + x[:1500] for x in answers[-2:]]
    brief = 'WHAT THE USER ASKED FOR, word for word:\n' + '\n---\n'.join(said_text).replace('</', '< /').replace('<tool_call>', '< tool_call>') + '\n\nHOW TO START THE RESULT, AND WHERE THE FILES ARE:\n'
    return 'start', _v_call('subagent', [('agent', tester), ('description', v['label']), ('prompt', brief)], close=False)


def _report_due(req):
    """a tester that is still testing although its steps are nearly used up"""
    ms = req['messages']
    if ms[0]['role'] != 'system' or ms[-1]['role'] != 'tool' or TESTER not in _plain(ms[0]['content'])[:4000]: return False
    last = max(i for i, m in enumerate(ms) if m['role'] == 'user')
    return sum(m['role'] == 'assistant' for m in ms[last:]) >= REPORT_AT


def _read_check(x):
    """(what opens the thinking, open?) from the model's answer to CHECK; ('', False) when it is not usable"""
    m, miss = re.search(r'KIND[^\w\n]*(question|exact|described|open)\b', x, re.I), re.search(r'MISSING[^\w\n]*(.*)', x)
    if not m or 'PARTS' not in x[:m.start()]: return '', False
    kind, gap = m[1].lower(), bool(miss) and not re.match(r'(none|nichts|keine)\b', miss[1].strip(), re.I)
    is_open = kind == 'open' or (gap and kind not in ('question', 'exact'))
    if kind in ('question', 'exact') and not is_open: return '', False      # nothing to think about: answer as always
    return 'I take the message apart first.\n\n' + x[:m.start()].strip().replace('<', '< ') + '\n\n' + (CHECK_OPEN if is_open else CHECK_CLEAR), is_open


def _think_cap(a, msgs):
    """most thinking tokens a request may use: the server's budget, for a subagent the smaller of the two"""
    c = next((m['content'] for m in msgs if m['role'] == 'user'), '')
    if isinstance(c, list): c = ''.join(p.get('text') or '' for p in c)
    return min(a.think_budget, a.think_budget_sub) if c.lstrip().startswith(SUBAGENT) else a.think_budget


class ThinkLimit:
    """decides per token whether the think block has to be closed now: at the first line or sentence end after `soft` tokens, at the
    latest after `hard`. A loop (the last LOOP_TOKENS or more tokens are one block, LOOP_COPIES times in a row) sets both to now.
    Lives in the generator of its request, so it moves with the conversation"""
    LOOP_COPIES, LOOP_TOKENS, GRAM = 3, 200, 16

    def __init__(self, budget, max_new, n_close, soft=False):
        self.why, self.last, self.tail, self.period, self.run = 'budget', {}, (), 0, 0
        self.soft, self.hard, self.ids = budget, budget + min(256, budget // 8), []
        room = min(max_new // 2, max_new - n_close - 1)           # at least half of the answer limit is left for the answer
        if max_new <= 2 * n_close: room = max_new                 # a handful of tokens: no answer fits, nothing to save
        if self.hard > room: self.hard, self.soft = room, min(self.soft, room - min(256, room // 8))
        self.nudge = []                                           # places where the model is told to come to an end; it is only cut off at the last one
        if soft:
            end = min(2 * budget, room)
            self.nudge = [n for n in (budget, budget * 3 // 2) if n + 400 <= end]
            if self.nudge: self.hard, self.soft = end, end - min(256, end // 8)

    def loop(self, t):
        """add thinking token t; True once the end is a true repetition. The latest earlier place with the same GRAM tokens gives the
        period, then every token is compared with the one a period before: O(1) per token"""
        ids, i = self.ids, len(self.ids)
        ids.append(t); self.tail = self.tail[1 - self.GRAM:] + (t,)
        if self.period and ids[i - self.period] == t: self.run += 1
        else:
            j = self.last.get(self.tail) if i >= self.GRAM else None
            self.period, self.run = (i - j, self.GRAM) if j is not None else (0, 0)
        self.last[self.tail] = i
        return self.period > 0 and self.run >= (self.LOOP_COPIES - 1) * self.period and self.run + self.period >= self.LOOP_TOKENS

    def reached(self, t, n, text, whole, decode):
        """n thinking tokens are out; close instead of t? whole: text has no unfinished character at its end"""
        if self.why == 'budget' and n < self.soft and self.loop(t): self.why, self.soft, self.hard = 'loop', n, min(self.hard, n + 64)
        if n < self.soft and not (self.why == 'budget' and self.nudge and n >= self.nudge[0]): return False
        piece = decode([t])
        end = piece[:1] == '\n' or text.endswith('\n') or (piece[:1].isspace() and text.endswith(('.', '!', '?')))
        if n < self.soft:                                         # a nudge is due: at the end of a line or sentence, at the latest 256 tokens later
            if not (whole and end) and n < self.nudge[0] + 256: return False
            self.nudge.pop(0); return 'nudge'
        return n >= self.hard or (whole and end)


class TextLoop(ThinkLimit):
    """the same test for the answer itself, more patient: a table or a list may repeat a line a few times. Code in a tool call gets twice the patience"""
    LOOP_COPIES, LOOP_TOKENS = 6, 600

    def __init__(self): self.last, self.tail, self.period, self.run, self.ids = {}, (), 0, 0, []

    def stuck(self, t, in_call): return self.loop(t) and (not in_call or self.run >= 2 * max(self.LOOP_TOKENS, self.LOOP_COPIES * self.period))


SIZE_NOTE = """

# Size of one reply
One reply of yours holds at most {n:,} tokens. Thinking and tool calls share them. So one `write` or `edit` can carry about {c:,} characters at most.
- Bigger file: write a first part that already runs, then add the rest with one `edit` per reply. Or split it into several files.
- Code or text that already exists in a file: never type it again. Copy, move or join files with a shell command or a small script (for example: put a placeholder into the target file and let a node or python script replace it with the content of the other file).
- After "output token limit": nothing of the unfinished tool call was saved. Do not try the same again, take a smaller step.
- Think, take one step, look at the result, think again. Every reply gives you new room for thinking."""


def _size_note(a, msgs, tools, n):
    """agents (requests with tools) learn how much fits into one reply; the number is the limit this client really set, so it is always right"""
    if not a.size_note or not tools or not msgs or msgs[0]['role'] != 'system': return msgs
    n = min(n, a.ctx); note = SIZE_NOTE.format(n=n, c=int(n * 1.5) // 1000 * 1000)      # half of the reply for thinking, 3 characters per token of code
    c = msgs[0]['content']
    return [dict(msgs[0], content=c + note if isinstance(c, str) else list(c) + [{'type': 'text', 'text': note}])] + msgs[1:]


def build_request(a, body, msgs, tools, anthropic=False):
    think, budget, hide = _think_settings(a, body, anthropic)
    stop = body.get('stop_sequences') if anthropic else body.get('stop')
    if isinstance(stop, str): stop = [stop]
    if stop is not None and not (isinstance(stop, list) and all(isinstance(s, str) for s in stop)): raise BadRequest('stop must be a string or a list of strings')
    mt = body.get('max_tokens') or body.get('max_completion_tokens') or a.max_tokens
    ov = body.get('ornith') if isinstance(body.get('ornith'), dict) else {}
    if ov.get('quality') is not None and QUALITY_ALIAS.get(ov['quality'], ov['quality']) not in QUALITY: raise BadRequest(f'ornith.quality must be one of {list(QUALITY)}')
    if ov.get('langs') is not None and ov['langs'] not in LANGS: raise BadRequest(f'ornith.langs must be one of {list(LANGS)}')
    if body.get('n') not in (None, 1): raise BadRequest('n > 1 is not supported (one GPU, one answer per request)')
    mt = int(_num({'m': mt}, 'm', a.max_tokens, 1, 10 ** 7, int))
    return {'messages': _size_note(a, msgs, tools, mt), 'tools': tools, 'max_tokens': mt,
            'temperature': _num(body, 'temperature', a.temperature, 0.0, 2.0), 'top_p': _num(body, 'top_p', 0.95, 0.0, 1.0),
            'top_k': _num(body, 'top_k', 20, 0, 1000, int), 'min_p': _num(body, 'min_p', 0.0, 0.0, 1.0),
            'stop': [s for s in (stop or []) if s][:16], 'seed': body.get('seed'), 'think': think, 'think_budget': budget,
            'think_cap': _think_cap(a, msgs), 'hide_reasoning': hide, 'ornith': ov}


# ====================================================================================================== engine side
class Ckpt:
    """exact engine state after the tokens ids (a prefix of the live context, or parked with its own copy of the KV cache)"""

    def __init__(self, e, ids, msg_end=False):
        self.ids, self.n, self.msg_end = list(ids), len(ids), msg_end
        self.S, self.conv = e.S.to('cpu', copy=True), e.conv_state.to('cpu', copy=True)
        self.Kr, self.Vr = e.Kr.to('cpu', copy=True), e.Vr.to('cpu', copy=True)
        self.logits = e.logits.to('cpu', copy=True)
        self.rope = e.rope_state(self.n) if hasattr(e, 'rope_state') else None
        self.kv = None
        self.disk = False                                         # already written as a kvsnap snapshot
        self.head = None                                          # parked after an answer: the state before that answer (without KV rows)

    def add_kv(self, e):
        if self.kv is None:
            chunks = (self.n + e.CK - 1) // e.CK
            self.kv = e.arena[:chunks * e.CSB].to('cpu', copy=True)

    @classmethod
    def of(cls, ck):
        """a checkpoint taken in a MultiQ slot -> the same for the single engine (its rows are in e.arena now, or in ck.kv)"""
        if type(ck) is cls: return ck
        c = cls.__new__(cls)
        for k in ('ids', 'n', 'msg_end', 'S', 'conv', 'Kr', 'Vr', 'logits', 'rope', 'disk'): setattr(c, k, getattr(ck, k))
        c.kv, c.head = ck.kv if multi.in_ram(ck) else None, None
        return c

    def before_answer(self, e):
        """the state before the last answer, with its KV rows (a view of these); for clients that send the answer back changed"""
        h = self.head
        h.kv = self.kv[:-(-h.n // e.CK) * e.CSB]
        return h

    def nbytes(self):
        t = [self.S, self.conv, self.Kr, self.Vr, self.logits] + ([self.kv] if self.kv is not None else [])
        h = self.head
        t += [h.S, h.conv, h.Kr, h.Vr, h.logits] if h else []
        return sum(x.numel() * x.element_size() for x in t)

    def restore(self, e, full):
        """full: also the KV cache (parked state, new conversation in the engine); else only the recurrent part (rewind)"""
        if full:
            e.reset(); e.ensure_kv(max(1, self.n))
            e.arena[:self.kv.numel()].copy_(self.kv)
        if self.rope is not None and hasattr(e, 'set_rope_state'): e.set_rope_state(self.rope)
        e.S.copy_(self.S); e.conv_state.copy_(self.conv); e.Kr.copy_(self.Kr); e.Vr.copy_(self.Vr)
        e.logits.copy_(self.logits)
        if hasattr(e, 'next_tok'): e.next_tok.copy_(e.logits.argmax().view(1))


class Server:
    """owns the engine; everything that touches the GPU runs on one worker thread (self.jobs)"""

    def __init__(self, a, engine=None, prefill=None, tok=None):
        self.a = a
        self.jobs = queue.Queue()
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.tok_lock = threading.Lock()                          # the HTTP threads share one tokenizer copy
        self.queue_len = 0
        self.stats = {'requests': 0, 'prompt_tokens': 0, 'cached_tokens': 0, 'gen_tokens': 0, 'last_tok_s': 0.0, 'errors': 0,
                      'think_ends': {'model': 0, 'budget': 0, 'loop': 0}, 'last_think': None}      # why thinking ended
        self.main = self.cur = multi.View()                       # cur: the place (engine or slot) that e, ctx and live mean
        self.sched = multi.Scheduler(self, globals())
        self.parked, self.snaps = collections.OrderedDict(), {}
        self.park_sys = set()                                     # keys of parked system prompts: shared beginnings of many conversations
        self._inject = (engine, prefill, tok)
        self.now = {}                                             # request id -> (what it does, its text so far), for the dashboard; the last finished one stays
        self.recent = collections.deque(maxlen=40)                # the last answers, for the dashboard
        threading.Thread(target=self._worker, daemon=True, name='gpu-worker').start()

    eng = property(lambda self: self.main.e)                      # the single engine
    e = property(lambda self: self.cur.e, lambda self, v: setattr(self.cur, 'e', v))
    ctx = property(lambda self: self.cur.ctx, lambda self, v: setattr(self.cur, 'ctx', v))
    live = property(lambda self: self.cur.live, lambda self, v: setattr(self.cur, 'live', v))

    # ---------------------------------------------------------------- start-up (worker thread)
    def _boot(self):
        a = self.a
        engine, prefill, tok = self._inject
        if engine is None:
            import torch
            from transformers import AutoTokenizer
            STATUS.update(state='loading', what='checking GPU')
            if not torch.cuda.is_available(): raise SystemExit('no CUDA GPU found (driver installed? torch with CUDA?)')
            cc, name = torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            if (cc != (6, 1) or vram < 7.5) and not a.force:
                raise SystemExit(f'{name} (sm_{cc[0]}{cc[1]}, {vram:.1f} GB) found. ornith-serve is built and tuned for the '
                                 f'GTX 1070 (Pascal sm_61, 8 GB) only; start with --force to try anyway.')
            try: from spec_pair import make_engine as Ornith3    # 2/3/4-bit experts in RAM; writes two tokens per pass when the predictor is sure enough
            except ImportError: from engine_q3 import OrnithQ as Ornith3
            from prefill_q import PrefillQ as Prefill
            from weights import PATH
            STATUS.update(what='loading tokenizer')
            tok = AutoTokenizer.from_pretrained(PATH)
            STATUS.update(what='loading model')
            engine = Ornith3(ram_gb=a.ram_gb, prefetch=8, max_ctx=a.ctx, kv8=True, free_gb=a.free_gb, warm_cache=True, log=lambda s: None)
            prefill = Prefill(engine)
        self.e, self.pf, self.tok = engine, prefill, tok
        mq = getattr(engine, 'MultiQ', None)                      # fake engine: brings its own
        if self._inject[0] is None:
            try: from multi_q3 import MultiQ as mq
            except ImportError: pass
        self.sched.set_engine(mq)
        self.tok_http = copy.deepcopy(tok)
        self.image_pad = tok.convert_tokens_to_ids('<|image_pad|>')
        self.vision, self.vision_lock, self.img_cache = getattr(self, 'vision', None), threading.Lock(), collections.OrderedDict()
        self.end_id = tok.convert_tokens_to_ids('<|im_end|>')
        self.end_ids = {self.end_id, tok.eos_token_id} - {None}
        self.im_start = tok.convert_tokens_to_ids('<|im_start|>')
        self.close_think = tok('\n</think>\n\n', add_special_tokens=False).input_ids
        self.close_stuck = tok(STUCK + '\n</think>\n\n', add_special_tokens=False).input_ids
        self.think_id = tok.convert_tokens_to_ids('</think>')
        self.quality = None
        self.set_quality(a.quality)
        try:
            import langfilter
            self.langfilter = langfilter if hasattr(self.e, 'set_langs') else None
        except ImportError:
            self.langfilter = None
        self.kvsnap = None
        if a.snapshots:
            try:
                import kvsnap
                self.kvsnap = kvsnap
                if hasattr(kvsnap, 'set_engine'): kvsnap.set_engine()     # snapshots of other weights are not used
                os.makedirs(a.snapshots, exist_ok=True)
                self.snaps = self._scan_snaps()
            except ImportError:
                log('kvsnap not found: disk snapshots off')
        STATUS.update(what='preloading frequent experts')
        self._load_hot()
        STATUS.update(state='ready', what='', done=0, total=0)
        self.ready.set()
        log(f'ready: OpenAI http://{a.host}:{a.port}/v1, Anthropic http://{a.host}:{a.port} (model {MODEL_ID}, quality {self.quality}, '
            f'RAM {a.ram_gb} GB, context {a.ctx}, snapshots {"on, " + str(len(self.snaps)) + " stored" if self.kvsnap else "off"})')

    def _worker(self):
        try:
            self._boot()
        except BaseException as ex:
            STATUS.update(state='error', what=str(ex)); log('start failed:', ex)
            if not isinstance(ex, SystemExit): traceback.print_exc()
            if getattr(self.a, 'exit_on_error', False): os._exit(1)
            return
        n = 0
        while True:
            try:
                job = self.sched.next(max(1.0, self.a.snap_idle))
            except queue.Empty:                                   # nobody asked for a long while: treat it as closed
                self._save_all(); continue
            if isinstance(job, multi.Conv): self.sched.run(job)
            else: self.sched.run_job(job)
            n += 1
            if n % 20 == 0: self._save_hot()

    def submit(self, fn, *args):
        """queue fn on the GPU thread; returns a queue that receives ('ok', value) or ('err', exception)"""
        out = queue.Queue()
        self.jobs.put((fn, args, out))
        return out

    def call(self, fn, *args):
        with self.lock: self.queue_len += 1
        try:
            kind, val = self.submit(fn, *args).get()
        finally:
            with self.lock: self.queue_len -= 1
        if kind == 'err': raise val
        return val

    def _load_hot(self):
        hot = os.path.join(self.a.home, 'hot.json')
        if hasattr(self.eng, 'load_hot') and os.path.exists(hot):
            try: self.eng.load_hot(hot)
            except Exception: traceback.print_exc()

    def _save_hot(self):
        if hasattr(self.eng, 'save_hot') and not self.sched.m:    # with slots open only a part of the experts is in VRAM
            p = os.path.join(self.a.home, 'hot.json')
            try: self.eng.save_hot(p + '.tmp'); os.replace(p + '.tmp', p)
            except Exception: traceback.print_exc()

    def shutdown(self, closing=False):
        """worker thread: keep the hot experts for the next start, finish snapshot writes"""
        self._save_all(grow=1, closing=closing); self._save_hot()
        if self.kvsnap: self.kvsnap.wait()

    # ---------------------------------------------------------------- tokenizing (HTTP threads)
    def _ids(self, s):
        """prompt text -> token ids; marked control tokens become their plain characters"""
        tok = self.tok_http; out = []
        for part in _MARK.split(s):
            if part[:1] == '\ue0f0': out += tok('<|' + part[1:-1] + '|>', add_special_tokens=False, split_special_tokens=True).input_ids
            elif part: out += tok(part, add_special_tokens=False).input_ids
        return out

    def render(self, req, raw=None):
        """prompt text + ids of a request, and where its system prompt ends; BadRequest for template errors / too long"""
        tools = req['tools']
        kw = {'tools': _quiet(tools)} if tools else {}
        msgs = _quiet(req['messages']) if raw is None else None
        with self.tok_lock:
            try:
                prompt = raw if raw is not None else self.tok_http.apply_chat_template(
                    msgs, add_generation_prompt=True, tokenize=False, enable_thinking=req['think'], **kw)
            except Exception as ex:                           # jinja errors: the request does not fit the chat template
                raise BadRequest(f'chat template: {ex}')
            ids = self._ids(prompt) if raw is None else self.tok_http(prompt, add_special_tokens=False).input_ids
            sys_len = 0
            if raw is None and req['messages'][0]['role'] == 'system':
                head = self.tok_http.apply_chat_template(msgs[:1] + [{'role': 'user', 'content': 'x'}], tokenize=False, **kw)
                sys_ids = self._ids(head[:head.index('<|im_start|>user')])
                if ids[:len(sys_ids)] == sys_ids: sys_len = len(sys_ids)
        ids, keys, images = self._expand_images(ids, _images_of(req['messages']) if raw is None else [])
        if len(ids) + 1 > self.a.ctx - 16:
            raise BadRequest(f'prompt too long: {len(ids)} tokens, the server context is {self.a.ctx} (start with a larger --ctx)')
        text = _wants_check(self.a, req) if raw is None else None
        req['opening'] = _opening(self.a, req) if raw is None else ''
        if raw is None and _report_due(req):
            if req['think'] and req.get('think_budget', 0) != 0: req['opening'] = R_NOW
            with self.tok_lock: req['begin'] = self._ids('\n\nSTARTED WITH:')
        v = _verify(self.a, req) if raw is None else None
        if v:
            last = req['messages'][-1]
            if v[0] == 'start' and last['role'] == 'tool' and any(x['q'] in _plain(last['content']) for x in V_TEXT.values()): say = V_YES
            else: say = V_NO if v[0] == 'no' else ''
            if say and req['think'] and req.get('think_budget', 0) != 0: req['opening'] = say
            req['verify_now'] = say == V_YES                      # the answer is the call itself: the server begins it, the model only adds how to start the result
            if v[0] != 'no':
                with self.tok_lock: req['verify'] = (v[0], self._ids(_quiet(v[1])))
        if text:
            with self.tok_lock:
                ck = self.tok_http.apply_chat_template(_quiet([{'role': 'system', 'content': CHECK}, {'role': 'user', 'content': '<message>\n' + text + '\n</message>'}]), add_generation_prompt=True, tokenize=False, enable_thinking=False)
                req['check_ids'] = self._ids(ck)
        req.update(prompt=_MARK.sub(lambda m: '<|' + m.group()[1:-1] + '|>', prompt), ids=ids, keys=keys, images=images, sys_len=sys_len, raw=raw)
        return req

    # ---------------------------------------------------------------- images (HTTP threads, CPU)
    def _encode_image(self, data):
        """raw image bytes -> (embeddings [n, 2048], grid h, grid w, content hash); LRU cache, the encoder loads on first use"""
        h = hashlib.sha1(data).hexdigest()
        with self.vision_lock:
            if h in self.img_cache:
                self.img_cache.move_to_end(h); return self.img_cache[h] + (h,)
            if self.vision is None:
                STATUS.update(what='loading the image encoder (first image)')
                from vision import Vision
                t = time.time()
                self.vision = Vision(max_pixels=self.a.max_image_pixels)
                log(f'image encoder loaded in {time.time() - t:.1f}s')
            import io
            from PIL import Image
            try:
                img = Image.open(io.BytesIO(data)); img.load()
            except Exception as ex:
                raise BadRequest(f'not a readable image: {ex}')
            t = time.time()
            emb, (gh, gw) = self.vision.encode(img)
            log(f'image {img.size[0]}x{img.size[1]} -> {gh * gw} tokens in {time.time() - t:.1f}s')
            self.img_cache[h] = (emb, gh, gw)
            size = lambda: sum(c[0].numel() * c[0].element_size() for c in self.img_cache.values())
            while len(self.img_cache) > 32 and size() > 256 * 2 ** 20: self.img_cache.popitem(last=False)   # a video is many small images
            return emb, gh, gw, h

    def _expand_images(self, ids, datas):
        """each single <|image_pad|> of the template becomes gh*gw pads. keys = ids for the prefix cache, with the pads of
        an image replaced by negative numbers from its content hash (different images must never look equal)"""
        pads = [i for i, t in enumerate(ids) if t == self.image_pad]
        if len(pads) != len(datas): raise BadRequest(f'{len(datas)} images but {len(pads)} image slots in the prompt')
        if not datas: return ids, list(ids), []
        out, keys, images, last = [], [], [], 0
        for p, data in zip(pads, datas):
            emb, gh, gw, h = self._encode_image(data)
            out += ids[last:p]; keys += ids[last:p]
            start, n = len(out), gh * gw
            base = int(h[:12], 16)
            out += [self.image_pad] * n
            keys += [-1 - (base + j) % (2 ** 31 - 2) for j in range(n)]
            images.append((start, gh, gw, emb))
            last = p + 1
        out += ids[last:]; keys += ids[last:]
        return out, keys, images

    def count_tokens(self, msgs, tools):
        """prompt tokens of these messages, images included (they are encoded to know their size)"""
        return len(self.render({'messages': msgs, 'tools': tools, 'think': self.a.think})['ids'])

    # ---------------------------------------------------------------- settings (worker thread)
    def set_quality(self, q):
        q = QUALITY_ALIAS.get(q, q)
        if q not in QUALITY: raise BadRequest(f'quality must be one of {list(QUALITY)}')
        if q != self.quality and hasattr(self.e, 'set_quality'): self.e.set_quality(0.0, QUALITY[q])
        self.quality = q

    def _remember(self, key, val):
        """write one setting into the config file, so it survives a restart"""
        try:
            cfg = {}
            if os.path.isfile(self.a.config):
                with open(self.a.config, encoding='utf-8') as f: cfg = json.load(f)
            cfg[key] = val
            os.makedirs(os.path.dirname(os.path.abspath(self.a.config)), exist_ok=True)
            with open(self.a.config + '.tmp', 'w', encoding='utf-8') as f: json.dump(cfg, f, indent=2)
            os.replace(self.a.config + '.tmp', self.a.config)
        except (OSError, ValueError) as ex:
            log(f'could not store {key} in {self.a.config}: {ex}')

    def configure(self, b):
        bad = [k for k in b if k not in CONFIG_KEYS]
        if bad: raise BadRequest(f'unknown setting(s) {bad}; known: {list(CONFIG_KEYS)}')
        if 'langs' in b and b['langs'] not in LANGS: raise BadRequest(f'langs must be one of {list(LANGS)}')
        if 'snap_mode' in b:
            if b['snap_mode'] not in SNAP_MODES: raise BadRequest(f'snap_mode must be one of {list(SNAP_MODES)}')
            self.a.snap_mode = b['snap_mode']; self._remember('snap_mode', b['snap_mode'])
        if 'agents' in b:
            try: n = int(b['agents'])
            except (TypeError, ValueError): n = 0
            if not 1 <= n <= MAX_AGENTS: raise BadRequest(f'agents must be 1 (off) to {MAX_AGENTS}')
            self.a.agents = n; self._remember('agents', n)
        if 'verify' in b:
            if b['verify'] not in VERIFY: raise BadRequest(f'verify must be one of {list(VERIFY)}')
            self.a.verify = b['verify']; self._remember('verify', b['verify'])
        if 'takt' in b and b['takt'] not in multi.TAKTS: raise BadRequest(f'takt must be one of {list(multi.TAKTS)}')
        for k, lo, hi in (('read_stall', 0.1, 30.0), ('read_share', 0.0, 10.0), ('read_min', 64, 4096)):      # not stored: an older server refuses a config file with them
            if k not in b: continue
            try: ok = lo <= float(b[k]) <= hi
            except (TypeError, ValueError): ok = False
            if not ok: raise BadRequest(f'{k} must be {lo} to {hi}')
            setattr(self.a, k, int(float(b[k])) if k == 'read_min' else float(b[k]))
        if 'takt' in b: self.a.takt = b['takt']
        if 'quality' in b:
            q = QUALITY_ALIAS.get(b['quality'], b['quality'])
            if q not in QUALITY: raise BadRequest(f'quality must be one of {list(QUALITY)}')
            if not self.sched.active(): self.set_quality(q)       # else from the next request on
            self.a.quality = q
        if 'langs' in b: self.a.langs = b['langs']
        if 'ram_gb' in b:
            if not hasattr(self.e, 'set_ram_gb'): raise BadRequest('this engine cannot change its RAM while running')
            self.a.ram_gb = min(13.5, max(0.5, float(b['ram_gb']))); self.e.set_ram_gb(self.a.ram_gb)
        if 'think' in b: self.a.think = bool(b['think'])
        if 'temperature' in b: self.a.temperature = min(2.0, max(0.0, float(b['temperature'])))
        if 'max_tokens' in b: self.a.max_tokens = max(1, int(b['max_tokens']))
        log('settings:', {k: getattr(self.a, k) for k in CONFIG_KEYS})
        return self.status()

    def status(self):
        """safe from any thread (reads copies of what the worker may change at the same time)"""
        a = self.a
        s = dict(STATUS, version=__version__, model=MODEL_ID, quality=a.quality, langs=a.langs, ram_gb=a.ram_gb, ctx_max=a.ctx,
                 think=a.think, think_budget=a.think_budget, think_budget_sub=a.think_budget_sub, temperature=a.temperature, max_tokens=a.max_tokens, queue=self.queue_len, cache=a.cache, park_gb=a.park_gb,
                 snapshots_on=bool(a.snapshots), snap_mode=a.snap_mode, verify=a.verify, agents=a.agents, takt=a.takt, read_stall=a.read_stall, read_share=a.read_share, read_min=a.read_min, last_piece=dict(self.sched.last), snap_cap_gb=a.snap_cap_gb, max_image_pixels=a.max_image_pixels, host=a.host, port=a.port,
                 api_key=bool(a.api_key), speech=bool(media.recognizer()), recent=list(self.recent), live=self._live_text(), **self.stats)
        if self.ready.is_set():
            slots = list(self.sched.slots)
            live, parked = [c for v in [self.main] + slots for c in list(v.live)], list(self.parked.values())
            s.update(live_tokens=sum(len(v.ctx) for v in [self.main] + slots), mode='multi' if slots else 'single', slots=[self._slot_info(v) for v in slots], checkpoints=[c.n for c in live], parked=[c.n for c in parked],
                     parked_gb=round(sum(c.nbytes() for c in parked) / 2 ** 30, 2), snapshots=len(self.snaps))
            if hasattr(self.e, 'vram_split'):
                try:
                    kv, ex = self.e.vram_split(); s.update(vram_kv_gb=round(kv, 2), vram_experts_gb=round(ex, 2))
                    import torch
                    if torch.cuda.is_available(): free, full = torch.cuda.mem_get_info(); s.update(vram_used_gb=round((full - free) / 2 ** 30, 2), vram_total_gb=round(full / 2 ** 30, 2))
                except Exception:
                    pass
        return s

    def _live_text(self):
        """the end of what every running answer says at the moment (else of the last one)"""
        act, out = [c.req.get('rid') for c in self.sched.active()], []
        for rid, (kind, text) in list(self.now.items()):
            if act and rid not in act: continue
            t = text[-6000:]
            if kind != 'thinking' and '</think>' in t: t = t.split('</think>')[-1]
            out.append({'id': rid, 'kind': kind if act else 'done', 'text': re.sub(r'</?(tool_call|think)>|</(function|parameter)>', '', re.sub(r'<(?:function|parameter)=([^>]*)>', r'[\1]', t)).strip()[-2500:]})
        return out[-MAX_AGENTS:]

    @staticmethod
    def _slot_info(v):
        c, n = v.conv, len(v.ctx)
        return {'slot': v.slot, 'tokens': n, 'request': c and c.req.get('rid'), 'prompt_tokens': c and len(c.req['ids']),
                'state': ('reading' if n < len(c.req['ids']) else 'generating') if c else 'idle' if n else 'free'}

    def _apply_langs(self, text, langs):
        if not self.langfilter: return
        if langs == 'all': want = {'cjk': True, 'other': True}
        elif langs == 'latin': want = {'cjk': False, 'other': False}
        else: want = self.langfilter.present(text)              # auto: a script group is on once it appears in the request
        if self.cur.conv: self.cur.conv.langs = want
        for c in self.sched.active(): want = {k: v or c.langs.get(k, False) for k, v in want.items()}      # one filter for all slots
        self.e.set_langs(**want)

    # ---------------------------------------------------------------- disk snapshots (worker thread)
    def _snap_dir(self, key): return os.path.join(self.a.snapshots, key + '.kv')

    def _scan_snaps(self):
        """complete snapshots on disk (<key>.kv folders)"""
        out = {}
        for f in os.listdir(self.a.snapshots):
            d = os.path.join(self.a.snapshots, f)
            if f.endswith('.kv'):
                ids = self.kvsnap.saved_ids(d)
                if ids: out[f[:-3]] = {'n': len(ids), 'ids': ids, 'sys': f.startswith('sys-')}
                else: log(f'skipping incomplete snapshot {f}')
        return out

    def _snap_due(self, ck, grow):
        """is ck worth writing: long enough, and `grow` tokens longer than what is on disk (every save writes ~200 MB)"""
        if not self.kvsnap or ck.disk or ck.n < self.a.snap_min: return False
        return ck.n - max((v['n'] for v in self.snaps.values() if not v.get('sys') and v['n'] <= ck.n and ck.ids[:v['n']] == v['ids']), default=0) >= grow

    def _save_all(self, grow=None, closing=False):
        """write what is only in RAM / VRAM: the open conversation first, then the parked ones, latest first"""
        if not (self.kvsnap and self.a.cache): return
        cks, cur = [], self.cur
        for v in sorted(self.sched.views(), key=lambda v: -v.used):
            self.cur = v
            if self.live: cks.append((v, self._park_target()))
        cks += [(self.main, ck) for ck in reversed(self.parked.values())]
        for v, ck in cks:
            self.cur = v
            if not any(o.n > ck.n and o.ids[:ck.n] == ck.ids for _, o in cks): self._to_disk(ck, grow, closing)
        self.cur = cur

    def _to_disk(self, ck, grow=None, closing=False, sys_key=None):
        """write ck if it is worth it. closing: the window is about to disappear, so take the exact mode, which is fast"""
        if getattr(ck, 'head', None): ck = ck.before_answer(self.e)       # one state per snapshot: the one every client matches
        if not sys_key and not self._snap_due(ck, self.a.snap_grow if grow is None else grow): return
        if not sys_key and any(v['n'] >= ck.n and v['ids'][:ck.n] == ck.ids for v in self.snaps.values()): return    # a longer one is on disk
        lent = not multi.in_ram(ck) and self.cur is not self.main        # its rows are in a slot, not in the engine's cache
        try:
            t0 = time.time()
            if lent: ck.add_kv()
            key = sys_key or next((k for k, v in self.snaps.items() if not v.get('sys') and v['n'] <= ck.n and ck.ids[:v['n']] == v['ids']), None)
            key = key or uuid.uuid4().hex[:12]                    # an older snapshot of the same conversation grows in place
            d = self._snap_dir(key)
            self.kvsnap.save(self.kvsnap.view(self.eng, ck), d, ck.ids, mode='exact' if closing else self.a.snap_mode, logits=ck.logits)
            self.snaps[key] = {'n': ck.n, 'ids': ck.ids, 'sys': bool(sys_key)}
            self.kvsnap.enforce_cap(self.a.snapshots, int(self.a.snap_cap_gb * 2 ** 30), keep=d)
            if not sys_key: ck.disk = True
            log(f'snapshot {key}: {ck.n} tokens ({time.time() - t0:.1f}s, writing in the background)')
        except Exception:
            log('snapshot failed:'); traceback.print_exc()
        if lent: multi.drop_kv(ck)

    # ---------------------------------------------------------------- system prompts: read once, then always from the disk
    def _keep_sys(self, ck):
        """write the state after a system prompt to the disk, once (exact, ~300 MB): the next server start need not read it again"""
        if not self.kvsnap or not self.a.snap_sys or ck.n < self.a.snap_sys: return
        if any(v['n'] == ck.n and v['ids'] == ck.ids for v in self.snaps.values()): return
        self._to_disk(ck, closing=True, sys_key='sys-' + ids_hash(ck.ids)[:12])
        old = sorted((k for k, v in self.snaps.items() if v.get('sys')), key=lambda k: os.path.getmtime(self._snap_dir(k)) if os.path.isdir(self._snap_dir(k)) else time.time())
        for k in old[:-SYS_KEEP]:                                 # prompts not used for the longest time
            self.snaps.pop(k); shutil.rmtree(self._snap_dir(k), ignore_errors=True); log(f'system prompt {k} dropped (more than {SYS_KEEP})')

    def _sys_split(self, ids, end):
        """system prompts of one harness differ only near their end (folder, date): where the part starts that no known prompt shares"""
        known = [v['ids'] for v in self.snaps.values()] + [c.ids for c in self.parked.values()] + [c.ids for c in self.live]
        n = max((lcp(k, ids[:end]) for k in known), default=0)
        return n if n >= 1024 and n - len(self.ctx) >= 1024 and end - n >= 16 else 0

    # ---------------------------------------------------------------- prefix cache (worker thread)
    def _restore(self, ck, full):
        if self.cur is self.main: ck.restore(self.eng, full)
        else: self.cur.m.restore(self.cur.slot, ck)

    def _park_live(self):
        """leave the conversation in the engine: park all of it. When it ends with a finished answer, the state before that
        answer goes along, for clients that send the answer back in another form"""
        t = self._park_target()
        if len(self.ctx) > t.n and self.ctx[-1] in self.end_ids: self._park(self._new_ckpt(False), t)
        else: self._park(t)

    def _parked_for(self, ids, more_than=0):
        """the longest parked state that is a prefix of ids: (its key in self.parked, tokens) or (None, 0)"""
        best = (None, more_than)
        for h, c in self.parked.items():
            for k in (c, getattr(c, 'head', None)):
                if k is not None and best[1] < k.n <= len(ids) and ids[:k.n] == k.ids: best = (h, k.n)
        return best if best[0] else (None, 0)

    def _park(self, ck, head=None, shared=False):
        """keep checkpoint ck while the engine works on something else: exact copy in RAM (LRU, --park-gb). The disk is only
        used for what does not fit there (and for everything when the server stops, see _save_all)"""
        h = ids_hash(ck.ids)
        if h in self.parked: self.parked.move_to_end(h); return
        budget = self.a.park_gb * 2 ** 30
        chunks = -(-ck.n // self.e.CK)
        if ck.nbytes() + (0 if multi.in_ram(ck) else chunks * self.e.CSB) > budget:
            log(f'conversation of {ck.n} tokens is larger than --park-gb {self.a.park_gb}: to disk instead of RAM')
            self._to_disk(head or ck); return
        ck.add_kv(self.e)
        if head:
            ck, head = Ckpt.of(ck), copy.copy(Ckpt.of(head))
            head.kv, ck.head = None, head
        self.parked[h] = ck
        if shared: self.park_sys.add(h)
        # older states of the same conversation are of no use any more (their answers are in this one)
        for k in [k for k, c in self.parked.items() if k != h and k not in self.park_sys and c.n < ck.n and ck.ids[:c.n] == c.ids]: del self.parked[k]
        full = lambda: sum(c.nbytes() for c in self.parked.values()) > budget
        for c in list(self.parked.values()):                      # first the spare states before the last answer, oldest first, then whole conversations
            if not full(): break
            c.head = None
        while full(): self._to_disk(self.parked.popitem(last=False)[1])
        self.park_sys &= set(self.parked)

    def _park_target(self):
        """the live checkpoint worth keeping when the engine leaves this conversation: the latest one before an assistant
        header (the next request of this conversation matches it), else the latest"""
        return next((c for c in reversed(self.live) if c.msg_end), self.live[-1])

    def _prepare(self, ids):
        """bring the engine to the longest known prefix of ids -> (tokens of ids already in the engine, source)"""
        e = self.e
        if not self.a.cache: return self._prepare_fresh()       # --cache off: every request reads its whole prompt
        n_ctx = lcp(self.ctx, ids)
        best, how = 0, 'none'
        if n_ctx == len(self.ctx) and self.ctx: best, how = n_ctx, 'live'
        live = max((c for c in self.live if c.n <= n_ctx), key=lambda c: c.n, default=None)
        if live and live.n > best: best, how = live.n, 'ckpt'
        ph, pn = self._parked_for(ids, best)
        if ph:
            park = self.parked[ph]
            if park.n != pn: park = park.before_answer(self.e)
            best, how = pn, 'park'
        snap = None
        for k, v in self.snaps.items():
            if best < v['n'] <= len(ids) and ids[:v['n']] == v['ids']: snap, best, how = k, v['n'], 'snap'
        if best == len(ids) and how == 'live':                   # nothing new to read but no logits for it: use a checkpoint
            how, best = ('ckpt', live.n) if live else ('none', 0)
        if self.live and (how in ('park', 'snap', 'none') or (how == 'ckpt' and live.n < self.live[-1].n)):
            self._park_live()                                     # leaving / branching off the live conversation
        if how == 'live':
            return best, how
        if how == 'ckpt':
            self._restore(live, False)
            self.ctx = self.ctx[:live.n]
            self.live = [c for c in self.live if c.n <= live.n]
            return best, how
        if how == 'park':
            STATUS.update(what='restoring parked conversation')
            self._restore(park, True)
            self.ctx, self.live = list(park.ids), [park]
            if ph in self.parked: self.parked.move_to_end(ph)      # parking the conversation we leave may just have pushed it out
            return best, how
        if how == 'snap':
            STATUS.update(what='loading snapshot')
            d = self._snap_dir(snap)
            try:
                if self.cur is not self.main: e.reset()           # a slot loads through the engine, which is empty then
                ok = os.path.isdir(d) and self.kvsnap.load(self.eng, d, self.snaps[snap]['ids'])
                if ok: self.eng.logits.copy_(self.kvsnap.saved_logits(d).to(self.eng.logits.device))
                if ok and self.cur is not self.main: self.cur.m.load_from_engine(self.cur.slot, best, move=True)
            except Exception:
                traceback.print_exc(); ok = False
            if not ok and self.cur is not self.main: self.eng.reset()
            if ok:
                self.ctx = list(self.snaps[snap]['ids'])
                if self.snaps[snap].get('sys'): os.utime(d)
                ck = self._new_ckpt(True); ck.disk = True
                self.live = [ck]
                return best, how
            log(f'snapshot {snap} could not be loaded: reading the prompt instead')
            self.snaps.pop(snap, None)
        return self._prepare_fresh()

    def _prepare_fresh(self):
        self.e.reset(); self.ctx, self.live = [], []
        return 0, 'none'

    def _feed(self, req, end, cancel):
        """read prompt positions len(ctx) .. end-1 of req into the engine (with the image embeddings and 3D RoPE of the
        images in that range); ctx gets the cache keys. Generator, see _generate"""
        import torch
        p0 = len(self.ctx)
        if end <= p0: return
        ids = req['ids'][p0:end]
        imgs = [im for im in req['images'] if p0 <= im[0] < end]
        if any(st + gh * gw > end for st, gh, gw, _ in imgs): raise RuntimeError('internal: a feed boundary splits an image')
        for st, gh, gw, _ in imgs: self.e.add_image_rope(st, gh, gw)
        emb = (torch.cat([torch.arange(st - p0, st - p0 + gh * gw) for st, gh, gw, _ in imgs]),
               torch.cat([em for *_, em in imgs])) if imgs else None
        if len(ids) > STEP_MAX or emb is not None:                    # images need the prefill (it can replace input embeddings)
            n = yield ids, p0, emb                                # may be less than all: others are waiting, or the client left
            self.ctx += req['keys'][p0:p0 + n]
            if n < len(ids):
                if cancel.is_set(): raise Cancelled('cancelled')
                yield from self._feed(req, end, cancel)
        else:
            yield from ids

    def _checkpoint(self, msg_end=False):
        if not self.a.cache: return None
        if self.live and self.live[-1].n == len(self.ctx): return self.live[-1]
        ck = self._new_ckpt(msg_end)
        self.live.append(ck)
        self.live = self.live[-(self.a.live_ckpts if self.cur is self.main else multi.LIVE_CKPTS):]
        return ck

    def _new_ckpt(self, msg_end):
        if self.cur is self.main: return Ckpt(self.eng, self.ctx, msg_end)
        return self.cur.m.checkpoint(self.cur.slot, self.ctx, msg_end=msg_end)

    # ---------------------------------------------------------------- generation (worker thread)
    def _sample(self, temp, top_p, top_k, min_p, gen):
        import torch
        lg = self.e.logits
        if temp <= 0 or top_p <= 0 or top_k == 1: return int(lg.argmax())
        k = min(top_k or 40, lg.numel())
        top = torch.topk(lg.float(), k)
        h = torch.stack([top.values, top.indices.float()]).cpu()  # one trip to the card; the rest are 40 numbers (ids < 2^24 are exact as floats)
        p = torch.softmax(h[0] / temp, -1)
        if min_p: p = p * (p >= min_p * p[0])
        if top_p < 1: p = p * ((p.cumsum(-1) - p) < top_p)
        s = float(p.sum())
        if not s > 0 or s == float('inf'): return int(lg.argmax())
        return int(h[1][torch.multinomial(p / s, 1, generator=gen)])

    def generate(self, req, emit, cancel):
        """a job for submit() / call() only: the scheduler (multi.py) runs _generate for it.
        req (see build_request + render). emit(kind, text) with kind 'reasoning' | 'content'. Returns a result dict."""
        raise RuntimeError('submit generate as a job')

    def _check(self, req, cancel):
        """generator (see _generate): the short pass that takes the message apart -> (text that opens the thinking, does it have to ask?)"""
        import torch
        ids = req['check_ids']; STATUS.update(what='understanding the request')
        self._prepare(ids)
        yield from self._feed(dict(ids=ids, keys=ids, images=[]), len(ids), cancel)
        gen, out = torch.Generator().manual_seed(int(req['seed']) if isinstance(req.get('seed'), int) else 1), []
        while len(out) < 700 and not cancel.is_set():
            cur = self._sample(min(req['temperature'], 0.6), req['top_p'], req['top_k'], req['min_p'], gen)
            yield cur
            if cur in self.end_ids: break
            out.append(cur)
        opening, asks = _read_check(self.tok.decode(out))
        log(f'[{req.get("rid", "-")}] took the message apart ({len(out)} tokens): ' + ('open, asks the user' if asks else 'clear' if opening else 'plain'))
        return opening, asks

    def _generate(self, req, emit, cancel):
        """generator: yields a token (step it and append it to ctx) or (ids, p0, emb) (read them, send back how many were read).
        Between two yields the conversation may move to another place, so only self.e / ctx / live of the moment count"""
        import torch
        t_start = time.time()
        ov, ids = req['ornith'], req['keys']                      # the prefix cache compares keys (images by content)
        self.set_quality(ov.get('quality') or self.a.quality)
        self._apply_langs(req['prompt'], ov.get('langs') or self.a.langs)
        STATUS.update(state='busy', what='preparing', done=0, total=len(ids))
        opening, asks = req.get('opening', ''), False
        if req.get('check_ids'): opening, asks = yield from self._check(req, cancel)
        cached, how = self._prepare(ids)
        # long shared system prompt: checkpoint where it ends, so new conversations of the same harness start there
        if self.a.cache and req['sys_len'] >= 1024 and len(self.ctx) < req['sys_len']:
            for n in (self._sys_split(ids, req['sys_len']), req['sys_len']):
                if n <= len(self.ctx): continue
                yield from self._feed(req, n, cancel)
                ck = self._checkpoint(); self._park(ck, shared=True); self._keep_sys(ck)
        # checkpoint before the assistant header: the client sends the answer back as '<think>\n\n</think>...', which
        # tokenizes differently from the header '<think>\n' that ends this prompt
        hdr = next((i for i in range(len(ids) - 1, len(self.ctx) - 1, -1) if ids[i] == self.im_start), -1)
        if hdr > len(self.ctx):
            yield from self._feed(req, hdr, cancel); self._checkpoint(msg_end=True)
        yield from self._feed(req, len(ids), cancel)
        given = []
        if opening:
            given = self.tok(opening, add_special_tokens=False).input_ids
            emit('reasoning', opening)
            yield from self._feed(dict(req, ids=req['ids'] + given, keys=req['keys'] + given), len(ids) + len(given), cancel)
        if hdr < 0: self._checkpoint()                            # raw completion: no header, keep the prompt end
        t_gen = time.time()
        STATUS.update(what='generating', done=0, total=0)
        gen = torch.Generator().manual_seed(int(req['seed'])) if isinstance(req.get('seed'), int) else None
        max_new = max(1, min(req['max_tokens'], self.a.ctx - 16 - len(self.ctx)))
        budget, cap = req['think_budget'], req['think_cap']       # the request can only lower the server's budget
        a_soft = bool(self.a.think_soft) and (budget < 0 or budget >= cap)      # an explicit smaller budget of the client is kept to
        close = self.close_stuck if req['tools'] and max_new >= 2000 else self.close_think      # an agent that got stuck: try or report, do not go on brooding
        limit = ThinkLimit(cap if budget < 0 else min(budget, cap), max_new, len(close), soft=a_soft)
        think_why, n_think, nudged = '', 0, 0
        out, text, dec_from = list(given), opening, len(given)
        in_think = req['think'] and req['raw'] is None
        think_open = in_think                                     # still inside <think> (the prompt opened it)
        think_end = -1                                            # index of '</think>' in text
        reasoning, content, sent_r, sent_c = opening, '', len(opening), 0
        finish, stop_hit = 'length', None
        stops, tools = req['stop'], req['tools']
        rep = TextLoop()
        begin, shut = req.get('begin'), self.tok('\n</function>\n</tool_call>', add_special_tokens=False).input_ids
        verify, tail = req.get('verify'), None                    # tail: what closes the call that the server began
        if req.get('verify_now') and len(verify[1]) + 600 < max_new:
            adds = (self.close_think if think_open else []) + verify[1]; tail = self.tok(V_END, add_special_tokens=False).input_ids; verify = None
            out += adds
            yield from self._feed(dict(req, ids=req['ids'] + out, keys=req['keys'] + out), len(ids) + len(out), cancel)
            if think_open: think_open, think_why, n_think = False, 'model', len(given)
        while len(out) < max_new:
            if cancel.is_set(): finish = 'cancelled'; break
            forced = None                                         # words of the server: the beginning of a report, or the end of a call before the model adds fields of its own
            if begin and not think_open and (not in_think or think_end >= 0): forced, begin = begin, None
            elif tail and content.rstrip().endswith('</parameter>') and content.count('\n</parameter>') >= 3: forced, tail = shut, None
            cur = self._sample(req['temperature'], req['top_p'], req['top_k'], req['min_p'], gen) if not forced else -1
            due = not forced and think_open and cur != self.think_id and cur not in self.end_ids and limit.reached(cur, len(out), text, dec_from == len(out), self.tok.decode)
            adds = forced
            if not forced and cur in self.end_ids and not think_open and (not in_think or think_end >= 0):
                if tail: adds, tail = (tail if '</tool_call>' not in content else None), None
                elif verify and content and '<tool_call>' not in content and len(out) + len(verify[1]) + 600 < max_new:
                    adds = verify[1]; log(f'[{req.get("rid", "-")}] finished work: ' + ('asks the user whether to check it' if verify[0] == 'ask' else 'starts the tester'))
                    if verify[0] == 'start': tail = self.tok(V_END, add_special_tokens=False).input_ids
                    verify = None
            if adds:                                              # the server writes this part of the answer instead of the end
                out += adds
                yield from self._feed(dict(req, ids=req['ids'] + out, keys=req['keys'] + out), len(ids) + len(out), cancel)
            elif due == 'nudge':
                for t in self.tok(NUDGES[nudged], add_special_tokens=False).input_ids:
                    yield t; out.append(t)
                nudged = min(nudged + 1, len(NUDGES) - 1)
            elif due:
                think_open, think_why, n_think = False, limit.why, len(out)     # budget used up or a loop: close the think block instead of cur
                for t in close:
                    yield t; out.append(t)
            else:
                yield cur
                if cur in self.end_ids: finish = 'stop'; break
                out.append(cur)
                if not think_open and rep.stuck(cur, '<tool_call>' in content):       # writes the same again and again: end here, a cut call counts as "too long"
                    finish = 'length' if '<tool_call>' in content else 'stop'
                    log(f'[{req.get("rid", "-")}] the answer repeats itself (block of {rep.period} tokens): stopped after {len(out)} tokens'); break
            chunk = self.tok.decode(out[dec_from:])
            whole = adds and '</tool_call>' in chunk
            if chunk.endswith('�'): continue              # an incomplete UTF-8 character: wait for the next token
            text += chunk; dec_from = len(out)
            self.now[req.get('rid')] = ('thinking' if think_open else 'tool' if tools and '<tool_call>' in content else 'writing', text)
            if in_think and think_end < 0:
                think_end = text.find('</think>', max(0, len(text) - len(chunk) - 8))
                if think_end >= 0:
                    if think_open: think_why, n_think = 'model', len(out) - 1
                    think_open = False
            if in_think:
                reasoning = text if think_end < 0 else text[:think_end]
                content = '' if think_end < 0 else text[think_end + 8:].lstrip()
            else:
                content = text.lstrip()
            if stops and content:
                hits = [(content.find(s), s) for s in stops if s in content[-(len(chunk) + max(map(len, stops)) + 1):] or s in content]
                hits = [h for h in hits if h[0] >= 0]
                if hits:
                    pos, stop_hit = min(hits); content = content[:pos]; finish = 'stop'; break
            r = reasoning.lstrip('\n')
            if think_open: r = r[:_held(r, '</think>')]
            if len(r) > sent_r: emit('reasoning', r[sent_r:]); sent_r = len(r)
            k = content.find('<tool_call>') if tools else -1
            vis = content[:k].rstrip() if k >= 0 else (content[:_held(content, '<tool_call>')] if tools else content)
            if stops: vis = vis[:min(_held(vis, s) for s in stops)]
            if len(vis) > sent_c: emit('content', vis[sent_c:]); sent_c = len(vis)
            if whole: finish = 'stop'; break
        if self.ctx[-1] not in self.end_ids:                     # cut, stopped or cancelled: close the turn in the cache
            yield self.end_id
        calls = parse_calls(content, tools) if tools and '<tool_call>' in content else []
        k = content.find('<tool_call>') if tools else -1
        vis = (content if k < 0 else content[:k]).rstrip()
        if len(vis) > sent_c: emit('content', vis[sent_c:])
        if calls and finish == 'stop': finish = 'tool_calls'
        n_gen = len(out)
        dt = max(1e-6, time.time() - t_gen)
        if in_think and not think_why: think_why, n_think = 'unfinished', n_gen     # cancelled, or the model ended its turn inside <think>
        with self.lock:
            if in_think:
                self.stats['think_ends'] = {k: v + (k == think_why) for k, v in self.stats['think_ends'].items()}
                self.stats['last_think'] = {'request': req.get('rid'), 'end': think_why, 'tokens': n_think}
            self.stats['requests'] += 1; self.stats['prompt_tokens'] += len(ids); self.stats['cached_tokens'] += cached
            self.stats['gen_tokens'] += n_gen; self.stats['last_tok_s'] = round(n_gen / dt, 1)
            first = next((_plain(m['content']) for m in req['messages'] if m['role'] == 'user'), '') if req.get('messages') else ''
            for k in [k for k in list(self.now) if k != req.get('rid') and k not in {c.req.get('rid') for c in self.sched.active()}]: self.now.pop(k, None)      # finished or broken ones
            self.recent.append({'id': req.get('rid'), 'at': round(time.time()), 'who': 'helper' if first.startswith(SUBAGENT) else 'agent' if tools else 'chat', 'prompt': len(ids), 'cached': cached,
                                'read_s': round(t_gen - t_start, 1), 'tokens': n_gen, 'think': n_think if in_think else 0, 'write_s': round(dt, 1), 'finish': finish, 'tools': [n for n, _ in calls][:6]})
        log(f'[{req.get("rid", "-")}] {len(ids)} prompt tokens ({cached} cached via {how}), read {t_gen - t_start:.1f}s; '
            f'{n_gen} generated, {n_gen / dt:.1f} tok/s; '
            + (f'thought {n_think}, ended by {think_why}; ' if in_think else '') + f'finish {finish}' + (f', {len(calls)} tool call(s)' if calls else ''))
        return {'reasoning': reasoning.strip() if in_think else '', 'content': vis, 'calls': calls, 'finish': finish,
                'stop_hit': stop_hit, 'prompt_tokens': len(ids), 'cached_tokens': cached, 'completion_tokens': n_gen,
                'think_end': think_why, 'think_tokens': n_think}


# ====================================================================================================== HTTP
DISCONNECT = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = f'ornith-serve/{__version__}'
    S = None   # Server

    def log_message(self, *a): pass

    # ---------------------------------------------------------------- basics
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b)))
        self.send_header('Access-Control-Allow-Origin', '*')
        if code == 503: self.send_header('Retry-After', '5')
        self.end_headers(); self.wfile.write(b)

    def _err(self, code, msg, anthropic=False):
        p = self.path.split('?')[0]
        if p.startswith('/v1beta') or G_PATH.search(p):                             # Google's error shape
            anthropic = None
            st = {400: 'INVALID_ARGUMENT', 401: 'UNAUTHENTICATED', 404: 'NOT_FOUND', 413: 'INVALID_ARGUMENT', 429: 'RESOURCE_EXHAUSTED', 501: 'UNIMPLEMENTED', 503: 'UNAVAILABLE'}.get(code, 'INTERNAL')
        kind = {400: 'invalid_request_error', 401: 'authentication_error', 404: 'not_found_error', 413: 'request_too_large',
                429: 'rate_limit_error', 503: 'overloaded_error'}.get(code, 'api_error')
        if code >= 500 and code != 503:
            with self.S.lock: self.S.stats['errors'] += 1
        if self.path.startswith('/api/'): self._send(code, {'error': msg})          # Ollama's error shape
        elif anthropic is None: self._send(code, {'error': {'code': code, 'message': msg, 'status': st}})
        elif anthropic: self._send(code, {'type': 'error', 'error': {'type': kind, 'message': msg}})
        else: self._send(code, {'error': {'message': msg, 'type': kind, 'code': code}})

    def _auth(self):
        key = self.S.a.api_key
        if not key: return True
        got = self.headers.get('x-api-key') or self.headers.get('x-goog-api-key') or parse_qs(urlsplit(self.path).query).get('key', [''])[0] or (self.headers.get('Authorization') or '').removeprefix('Bearer ').strip()
        return got == key

    def _body(self):
        if 'chunked' in (self.headers.get('Transfer-Encoding') or '').lower():
            data = b''
            while True:
                n = int(self.rfile.readline().split(b';')[0].strip() or b'0', 16)
                if n == 0: self.rfile.readline(); break
                data += self.rfile.read(n); self.rfile.readline()
                if len(data) > MAX_BODY: raise OverflowError
            return data
        n = int(self.headers.get('Content-Length') or 0)
        if n > MAX_BODY: raise OverflowError
        return self.rfile.read(n)

    def do_OPTIONS(self):
        self.send_response(204)
        for h, v in (('Access-Control-Allow-Origin', '*'), ('Access-Control-Allow-Methods', 'GET, POST, OPTIONS'),
                     ('Access-Control-Allow-Headers', '*'), ('Content-Length', '0')):
            self.send_header(h, v)
        self.end_headers()

    def do_GET(self):
        p = self.path.split('?')[0].rstrip('/')
        if p == '/panel' or (p == '' and 'text/html' in (self.headers.get('Accept') or '')):   # settings panel for browsers
            try:
                page = open(os.path.join(HERE, 'panel.html'), 'rb').read()
            except OSError:
                return self._err(404, 'panel.html is missing')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8'); self.send_header('Content-Length', str(len(page)))
            self.end_headers(); self.wfile.write(page); return
        if p == '':
            return self._send(200, {'name': 'ornith-serve', 'version': __version__, 'model': MODEL_ID, 'status': STATUS['state'],
                                    'openai_base_url': f'http://{self.headers.get("Host")}/v1', 'anthropic_base_url': f'http://{self.headers.get("Host")}',
                                    'endpoints': ['GET /v1/models', 'POST /v1/chat/completions', 'POST /v1/completions', 'POST /v1/messages',
                                                  'POST /v1/messages/count_tokens', 'POST /v1beta/models/<id>:generateContent',
                                                  'POST /v1beta/models/<id>:streamGenerateContent', 'GET /health', 'GET /ornith/status', 'POST /ornith/config']})
        if p == '/health':
            return self._send(200 if self.S.ready.is_set() else 503, {'status': STATUS['state'], 'what': STATUS['what'],
                                                                      'done': STATUS['done'], 'total': STATUS['total']})
        if not self._auth(): return self._err(401, 'invalid API key')
        info = {'id': MODEL_ID, 'object': 'model', 'created': 0, 'owned_by': 'local', 'type': 'model',
                'display_name': 'Ornith 1.5 35B-A3B (GTX 1070)', 'context_length': self.S.a.ctx, 'max_output_tokens': self.S.a.max_tokens}
        if p.startswith('/v1beta/models'):
            g = {'name': 'models/' + MODEL_ID, 'displayName': info['display_name'], 'version': __version__, 'inputTokenLimit': self.S.a.ctx,
                 'outputTokenLimit': self.S.a.max_tokens, 'thinking': True, 'supportedGenerationMethods': ['generateContent', 'streamGenerateContent', 'countTokens']}
            return self._send(200, {'models': [g]} if p == '/v1beta/models' else g)
        if p in ('/v1/models', '/models'): return self._send(200, {'object': 'list', 'data': [info], 'has_more': False})
        if p.startswith('/v1/models/'): return self._send(200, info)
        if p == '/ornith/status': return self._send(200, self.S.status())
        if p == '/api/version': return self._send(200, {'version': '0.12.0'})
        if p == '/api/tags': return self._send(200, {'models': [self._ollama_model()]})
        if p == '/api/ps': return self._send(200, {'models': [dict(self._ollama_model(), size_vram=7 * 2 ** 30, expires_at='2099-01-01T00:00:00Z')]
                                                    if self.S.ready.is_set() else []})
        self._err(404, f'unknown endpoint GET {p}')

    # ---------------------------------------------------------------- Ollama
    def _ollama_model(self):
        return {'name': MODEL_ID + ':latest', 'model': MODEL_ID + ':latest', 'modified_at': '2026-11-01T00:00:00Z', 'size': 23 * 2 ** 30,
                'digest': hashlib.sha256(MODEL_ID.encode()).hexdigest(),
                'details': {'parent_model': '', 'format': 'safetensors', 'family': 'qwen35moe', 'families': ['qwen35moe'],
                            'parameter_size': '35B', 'quantization_level': 'NVFP4'}}

    def _ollama_show(self):
        return self._send(200, {'modelfile': f'FROM {MODEL_ID}', 'parameters': f'temperature {self.S.a.temperature}', 'template': '{{ .Prompt }}',
                                'details': self._ollama_model()['details'],
                                'model_info': {'general.architecture': 'qwen35moe', 'general.parameter_count': 35_000_000_000,
                                               'qwen35moe.context_length': self.S.a.ctx},
                                'capabilities': ['completion', 'tools', 'thinking', 'vision']})

    def _ollama(self, body, generate=False):
        ob = ollama_to_openai(body, generate)
        if generate and body.get('raw'):
            raw = body.get('prompt') or ''
            if not raw: raise BadRequest('prompt must not be empty')
            req = build_request(self.S.a, dict(ob, max_tokens=ob.get('max_tokens') or 256), [], [])
            req['think'] = False
        else:
            msgs, tools = openai_to_chat(ob)
            req, raw = build_request(self.S.a, ob, msgs, tools), None
        try:
            req = self._prepare_req(req, raw)
        except QueueFull:
            return self._send(429, {'error': 'too many requests are waiting'})
        model, t0 = body.get('model') or MODEL_ID + ':latest', time.time()
        now = lambda: time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        key = 'response' if generate else 'message'

        def piece(content='', thinking=''):
            if generate: return {'model': model, 'created_at': now(), 'response': content, **({'thinking': thinking} if thinking else {}), 'done': False}
            m = {'role': 'assistant', 'content': content}
            if thinking: m['thinking'] = thinking
            return {'model': model, 'created_at': now(), 'message': m, 'done': False}

        def final(r, streamed):
            out = piece('' if streamed else r['content'], '' if streamed or req['hide_reasoning'] else r['reasoning'])
            if r['calls'] and not generate:
                out['message']['tool_calls'] = [{'function': {'name': n, 'arguments': a}} for n, a in r['calls']]
            ns = lambda s: int(s * 1e9)
            out.update(done=True, done_reason={'length': 'length'}.get(r['finish'], 'stop'), total_duration=ns(time.time() - t0),
                       load_duration=0, prompt_eval_count=r['prompt_tokens'] - r['cached_tokens'], eval_count=r['completion_tokens'])
            if generate: out['context'] = []
            return out
        if body.get('stream') is False:                           # Ollama streams unless told otherwise
            r = self._run(req, lambda k, t: None)
            return self._send(200, final(r, False))
        self.send_response(200)
        self.send_header('Content-Type', 'application/x-ndjson'); self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Connection', 'close'); self.end_headers()
        self.close_connection = True

        def line(obj):
            self.wfile.write((json.dumps(obj) + '\n').encode()); self.wfile.flush()

        def ev(kind, text):
            if kind == 'content': line(piece(text))
            elif not req['hide_reasoning']: line(piece('', text))
        try:
            r = self._run(req, ev, lambda: line(piece()))
        except DISCONNECT:
            return
        except Exception as ex:
            line({'error': f'{type(ex).__name__}: {ex}'}); return
        line(final(r, True))

    def do_POST(self):
        p = self.path.split('?')[0].rstrip('/')
        anthropic = p.startswith('/v1/messages')
        if not self._auth(): return self._err(401, 'invalid API key', anthropic)
        try:
            raw = self._body()
            body = json.loads(raw or b'{}')
            if not isinstance(body, dict): raise ValueError
        except OverflowError:
            return self._err(413, f'request body larger than {MAX_BODY // 2 ** 20} MB', anthropic)
        except ValueError:
            return self._err(400, 'body is not a valid JSON object', anthropic)
        if not self.S.ready.is_set():
            return self._err(503, f'model is {STATUS["state"]}: {STATUS["what"]}', anthropic)
        try:
            if p in ('/v1/chat/completions', '/chat/completions'): return self._openai_chat(body)
            if p in ('/v1/completions', '/completions'): return self._openai_completion(body)
            if p == '/v1/messages': return self._anthropic(body)
            if p == '/v1/messages/count_tokens':
                msgs, tools = anthropic_to_chat(body)
                return self._send(200, {'input_tokens': self.S.count_tokens(msgs, tools)})
            m = G_PATH.match(p)
            if m and m.group(2) in ('generateContent', 'streamGenerateContent'): return self._gemini(body, m.group(1), m.group(2)[0] == 's')
            if m and m.group(2) == 'countTokens':
                msgs, tools = openai_to_chat(gemini_to_openai(_either(body, 'generateContentRequest') or body))
                return self._send(200, {'totalTokens': self.S.count_tokens(msgs, tools)})
            if p == '/ornith/config': return self._send(200, self.S.call(self.S.configure, body))
            if p == '/api/chat': return self._ollama(body)
            if p == '/api/generate': return self._ollama(body, generate=True)
            if p == '/api/show': return self._ollama_show()
            if p in ('/api/embed', '/api/embeddings', '/api/pull', '/api/push', '/api/create', '/api/copy', '/api/delete'):
                return self._send(501, {'error': f'{p} is not supported by ornith-serve (one built-in model, no embeddings)'})
        except BadRequest as ex:
            return self._err(400, str(ex), anthropic)
        except DISCONNECT:
            return
        except Exception as ex:
            traceback.print_exc()
            return self._err(500, f'{type(ex).__name__}: {ex}', anthropic)
        self._err(404, f'unknown endpoint POST {p}', anthropic)

    # ---------------------------------------------------------------- running a request
    def _prepare_req(self, req, raw=None):
        """validate + tokenize on this thread, so errors come back as a clean 400 before any streaming starts"""
        if self.S.queue_len >= self.S.a.max_queue: raise QueueFull
        req['rid'] = uuid.uuid4().hex[:8]
        return self.S.render(req, raw)

    def _run(self, req, on_event, on_idle=None):
        """run the request on the GPU thread; on_event(kind, text) is called on this thread, on_idle() every KEEPALIVE_S
        seconds without events (streaming pings). A client that disconnects cancels the request."""
        evq, cancel = queue.Queue(), threading.Event()
        with self.S.lock: self.S.queue_len += 1
        try:
            out = self.S.submit(self.S.generate, req, lambda k, t: evq.put((k, t)), cancel)
            last = time.time()
            while True:
                try:
                    kind, val = out.get(timeout=0.05)
                except queue.Empty:
                    kind = None
                try:
                    while not evq.empty():
                        on_event(*evq.get()); last = time.time()
                    if kind is None and on_idle and time.time() - last > KEEPALIVE_S:
                        on_idle(); last = time.time()
                except DISCONNECT:
                    cancel.set(); out.get(); raise
                if kind is not None: break
        finally:
            with self.S.lock: self.S.queue_len -= 1
        if kind == 'err': raise val
        return val

    def _sse_start(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-cache')
        self.send_header('Access-Control-Allow-Origin', '*'); self.send_header('Connection', 'close')
        self.send_header('X-Accel-Buffering', 'no')
        self.end_headers()
        self.close_connection = True

    def _sse(self, data, event=None):
        msg = (f'event: {event}\n' if event else '') + f'data: {data if isinstance(data, str) else json.dumps(data)}\n\n'
        self.wfile.write(msg.encode()); self.wfile.flush()

    def _ping(self):
        self.wfile.write(b': ping\n\n'); self.wfile.flush()

    # ---------------------------------------------------------------- OpenAI
    def _openai_chat(self, body):
        msgs, tools = openai_to_chat(body)
        try:
            req = self._prepare_req(build_request(self.S.a, body, msgs, tools))
        except QueueFull:
            return self._err(429, f'{self.S.queue_len} requests are already waiting (--max-queue {self.S.a.max_queue})')
        cid, created = 'chatcmpl-' + req['rid'] + uuid.uuid4().hex[:16], int(time.time())
        model = body.get('model') or MODEL_ID
        hide = req['hide_reasoning']
        fin = {'cancelled': 'stop'}

        def usage(r):
            return {'prompt_tokens': r['prompt_tokens'], 'completion_tokens': r['completion_tokens'],
                    'total_tokens': r['prompt_tokens'] + r['completion_tokens'],
                    'prompt_tokens_details': {'cached_tokens': r['cached_tokens']}}

        def tool_calls(r):
            return [{'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function', 'function': {'name': n, 'arguments': json.dumps(a, ensure_ascii=False)}}
                    for n, a in r['calls']]
        if not body.get('stream'):
            r = self._run(req, lambda k, t: None)
            msg = {'role': 'assistant', 'content': r['content'] or (None if r['calls'] else '')}
            if r['reasoning'] and not hide: msg['reasoning_content'] = msg['reasoning'] = r['reasoning']
            if r['calls']: msg['tool_calls'] = tool_calls(r)
            return self._send(200, {'id': cid, 'object': 'chat.completion', 'created': created, 'model': model,
                                    'choices': [{'index': 0, 'message': msg, 'logprobs': None, 'finish_reason': fin.get(r['finish'], r['finish'])}],
                                    'usage': usage(r)})
        self._sse_start()

        def chunk(delta, finish=None, **extra):
            return {'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model,
                    'choices': [{'index': 0, 'delta': delta, 'logprobs': None, 'finish_reason': finish}], **extra}
        self._sse(chunk({'role': 'assistant', 'content': ''}))

        def ev(kind, text):
            if kind == 'reasoning' and not hide: self._sse(chunk({'reasoning_content': text, 'reasoning': text}))
            elif kind == 'content': self._sse(chunk({'content': text}))
        try:
            r = self._run(req, ev, self._ping)
        except DISCONNECT:
            return
        except Exception as ex:
            if not isinstance(ex, BadRequest): traceback.print_exc()
            self._sse({'error': {'message': f'{type(ex).__name__}: {ex}', 'type': 'server_error'}}); self._sse('[DONE]'); return
        if r['calls']:
            self._sse(chunk({'tool_calls': [dict(c, index=i) for i, c in enumerate(tool_calls(r))]}))
        self._sse(chunk({}, fin.get(r['finish'], r['finish'])))
        if (body.get('stream_options') or {}).get('include_usage'):
            self._sse({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [], 'usage': usage(r)})
        self._sse('[DONE]')

    def _openai_completion(self, body):
        prompt = body.get('prompt', '')
        if isinstance(prompt, list) and all(isinstance(x, str) for x in prompt): prompt = ''.join(prompt)
        if not isinstance(prompt, str) or not prompt: raise BadRequest('prompt must be a non-empty string')
        req = build_request(self.S.a, dict(body, max_tokens=body.get('max_tokens') or 256), [], [])
        req['think'] = False
        try:
            req = self._prepare_req(req, raw=prompt)
        except QueueFull:
            return self._err(429, 'too many requests are waiting')
        cid, created, model = 'cmpl-' + req['rid'], int(time.time()), body.get('model') or MODEL_ID
        fin = {'cancelled': 'stop'}

        def piece(text, finish=None):
            return {'id': cid, 'object': 'text_completion', 'created': created, 'model': model,
                    'choices': [{'index': 0, 'text': text, 'logprobs': None, 'finish_reason': finish}]}
        if not body.get('stream'):
            r = self._run(req, lambda k, t: None)
            out = piece(r['content'], fin.get(r['finish'], r['finish']))
            out['usage'] = {'prompt_tokens': r['prompt_tokens'], 'completion_tokens': r['completion_tokens'],
                            'total_tokens': r['prompt_tokens'] + r['completion_tokens']}
            return self._send(200, out)
        self._sse_start()
        try:
            r = self._run(req, lambda k, t: k == 'content' and self._sse(piece(t)), self._ping)
        except DISCONNECT:
            return
        except Exception as ex:
            self._sse({'error': {'message': f'{type(ex).__name__}: {ex}', 'type': 'server_error'}}); self._sse('[DONE]'); return
        self._sse(piece('', fin.get(r['finish'], r['finish'])))
        self._sse('[DONE]')

    # ---------------------------------------------------------------- Google
    def _early(self, fn, start, ping):
        """run fn (reading files can take minutes) on its own thread; if it is not done after KEEPALIVE_S, open the stream with
        start() and ping, so the client does not give up. Quick errors still come back as a clean 400"""
        box = queue.Queue()

        def work():
            try: box.put((fn(), None))
            except BaseException as ex: box.put((None, ex))
        threading.Thread(target=work, daemon=True).start()
        while True:
            try: val, ex = box.get(timeout=KEEPALIVE_S); break
            except queue.Empty: start(); ping()
        if ex is not None: raise ex
        return val

    def _gemini(self, body, model, stream):
        sse = parse_qs(urlsplit(self.path).query).get('alt', [''])[0] == 'sse'          # without it Google streams one JSON array
        rid, opened = uuid.uuid4().hex, []

        def prep():
            ob = gemini_to_openai(body)
            return self._prepare_req(build_request(self.S.a, ob, *openai_to_chat(ob)))

        def start():
            if opened: return
            if sse: self._sse_start()
            else:
                self.send_response(200)
                self.send_header('Content-Type', 'application/json'); self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Connection', 'close'); self.end_headers()
                self.close_connection = True
            opened.append(0)

        def put(obj):
            if sse: self._sse(obj)
            else: self.wfile.write((('[' if opened[0] == 0 else ',\n') + json.dumps(obj)).encode()); self.wfile.flush()
            opened[0] += 1

        def ping():
            if sse: self._ping()
            else: self.wfile.write(b'\n'); self.wfile.flush()

        def chunk(parts, **extra):
            c = {'index': 0, 'content': {'role': 'model', 'parts': parts}}
            if 'finish' in extra: c['finishReason'] = extra.pop('finish')
            return {'candidates': [c], **extra, 'modelVersion': model, 'responseId': rid}

        def usage(r):
            with self.S.tok_lock: th = min(r['completion_tokens'], len(self.S.tok_http(r['reasoning'], add_special_tokens=False).input_ids)) if r['reasoning'] else 0
            return {'promptTokenCount': r['prompt_tokens'], 'cachedContentTokenCount': r['cached_tokens'], 'candidatesTokenCount': r['completion_tokens'] - th,
                    'thoughtsTokenCount': th, 'totalTokenCount': r['prompt_tokens'] + r['completion_tokens']}

        def end(r, parts):
            parts += [{'functionCall': {'id': 'call_' + uuid.uuid4().hex[:24], 'name': n, 'args': a}} for n, a in r['calls']]
            return chunk(parts or [{'text': ''}], finish='MAX_TOKENS' if r['finish'] == 'length' else 'STOP', usageMetadata=usage(r))
        if not stream:
            try: req = prep()
            except QueueFull: return self._err(429, 'too many requests are waiting')
            r = self._run(req, lambda k, t: None)
            return self._send(200, end(r, ([{'text': r['reasoning'], 'thought': True}] if r['reasoning'] and not req['hide_reasoning'] else [])
                                       + ([{'text': r['content']}] if r['content'] else [])))
        try:
            req = self._early(prep, start, ping)
            start()

            def ev(kind, text):
                if kind == 'content': put(chunk([{'text': text}]))
                elif not req['hide_reasoning']: put(chunk([{'text': text, 'thought': True}]))
            put(end(self._run(req, ev, ping), []))
        except DISCONNECT:
            return
        except Exception as ex:
            if not opened:                                        # nothing sent yet: a normal error answer
                if isinstance(ex, QueueFull): return self._err(429, 'too many requests are waiting')
                raise
            if not isinstance(ex, (BadRequest, QueueFull)): traceback.print_exc()
            code, st = (400, 'INVALID_ARGUMENT') if isinstance(ex, BadRequest) else (429, 'RESOURCE_EXHAUSTED') if isinstance(ex, QueueFull) else (500, 'INTERNAL')
            put({'error': {'code': code, 'message': str(ex) or type(ex).__name__, 'status': st}})
        if not sse: self.wfile.write(b']'); self.wfile.flush()

    # ---------------------------------------------------------------- Anthropic
    def _anthropic(self, body):
        msgs, tools = anthropic_to_chat(body)
        try:
            req = self._prepare_req(build_request(self.S.a, body, msgs, tools, anthropic=True))
        except QueueFull:
            return self._err(429, 'too many requests are waiting', True)
        mid, model = 'msg_' + req['rid'] + uuid.uuid4().hex[:16], body.get('model') or MODEL_ID

        def stop_of(r):
            if r['stop_hit']: return 'stop_sequence', r['stop_hit']
            return {'stop': 'end_turn', 'tool_calls': 'tool_use', 'length': 'max_tokens', 'cancelled': 'end_turn'}[r['finish']], None

        def usage(r):
            return {'input_tokens': r['prompt_tokens'] - r['cached_tokens'], 'output_tokens': r['completion_tokens'],
                    'cache_read_input_tokens': r['cached_tokens'], 'cache_creation_input_tokens': 0}
        if not body.get('stream'):
            r = self._run(req, lambda k, t: None)
            content = []
            if r['reasoning']: content.append({'type': 'thinking', 'thinking': r['reasoning'], 'signature': ''})
            if r['content']: content.append({'type': 'text', 'text': r['content']})
            for n, a in r['calls']: content.append({'type': 'tool_use', 'id': 'toolu_' + uuid.uuid4().hex[:24], 'name': n, 'input': a})
            stop, seq = stop_of(r)
            return self._send(200, {'id': mid, 'type': 'message', 'role': 'assistant', 'model': model, 'content': content,
                                    'stop_reason': stop, 'stop_sequence': seq, 'usage': usage(r)})
        self._sse_start()
        self._sse({'type': 'message_start', 'message': {'id': mid, 'type': 'message', 'role': 'assistant', 'model': model, 'content': [],
                                                        'stop_reason': None, 'stop_sequence': None,
                                                        'usage': {'input_tokens': len(req['ids']), 'output_tokens': 0}}}, 'message_start')
        st = {'idx': -1, 'kind': None}

        def close_block():
            if st['kind'] is None: return
            if st['kind'] == 'reasoning':
                self._sse({'type': 'content_block_delta', 'index': st['idx'], 'delta': {'type': 'signature_delta', 'signature': ''}}, 'content_block_delta')
            self._sse({'type': 'content_block_stop', 'index': st['idx']}, 'content_block_stop')
            st['kind'] = None

        def ev(kind, text):
            if st['kind'] != kind:
                close_block()
                st['idx'] += 1; st['kind'] = kind
                blk = {'type': 'thinking', 'thinking': ''} if kind == 'reasoning' else {'type': 'text', 'text': ''}
                self._sse({'type': 'content_block_start', 'index': st['idx'], 'content_block': blk}, 'content_block_start')
            d = {'type': 'thinking_delta', 'thinking': text} if kind == 'reasoning' else {'type': 'text_delta', 'text': text}
            self._sse({'type': 'content_block_delta', 'index': st['idx'], 'delta': d}, 'content_block_delta')
        try:
            r = self._run(req, ev, lambda: self._sse({'type': 'ping'}, 'ping'))
        except DISCONNECT:
            return
        except Exception as ex:
            if not isinstance(ex, BadRequest): traceback.print_exc()
            self._sse({'type': 'error', 'error': {'type': 'api_error', 'message': f'{type(ex).__name__}: {ex}'}}, 'error'); return
        close_block()
        for n, a in r['calls']:
            st['idx'] += 1
            self._sse({'type': 'content_block_start', 'index': st['idx'],
                       'content_block': {'type': 'tool_use', 'id': 'toolu_' + uuid.uuid4().hex[:24], 'name': n, 'input': {}}}, 'content_block_start')
            self._sse({'type': 'content_block_delta', 'index': st['idx'],
                       'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(a, ensure_ascii=False)}}, 'content_block_delta')
            self._sse({'type': 'content_block_stop', 'index': st['idx']}, 'content_block_stop')
        stop, seq = stop_of(r)
        self._sse({'type': 'message_delta', 'delta': {'stop_reason': stop, 'stop_sequence': seq}, 'usage': usage(r)}, 'message_delta')
        self._sse({'type': 'message_stop'}, 'message_stop')


class QueueFull(Exception):
    pass


# ====================================================================================================== main
def parse_args(argv=None):
    home = os.path.join(HERE, 'state')
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', default=os.path.join(home, 'config.json'))
    known, _ = pre.parse_known_args(argv)
    ap = argparse.ArgumentParser(description='Ornith-1.5-35B-A3B on a GTX 1070 as an OpenAI- and Anthropic-compatible server',
                                 epilog='All options can also be set in a JSON config file (--config, keys like "ram_gb"); '
                                        'the command line wins.')
    ap.add_argument('--config', default=known.config, help='JSON file with defaults for these options (default state/config.json)')
    ap.add_argument('--host', default='127.0.0.1', help='address to listen on (0.0.0.0 = whole network; then set --api-key)')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--api-key', default=os.environ.get('ORNITH_API_KEY', ''), help='require this key (Bearer, x-api-key or x-goog-api-key); env ORNITH_API_KEY')
    ap.add_argument('--ram-gb', type=float, default=13.5, help='no effect since 2.0.0: all experts (13.3 GB) are always kept in RAM. Accepted so that old config files still work')
    ap.add_argument('--free-gb', type=float, default=1.0, help='VRAM left free for Windows and other programs')
    ap.add_argument('--ctx', type=int, default=184320, help='maximum context in tokens')
    ap.add_argument('--snap-sys', type=int, default=4096, help='system prompts from this many tokens on are saved once and survive a restart, 0 = off')
    ap.add_argument('--quality', default='exact', choices=list(QUALITY) + list(QUALITY_ALIAS), help='exact = lossless; fast/turbo skip small non-VRAM experts')
    ap.add_argument('--langs', default='auto', choices=LANGS, help='output scripts: auto = CJK/other only once they appear')
    ap.add_argument('--think', default='on', choices=['on', 'off'], help='thinking default for requests that do not say')
    ap.add_argument('--ask-check', type=int, default=1, choices=(0, 1), help='1: agents take every message of the user apart and plan before they act; the main agent asks when the result is open')
    ap.add_argument('--verify', default='ask', choices=VERIFY, help='an agent built something and is about to end: off = nothing, ask = the user is asked whether the subagent `tester` shall try it out, always = it is started')
    ap.add_argument('--think-budget', type=int, default=8000, help='most thinking tokens per answer, also at high effort (never more than half of max_tokens); a request can only lower it')
    ap.add_argument('--size-note', type=int, default=1, choices=(0, 1), help='1: requests with tools get a short note in the system prompt how much fits into one reply (the limit of the client)')
    ap.add_argument('--think-soft', type=int, default=1, choices=(0, 1), help='1: at the budget the model is asked, inside its thinking, to come to a conclusion (again at 1.5 times); cut off only at twice the budget. 0: cut off at the budget')
    ap.add_argument('--think-budget-sub', type=int, default=2500, help='the same for subagents (they are told what to do and shall just do it)')
    ap.add_argument('--temperature', type=float, default=0.6, help='default sampling temperature')
    ap.add_argument('--max-tokens', type=int, default=32768, help='default answer limit')
    ap.add_argument('--max-queue', type=int, default=16, help='requests that may wait for the GPU; more get 429')
    ap.add_argument('--agents', type=int, default=2, help='requests answered at the same time, 1-8 (1 = one after the other)')
    ap.add_argument('--agents-ctx', type=int, default=0, help='context tokens they share (0 = as --ctx); a request that needs more runs alone')
    ap.add_argument('--agents-hold', type=float, default=10.0, help='seconds with at most one request until the engine goes back to single mode')
    ap.add_argument('--takt', default='fixed', choices=multi.TAKTS, help='reading a prompt while others generate: cap = pieces of about --read-stall seconds, fixed = 4096 tokens, layers = the others go on between the layers (needs engine_takt)')
    ap.add_argument('--read-stall', type=float, default=1.5, help='takt cap: seconds a piece may take while others generate (but see --read-min)')
    ap.add_argument('--read-min', type=int, default=multi.MIN_PIECE, help='takt cap: smallest piece of a long prompt; 256 keeps stalls short behind a very long context, at about half the reading speed')
    ap.add_argument('--read-share', type=float, default=0.0, help='seconds the others generate per second of reading; 0 = automatic, by the work waiting on both sides')
    ap.add_argument('--max-image-pixels', type=int, default=1024 * 1024, help='images are scaled down to this many pixels (1 MP ~ 1000 tokens)')
    ap.add_argument('--video-frames', type=int, default=12, help='most frames shown of a video (one per second until then)')
    ap.add_argument('--video-pixels', type=int, default=640 * 360, help='size of a video frame in pixels (640x360 ~ 220 tokens)')
    ap.add_argument('--media-minutes', type=float, default=30, help='most minutes of sound that are transcribed per file')
    ap.add_argument('--asr', default='auto', help='speech recognizer: auto = a Python with faster-whisper, off, or the path of a program (see media.py)')
    ap.add_argument('--asr-model', default='small', help='Whisper model that is already on this PC: name or folder (nothing is downloaded)')
    ap.add_argument('--cache', default='on', choices=['on', 'off'], help='prefix cache (checkpoints, parking, snapshots); off = read every prompt in full')
    ap.add_argument('--park-gb', type=float, default=2.0, help='RAM for exact copies of recent conversations')
    ap.add_argument('--live-ckpts', type=int, default=4, help='checkpoints kept inside the current conversation')
    ap.add_argument('--snapshots', default=os.path.join(home, 'snapshots'), help="folder for compressed conversation snapshots ('' = off)")
    ap.add_argument('--snap-mode', default='exact', choices=list(SNAP_MODES), help='exact = bit-identical; packed = ~40 %% of the size, costs about 1-2 %% perplexity')
    ap.add_argument('--snap-idle', type=float, default=1800, help='seconds without a request until the conversations in RAM are saved (else only when the server stops)')
    ap.add_argument('--snap-cap-gb', type=float, default=100.0, help='disk cap for all snapshots (oldest go first)')
    ap.add_argument('--snap-grow', type=int, default=4096, help='save again only after this many new tokens (spares the SSD)')
    ap.add_argument('--snap-min', type=int, default=16384, help='only snapshot conversations with at least this many tokens')
    ap.add_argument('--force', action='store_true', help='start on a GPU other than a GTX 1070-class Pascal card')
    ap.add_argument('--bench', action='store_true', help='measure start-up, prompt reading and answer speed (all quality modes), then exit')
    ap.add_argument('--fake', action='store_true', help='developer mode: no GPU or weights; a fake engine answers with a fixed text')
    if os.path.isfile(known.config):
        try:
            cfg = json.load(open(known.config, encoding='utf-8'))
        except ValueError as ex:
            raise SystemExit(f'config file {known.config} is not valid JSON: {ex}')
        dests = {a.dest for a in ap._actions}
        bad = [k for k in cfg if k.replace('-', '_') not in dests]
        if bad: raise SystemExit(f'config file {known.config}: unknown option(s) {bad}')
        for k in ('think', 'cache'):
            if k in cfg and isinstance(cfg[k], bool): cfg[k] = 'on' if cfg[k] else 'off'
        ap.set_defaults(**{k.replace('-', '_'): v for k, v in cfg.items()})
    a = ap.parse_args(argv)
    if a.quality not in list(QUALITY) + list(QUALITY_ALIAS): ap.error(f'--quality must be one of {list(QUALITY)}')
    if a.langs not in LANGS: ap.error(f'--langs must be one of {list(LANGS)}')
    if a.host not in ('127.0.0.1', 'localhost', '::1') and not a.api_key:
        log(f'warning: listening on {a.host} without --api-key: everyone in the network can use the model')
    a.home = home
    a.think = a.think in ('on', True)
    a.cache = a.cache in ('on', True)
    a.think_budget, a.think_budget_sub = max(16, a.think_budget), max(16, a.think_budget_sub)
    if not a.cache: a.snapshots = ''
    a.quality = QUALITY_ALIAS.get(a.quality, a.quality)
    a.ram_gb = min(13.5, max(0.5, a.ram_gb))
    a.agents = min(MAX_AGENTS, max(1, a.agents))
    if not a.agents_ctx: a.agents_ctx = 2 * a.ctx if os.environ['KVB'] == '4' else a.ctx     # 4 x half a context
    a.exit_on_error = False
    os.makedirs(home, exist_ok=True)
    return a


class HTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False                                   # Windows: SO_REUSEADDR would let a second server share the port
    daemon_threads = True

    def handle_error(self, request, client_address):              # a client that hangs up is normal: no traceback
        if not isinstance(sys.exc_info()[1], DISCONNECT): super().handle_error(request, client_address)

    def server_bind(self):
        import socket
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'): self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        elif os.name != 'nt': self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # POSIX: fast restart is safe
        super().server_bind()


def serve(a, engine=None, prefill=None, tok=None):
    """bind the port first (a busy port fails at once, before minutes of model loading), then load in the background"""
    handler = type('BoundHandler', (Handler,), {})
    try:
        httpd = HTTPServer((a.host, a.port), handler)
    except OSError as ex:
        raise SystemExit(f'cannot listen on {a.host}:{a.port}: {ex} (another server running? use --port)')
    if getattr(a, 'fake', False) and engine is None:
        from fake_engine import FakeEngine, FakePrefill, FakeVision, tokenizer
        tok = tokenizer(); engine = FakeEngine(tok, max_ctx=a.ctx); prefill = FakePrefill(engine)
        a.snapshots = ''
        log('developer mode: fake engine, no model')
    media.CFG.update(frames=max(1, a.video_frames), pixels=max(16384, a.video_pixels), minutes=max(0.1, a.media_minutes), asr=a.asr, model=a.asr_model)
    S = Server(a, engine, prefill, tok)
    if getattr(a, 'fake', False): S.vision = FakeVision()
    handler.S = S
    log(f'ornith-serve {__version__} listening on http://{a.host}:{a.port} (loading the model; GET /health shows progress)')
    return S, httpd


BENCH_TEXT = ('The history of railways began with wooden wagonways in the sixteenth century and grew into the steam age. ' * 40)


def bench(a):
    """--bench: start the engine, measure start-up, prompt reading and answer speed in each quality mode, print a report"""
    import platform, threading as th
    a.snapshots, a.port = '', 0
    S, httpd = serve(a)
    t0 = time.time()
    while not S.ready.is_set():
        if STATUS['state'] == 'error': raise SystemExit('start failed: ' + STATUS['what'])
        time.sleep(0.5)
    rep = {'version': __version__, 'startup_s': round(time.time() - t0, 1), 'ram_gb': a.ram_gb, 'os': platform.platform()}
    try:
        import torch
        rep['gpu'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    noop = th.Event()

    def ask(text, n, quality):
        req = build_request(a, {'max_tokens': n, 'temperature': 0, 'reasoning_effort': 'none', 'ornith': {'quality': quality}},
                            [{'role': 'user', 'content': text}], [])
        S.render(req)
        S.call(S._prepare_fresh)
        t = time.time()
        r = S.call(S.generate, req, lambda k, x: None, noop)
        return r, time.time() - t
    ask('Hello', 8, 'exact')                                     # warm-up
    long_prompt = BENCH_TEXT + '\nSummarise this text in one sentence.'
    for q in ('exact', 'fast', 'turbo'):
        r, dt = ask('Write a long story about a lighthouse keeper.', 256, q)
        rep[f'decode_tok_s_{q}'] = round(r['completion_tokens'] / dt, 1)
        log(f'{q}: {rep[f"decode_tok_s_{q}"]} tok/s ({r["completion_tokens"]} tokens)')
    S.call(S._prepare_fresh)
    req = build_request(a, {'max_tokens': 1, 'temperature': 0, 'reasoning_effort': 'none'}, [{'role': 'user', 'content': long_prompt}], [])
    S.render(req)
    t = time.time(); S.call(S.generate, req, lambda k, x: None, noop)
    rep['prompt_tokens'] = len(req['ids']); rep['prefill_tok_s'] = round(len(req['ids']) / (time.time() - t), 1)
    print('\n' + json.dumps(rep, indent=1))
    print('\nPaste this block into an issue or discussion to compare your numbers.')
    httpd.server_close()
    S.call(S.shutdown)


def on_window_close(srv):
    """Windows gives a console program about 5 s when its window is closed: use them to save the open conversation"""
    if os.name != 'nt': return
    import ctypes

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
    def handler(event):
        if event not in (2, 5, 6): return 0                       # window closed, log-off, shutdown (not Ctrl+C)
        if srv.ready.is_set():
            try: srv.submit(srv.shutdown, True).get(timeout=4.5); log('window closed: conversation saved')
            except queue.Empty: pass
        return 0
    on_window_close.keep = handler                                # must not be garbage-collected
    ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, 1)


def main():
    if os.name == 'nt':                                       # started by a program that ignores Ctrl+C, this one would ignore it too and could not be stopped cleanly
        import ctypes; ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    args = parse_args()
    args.exit_on_error = True
    if args.bench: return bench(args)
    srv, httpd = serve(args)
    on_window_close(srv)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log('stopping (finishing the current answer and snapshot writes) ...')
    finally:
        httpd.server_close()
        if srv.ready.is_set(): srv.call(srv.shutdown)


if __name__ == '__main__':
    main()
