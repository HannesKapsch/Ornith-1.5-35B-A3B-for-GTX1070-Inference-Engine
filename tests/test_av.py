"""Tests of the Google (generateContent) format and of video / audio attachments with the fake engine: no GPU, no weights.
Run: python test_av.py   (needs the tokenizer files and ffmpeg; the clips are made here)"""
import base64, glob, http.client, io, json, os, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ornith_serve as osv, media
from fake_engine import FakeEngine, FakePrefill, FakeVision, state_hash, tokenizer
from PIL import Image

TOK = tokenizer()
PAD = TOK.convert_tokens_to_ids('<|image_pad|>')
E = FakeEngine(TOK)
a = osv.parse_args(['--config', 'no-such-config.json', '--port', '18761', '--snapshots', '', '--temperature', '0', '--park-gb', '1', '--ctx', '65536'])
SRV, HTTPD = osv.serve(a, E, FakePrefill(E), TOK)
threading.Thread(target=HTTPD.serve_forever, daemon=True).start()
SRV.ready.wait(10); SRV.vision = FakeVision()
URL = f'http://127.0.0.1:{a.port}'
G = f'/v1beta/models/{osv.MODEL_ID}:'
FAILS = []


def check(name, cond, info=''):
    print(('ok   ' if cond else 'FAIL ') + name + (f'  [{str(info)[:600]}]' if info != '' and not cond else ''))
    if not cond: FAILS.append(name)


def consistent(name):
    n, real = len(SRV.ctx), [PAD if t < 0 else t for t in SRV.ctx]
    check(name + ': engine state == context', int(E.conv_state) == n and int(E.S) == state_hash(real) and E.kv()[:n].tolist() == real)


def call(path, body, headers=None):
    rq = urllib.request.Request(URL + path, json.dumps(body).encode() if body is not None else None, {'Content-Type': 'application/json', **(headers or {})})
    try:
        with urllib.request.urlopen(rq) as r: return r.status, r.read().decode()
    except urllib.error.HTTPError as ex: return ex.code, ex.read().decode()


def gen(body):
    c, t = call(G + 'generateContent', body)
    return c, json.loads(t)


def sse(body):
    c, t = call(G + 'streamGenerateContent?alt=sse', body)
    return [json.loads(l[6:]) for l in t.splitlines() if l.startswith('data: ')], t


def parts_of(ev): return [p for e in ev for c in e.get('candidates', []) for p in c['content']['parts']]
def user(*p): return {'role': 'user', 'parts': [{'text': x} if isinstance(x, str) else x for x in p]}
def blob(mime, data, **kw): return {'inlineData': {'mimeType': mime, 'data': base64.b64encode(data).decode(), **kw}}
def prompt(): return TOK.decode([PAD if t < 0 else t for t in SRV.ctx])


# ---------------------------------------------------------------- 1 text: same prompt as the OpenAI format
SYS = 'You are a coding agent.'
SCHEMA = {'type': 'object', 'properties': {'path': {'type': 'string'}, 'limit': {'type': 'integer'}}, 'required': ['path']}
GT = [{'functionDeclarations': [{'name': 'read', 'description': 'read a file', 'parametersJsonSchema': SCHEMA}]}]
E.say('Let me think.\n</think>\n\nHallo!')
c, r = gen({'systemInstruction': {'parts': [{'text': SYS}]}, 'contents': [user('Hi')], 'generationConfig': {'maxOutputTokens': 8000}})
u = r['usageMetadata']
check('text: thought part + answer part + STOP', c == 200 and r['candidates'][0]['content']['parts'] == [{'text': 'Let me think.', 'thought': True}, {'text': 'Hallo!'}]
      and r['candidates'][0]['finishReason'] == 'STOP', r)
check('text: usage adds up', u['promptTokenCount'] + u['candidatesTokenCount'] + u['thoughtsTokenCount'] == u['totalTokenCount'] and u['thoughtsTokenCount'] > 0, u)
consistent('text')

fc = {'functionCall': {'id': 'c1', 'name': 'read', 'args': {'path': 'a.txt', 'limit': 5}}, 'thoughtSignature': 'skip_thought_signature_validator'}
fr = {'functionResponse': {'id': 'c1', 'name': 'read', 'response': {'name': 'read', 'content': '1: hello 42'}}}
gb = {'systemInstruction': {'parts': [{'text': SYS}]}, 'tools': GT, 'contents': [user('read a.txt'), {'role': 'model', 'parts': [{'text': 'need ', 'thought': True},
      {'text': 'it', 'thought': True}, {'text': 'Reading.'}, fc]}, {'role': 'user', 'parts': [fr, {'text': 'and now?'}]}]}
ob = {'messages': [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': 'read a.txt'},
                   {'role': 'assistant', 'content': 'Reading.', 'reasoning_content': 'need it', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'read', 'arguments': '{"path":"a.txt","limit":5}'}}]},
                   {'role': 'tool', 'tool_call_id': 'c1', 'content': '1: hello 42'}, {'role': 'user', 'content': 'and now?'}],
      'tools': [{'type': 'function', 'function': {'name': 'read', 'description': 'read a file', 'parameters': SCHEMA}}]}


def ids(o):
    m, t = osv.openai_to_chat(o)
    return SRV.render(osv.build_request(a, o, m, t))['ids']


check('same token ids as /v1/chat/completions', ids(osv.gemini_to_openai(gb)) == ids(ob))
snake = {'system_instruction': {'parts': {'text': SYS}}, 'contents': [{'role': 'user', 'parts': [{'text': 'read a.txt'}]}],
         'tools': [{'function_declarations': [{'name': 'read', 'description': 'read a file', 'parameters': {'type': 'OBJECT', 'properties':
                    {'path': {'type': 'STRING'}, 'limit': {'type': 'INTEGER'}}, 'required': ['path']}}]}]}
check('snake_case and Google types (STRING) give the same prompt', ids(osv.gemini_to_openai(snake)) == ids(dict(ob, messages=ob['messages'][:2])))

# ---------------------------------------------------------------- 2 a tool loop as OpenCode sends it, streamed
CALL = '<tool_call>\n<function=read>\n<parameter=path>\n%s\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>'
conv, cached = [user('fix the bug ' + 'word ' * 100)], []
for k, say in enumerate(['look\n</think>\n\nReading.\n\n' + CALL % 'a.txt', 'more\n</think>\n\n' + CALL % 'b.txt' + '\n' + CALL % '17', 'done\n</think>\n\nFixed.']):
    E.say(say)
    ev, raw = sse({'systemInstruction': {'parts': [{'text': SYS}]}, 'tools': GT, 'contents': conv})
    ps = parts_of(ev); fcs = [p for p in ps if 'functionCall' in p]
    cached.append(ev[-1]['usageMetadata'].get('cachedContentTokenCount'))
    check(f'loop {k}: only the last event has finishReason', [bool(e['candidates'][0].get('finishReason')) for e in ev] == [False] * (len(ev) - 1) + [True], raw)
    check(f'loop {k}: no tool XML in the text', '<' not in ''.join(p.get('text', '') for p in ps), ps)
    consistent(f'loop {k}')
    if k == 0: check('loop 0: thought, text, typed call', fcs[0]['functionCall']['name'] == 'read' and fcs[0]['functionCall']['args'] == {'path': 'a.txt', 'limit': 5} and fcs[0]['functionCall']['id'], ps)
    if k == 1: check('loop 1: two calls, string stays a string', [f['functionCall']['args']['path'] for f in fcs] == ['b.txt', '17'], ps)
    if k == 2: check('loop 2: answer', ''.join(p.get('text', '') for p in ps if not p.get('thought')) == 'Fixed.' and not fcs, ps)
    th, tx = ''.join(p['text'] for p in ps if p.get('thought')), ''.join(p.get('text', '') for p in ps if not p.get('thought'))
    conv += [{'role': 'model', 'parts': [{'text': th, 'thought': True}] + ([{'text': tx}] if tx else []) + [dict(f, thoughtSignature='x') for f in fcs]},
             {'role': 'user', 'parts': [{'functionResponse': {'id': f['functionCall']['id'], 'name': 'read', 'response': {'name': 'read', 'content': 'line'}}} for f in fcs]}]
check('loop: cached tokens grow from turn to turn', 0 < cached[1] < cached[2] and cached[1] > 100, cached)

# ---------------------------------------------------------------- 3 thinking
def think_of(tc):
    o = osv.gemini_to_openai({'contents': [user('x')], 'generationConfig': {'thinkingConfig': tc}})
    r = osv.build_request(a, o, *osv.openai_to_chat(o)); return r['think'], r['think_budget'], r['hide_reasoning']


for tc, want in [({}, (True, -1, False)), ({'thinkingBudget': 0, 'includeThoughts': False}, (False, -1, True)), ({'thinkingBudget': -1}, (True, -1, False)),
                 ({'thinkingBudget': 500, 'includeThoughts': True}, (True, 500, False)), ({'includeThoughts': True, 'thinkingLevel': 'low'}, (True, 1024, False)),
                 ({'thinkingLevel': 'HIGH'}, (True, -1, False)), ({'thinkingLevel': 'minimal'}, (False, 0, False))]:
    check(f'thinkingConfig {tc}', think_of(tc) == want, think_of(tc))
E.say('Ohne Denken.')
c, r = gen({'contents': [user('schnell')], 'generationConfig': {'thinkingConfig': {'thinkingBudget': 0, 'includeThoughts': False}}})
check('thinking off: no thought part, 0 thought tokens', r['candidates'][0]['content']['parts'] == [{'text': 'Ohne Denken.'}] and r['usageMetadata']['thoughtsTokenCount'] == 0, r)
E.say('secret\n</think>\n\nOffen.')
ev, _ = sse({'contents': [user('q')], 'generationConfig': {'thinkingConfig': {'includeThoughts': False}}})
check('includeThoughts false hides them', ''.join(p.get('text', '') for p in parts_of(ev)) == 'Offen.', ev)
E.say('a b c d e f g h\n</think>\n\nEnde.')
ev, _ = sse({'contents': [user('q2')], 'generationConfig': {'maxOutputTokens': 3}})
check('maxOutputTokens -> MAX_TOKENS', ev[-1]['candidates'][0]['finishReason'] == 'MAX_TOKENS', ev[-1])
E.say('x\n</think>\n\nEins STOP zwei')
c, r = gen({'contents': [user('s')], 'generationConfig': {'stopSequences': ['STOP'], 'responseMimeType': 'application/json', 'responseSchema': {'type': 'OBJECT'}}})
check('stopSequences + JSON instruction', r['candidates'][0]['content']['parts'][-1]['text'] == 'Eins' and '{"type": "object"}' in prompt(), (r, prompt()))

# ---------------------------------------------------------------- 4 other endpoints, errors, key
c, t = call('/v1beta/models', None); m = json.loads(t)['models'][0]
check('models list', c == 200 and m['name'] == 'models/' + osv.MODEL_ID and m['inputTokenLimit'] == 65536 and 'streamGenerateContent' in m['supportedGenerationMethods'], t)
c, t = call(G + 'countTokens', {'contents': [user('hallo')]})
check('countTokens', c == 200 and json.loads(t)['totalTokens'] > 3, t)
E.say('x\n</think>\n\nListe.')
c, t = call(G + 'streamGenerateContent', {'contents': [user('ohne alt=sse')]})
check('stream without alt=sse is one JSON array', ''.join(p.get('text', '') for p in parts_of(json.loads(t)) if not p.get('thought')) == 'Liste.', t)
for name, body in [('no contents', {}), ('bad role', {'contents': [{'role': 'robot', 'parts': [{'text': 'x'}]}]}), ('parts not a list', {'contents': [{'parts': 'x'}]}),
                   ('fileData', {'contents': [user({'fileData': {'fileUri': 'file:///C:/x.mp4'}})]}), ('candidateCount 2', {'contents': [user('x')], 'generationConfig': {'candidateCount': 2}}),
                   ('bad budget', {'contents': [user('x')], 'generationConfig': {'thinkingConfig': {'thinkingBudget': 'much'}}}),
                   ('unknown file type', {'contents': [user(blob('application/zip', b'PK'))]}), ('tools not a list', {'contents': [user('x')], 'tools': 'x'})]:
    for meth in ('generateContent', 'streamGenerateContent?alt=sse'):
        c, t = call(G + meth, body); e = json.loads(t).get('error', {})
        check(f'400 in Google shape: {name} ({meth[:6]})', c == 400 and e.get('code') == 400 and e.get('status') == 'INVALID_ARGUMENT' and e.get('message'), (c, t))
c, t = call(G + 'embedContent', {}); check('unknown method -> 404 NOT_FOUND', c == 404 and json.loads(t)['error']['status'] == 'NOT_FOUND', t)
SRV.a.api_key = 'k1'
c, t = call(G + 'generateContent', {'contents': [user('x')]})
check('wrong key -> 401 UNAUTHENTICATED', c == 401 and json.loads(t)['error']['status'] == 'UNAUTHENTICATED', t)
check('x-goog-api-key and ?key= are accepted', call('/v1beta/models', None, {'x-goog-api-key': 'k1'})[0] == 200 and call('/v1beta/models?key=k1', None)[0] == 200)
SRV.a.api_key = ''

# ---------------------------------------------------------------- 5 media, with a stub instead of the speech recognizer
TMP = tempfile.mkdtemp()


def make(name, *args):
    p = os.path.join(TMP, name)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *args, p], check=True)
    return open(p, 'rb').read()


LAV = lambda s: ['-f', 'lavfi', '-i', s]
RB = [*LAV('color=red:s=640x360:d=2'), *LAV('color=blue:s=640x360:d=2')]
clip = make('c.mp4', *RB, *LAV('sine=440:d=4'), '-filter_complex', '[0][1]concat=n=2:v=1[v]', '-map', '[v]', '-map', '2:a', '-pix_fmt', 'yuv420p')
mute = make('m.webm', *RB, '-filter_complex', '[0][1]concat=n=2:v=1[v]', '-map', '[v]', '-c:v', 'libvpx')
tone = make('t.mp3', *LAV('sine=440:d=2'))
Image.new('RGB', (64, 64), 'green').save(os.path.join(TMP, 'cover.png'))
cover = make('cov.mp3', '-i', os.path.join(TMP, 't.mp3'), '-i', os.path.join(TMP, 'cover.png'), '-map', '0', '-map', '1', '-c:v', 'png', '-disposition:v', 'attached_pic')
long_ = make('l.mp4', *LAV('testsrc=s=1920x1080:r=2:d=60'), '-pix_fmt', 'yuv420p', '-preset', 'ultrafast')
live = subprocess.run(['ffmpeg', '-v', 'error', '-i', os.path.join(TMP, 'm.webm'), '-c', 'copy', '-f', 'webm', '-live', '1', 'pipe:1'], capture_output=True, check=True).stdout
real_transcript, HEARD = media._transcript, []
media._transcript = lambda path, tmp, dur: HEARD.append(round(dur, 1)) or '(stub)\n[0:00.0 - 0:01.0] Birnbaum'

E.say('x\n</think>\n\nErst rot, dann blau.')
q = {'contents': [user('Welche Farben?', blob('video/mp4', clip))]}
c, r = gen(q); p1 = prompt(); n_ff, n_vis = sum(media.CALLS.values()), FakeVision.calls
check('video: answer', c == 200 and r['candidates'][0]['content']['parts'][-1]['text'] == 'Erst rot, dann blau.', r)
check('video: 4 frames with times, transcript after them', p1.count('<|vision_start|>') == 4 and '[0:00.5]' in p1 and '[0:03.5]' in p1 and p1.index('Birnbaum') > p1.index('[0:03.5]') and HEARD == [4.0], p1)
fr_ = media._frames(os.path.join(TMP, 'c.mp4'), 4.0)
rgb = [Image.open(io.BytesIO(b)).convert('RGB').getpixel((100, 100)) for _, b in fr_]
check('video: frames are red, red, blue, blue', [('r' if p[0] > 200 else 'b' if p[2] > 200 else '?') for p in rgb] == list('rrbb'), rgb)
consistent('video')
E.say('x\n</think>\n\nJa.'); n_ff = sum(media.CALLS.values())
c, r = gen({'contents': q['contents'] + [{'role': 'model', 'parts': [{'text': 'Erst rot, dann blau.'}]}, user('Sicher?')]})
check('video: next turn from the cache (no ffmpeg, no encoder, prefix reused)', sum(media.CALLS.values()) == n_ff and FakeVision.calls == n_vis and r['usageMetadata']['cachedContentTokenCount'] > 60,
      (r['usageMetadata'], FakeVision.calls, n_vis))
consistent('video next turn')
other = {'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'Welche Farben?'}, {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,' + base64.b64encode(clip).decode()}}]}]}
check('video_url (OpenAI format) gives the same prompt', ids(other) == ids(osv.gemini_to_openai(q)))
p = media.parts(long_, 'video/mp4'); im = Image.open(io.BytesIO(p[2]['image']))
check('long HD video: 12 frames, scaled to the pixel limit', sum(x['type'] == 'image' for x in p) == 12 and im.size == (640, 360), im.size)
p = media.parts(live, 'video/webm')
check('recording without a duration: length found, no sound track', '0:04.0 long' in p[0]['text'] and 'has none' in p[-1]['text'], p[0])
E.say('x\n</think>\n\nBirnbaum.')
c, r = gen({'contents': [user('Was wird gesagt?', blob('audio/mpeg', tone, displayName='note "1".mp3\nx'))]})
check('audio: transcript in the prompt, name on one line', c == 200 and '[audio file "note "1".mp3 x", 0:02' in prompt() and 'Birnbaum' in prompt() and '<|vision_start|>' not in prompt(), prompt())
check('mp3 with a cover picture is audio, also as video/*', all(sum(x['type'] == 'image' for x in media.parts(cover, m)) == 0 for m in ('audio/mpeg', 'video/mpeg')))
b = io.BytesIO(); Image.new('RGB', (300, 200), 'red').save(b, 'PNG')
E.say('x\n</think>\n\nBild.')
c, r = gen({'contents': [user('Lies', ''), {'role': 'model', 'parts': [fc]},
                         {'role': 'user', 'parts': [{'functionResponse': dict(fr['functionResponse'], parts=[blob('image/png', b.getvalue())])}]}]})
check('picture inside a functionResponse', c == 200 and '1: hello 42<|vision_start|>' in prompt() and sum(t < 0 for t in SRV.ctx) == 6, (r, prompt()))
b = io.BytesIO(); Image.new('RGB', (300, 200), 'white').save(b, 'PDF')
c, r = gen({'contents': [user('PDF?', blob('application/pdf', b.getvalue()))]})
check('PDF', c == 200 and '1 pages]' in prompt() and '<|vision_start|>' in prompt(), (r, prompt()))
audio = {'messages': [{'role': 'user', 'content': [{'type': 'input_audio', 'input_audio': {'data': base64.b64encode(tone).decode(), 'format': 'mp3'}}, {'type': 'text', 'text': '?'}]}]}
check('input_audio (OpenAI format)', 'Birnbaum' in TOK.decode(ids(audio)))

# ---------------------------------------------------------------- 6 hostile or broken files
secret = os.path.join(TMP, 'c.mp4').replace('\\', '/')
for name, data in [('HLS playlist naming a local file', f'#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4,\n{secret}\n#EXT-X-ENDLIST\n'.encode()),
                   ('concat script naming a local file', f"ffconcat version 1.0\nfile '{secret}'\n".encode()),
                   ('DASH manifest', b'<?xml version="1.0"?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011"><BaseURL>http://127.0.0.1:1/x.mp4</BaseURL></MPD>'),
                   ('noise', os.urandom(5000)), ('cut mp4', clip[:len(clip) // 3]), ('empty', b'')]:
    c, r = gen({'contents': [user('?', blob('video/mp4', data))]})
    check(f'400 for {name}', c == 400 and TMP not in str(r) and 'ornith_av' not in str(r), (c, r))
old, media.MAX_BYTES = media.MAX_BYTES, 1000
check('400 for a file over the size limit', gen({'contents': [user(blob('audio/mpeg', tone[:-1]))]})[0] == 400); media.MAX_BYTES = old
old, media.FRAMES_S = media.FRAMES_S, 0
c, r = gen({'contents': [user(blob('video/mp4', clip + b'\0'))]}); check('time limit -> 400', c == 400 and 'longer than' in str(r), r); media.FRAMES_S = old

# ---------------------------------------------------------------- 7 speech recognizer: missing, foreign program, broken answer, the real one
media._transcript = real_transcript
media.CFG['asr'] = 'off'
c, r = gen({'contents': [user(blob('audio/mpeg', tone))]})
check('no recognizer: audio -> clear 400', c == 400 and 'no speech recognizer' in r['error']['message'], r)
p = media.parts(clip, 'video/mp4')
check('no recognizer: a video still shows its frames, with a note', sum(x['type'] == 'image' for x in p) == 4 and 'not available: no speech recognizer' in p[-1]['text'], p[-1])
if os.name == 'nt':
    prog = os.path.join(TMP, 'my asr.cmd')
    open(prog, 'w').write('@echo off\necho loading\necho {"lang": "de", "seg": [[0, 1.5, " Hallo  Welt "]]}\n')
    media.CFG['asr'] = prog
    check('foreign recognizer program', '[0:00.0 - 0:01.5] Hallo Welt' in media.parts(tone, 'audio/mpeg')[0]['text'])
    open(prog, 'w').write('@echo off\necho {"lang": "de", "seg": [[0, 1, "A"], [9, 10, "B"]]}\n'); media.CACHE.clear()
    check('a gap in the transcript is marked', '[0:01.0 - 0:09.0] (no words recognized)\n[0:09.0 - 0:10.0] B' in media.parts(tone, 'audio/mpeg')[0]['text'])
    open(prog, 'w').write('@echo off\necho nonsense\n'); media.CACHE.clear()
    c, r = gen({'contents': [user(blob('audio/mpeg', tone))]}); check('broken recognizer answer -> 400', c == 400 and 'unreadable' in str(r), r)
media.CFG['asr'] = 'auto'
if media.recognizer():
    t0 = time.time(); p = media.parts(tone, 'audio/mpeg')
    check('real recognizer: a tone is not speech', 'no speech recognized' in p[0]['text'], p); print(f'     (faster-whisper, {time.time() - t0:.1f}s)')
    media.CFG['model'] = 'no-such-model'
    c, r = gen({'contents': [user(blob('audio/mpeg', tone))]}); check('model not on this PC -> 400, nothing downloaded', c == 400 and 'nothing is downloaded' in str(r), r)
    media.CFG['model'] = 'small'
else: print('skip real recognizer (faster-whisper not installed)')

# ---------------------------------------------------------------- 8 slow files: the stream opens early and pings
osv.KEEPALIVE_S = 0.2
real_parts, media.parts = media.parts, lambda *x: time.sleep(1) or [{'type': 'text', 'text': 'late'}]
E.say('x\n</think>\n\nDoch noch.')
ev, raw = sse({'contents': [user(blob('audio/mpeg', tone))]})
check('pings while a file is read, then the answer', raw.startswith(': ping') and 'Doch noch.' == ''.join(p.get('text', '') for p in parts_of(ev) if not p.get('thought')), raw)


def bad(*x): time.sleep(0.5); raise media.MediaError('broken')
media.parts = bad
ev, raw = sse({'contents': [user(blob('audio/mpeg', tone))]})
check('late error comes inside the stream', ev[-1].get('error', {}).get('status') == 'INVALID_ARGUMENT' and 'broken' in raw, raw)
E.delay = 0.01; media.parts = real_parts
E.say('x\n</think>\n\n' + 'wort ' * 400)
conn = http.client.HTTPConnection('127.0.0.1', a.port)
conn.request('POST', G + 'streamGenerateContent?alt=sse', json.dumps({'contents': [user('abbrechen')]}), {'Content-Type': 'application/json'})
sock = conn.sock; resp = conn.getresponse(); resp.read1(200)
import socket
sock.shutdown(socket.SHUT_RDWR); sock.close(); resp.close(); conn.close(); t0 = time.time()
while SRV.queue_len and time.time() - t0 < 10: time.sleep(0.01)
check('disconnect cancels the answer', time.time() - t0 < 3.5, time.time() - t0); E.delay = 0.0
consistent('after disconnect')
check('no temporary folders left', not glob.glob(os.path.join(glob.escape(tempfile.gettempdir()), 'ornith_av_*')))
HTTPD.shutdown(); HTTPD.server_close()
import shutil
shutil.rmtree(TMP, ignore_errors=True)
print(f'\n{len(FAILS)} failed: {FAILS}' if FAILS else '\nall passed')
sys.exit(1 if FAILS else 0)
