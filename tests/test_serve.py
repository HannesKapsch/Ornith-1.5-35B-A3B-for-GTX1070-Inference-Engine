"""API tests of ornith-serve without the model weights: a fake engine with the same interface records every token it reads.
Its 'state' is a running hash of (position, token), its KV cache stores the token of each position, so after every request
we can check that the prefix cache restored exactly the state of the conversation (nothing lost, nothing read twice).
Run: python test_serve.py   (needs only the tokenizer files in ../ornith/model)"""
import json, os, sys, threading, time, urllib.request
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE if os.path.isfile(os.path.join(HERE, 'ornith_serve.py')) else os.path.dirname(HERE)   # repository: tests/ below the server
sys.path.insert(0, ROOT)
import ornith_serve as osv

from fake_engine import FakeEngine as _FE, FakePrefill, FakeVision, state_hash, tokenizer

TOK = tokenizer()
END = TOK.convert_tokens_to_ids('<|im_end|>')
PAD = TOK.convert_tokens_to_ids('<|image_pad|>')


def FakeEngine(): return _FE(TOK)


E = FakeEngine()
PORT0 = int(os.environ.get('TEST_PORT', 18931))
a = osv.parse_args(['--config', 'no-such-config.json', '--port', str(PORT0), '--snapshots', '', '--temperature', '0', '--park-gb', '1', '--ctx', '65536'])
SRV, HTTPD = osv.serve(a, E, FakePrefill(E), TOK)
threading.Thread(target=HTTPD.serve_forever, daemon=True).start()
SRV.ready.wait(10)
URL = f'http://127.0.0.1:{a.port}'
FAILS = []


def check(name, cond, info=''):
    print(('ok   ' if cond else 'FAIL ') + name + (f'  [{info}]' if info and not cond else ''))
    if not cond: FAILS.append(name)


def consistent(name):
    """the engine holds exactly the server's context: KV positions, recurrent state and token count"""
    n = len(SRV.ctx)
    real = [PAD if t < 0 else t for t in SRV.ctx]                  # ctx holds cache keys: image pads are negative
    good = (int(E.conv_state) == n and int(E.S) == state_hash(real) and E.kv()[:n].tolist() == real)
    check(name + ': engine state == context', good, f'n={n} conv={int(E.conv_state)}')


def post(path, body, headers=None):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {'Content-Type': 'application/json', **(headers or {})})
    try:
        with urllib.request.urlopen(req) as r: return json.loads(r.read())
    except urllib.error.HTTPError as ex: print('HTTP', ex.code, ex.read()[:300]); raise


def stream(path, body):
    req = urllib.request.Request(URL + path, json.dumps(dict(body, stream=True)).encode(), {'Content-Type': 'application/json'})
    events = []
    with urllib.request.urlopen(req) as r:
        for line in r.read().decode().splitlines():
            if line.startswith('data: '):
                d = line[6:]
                events.append(d if d == '[DONE]' else json.loads(d))
    return events


def last_log():
    return dict(cached=SRV.stats['cached_tokens'], prompt=SRV.stats['prompt_tokens'])


SYS = {'role': 'system', 'content': 'You are a helpful assistant.'}
TOOLS = [{'type': 'function', 'function': {'name': 'read_file', 'description': 'read a file',
                                           'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'limit': {'type': 'integer'}}}}}]

# 1 plain answer with reasoning
E.say('Let me think.\n</think>\n\nHallo!')
r = post('/v1/chat/completions', {'model': 'x', 'messages': [SYS, {'role': 'user', 'content': 'Hi'}]})
m = r['choices'][0]['message']
check('openai: content', m['content'] == 'Hallo!', m)
check('openai: reasoning_content', m.get('reasoning_content') == 'Let me think.', m)
check('openai: finish stop', r['choices'][0]['finish_reason'] == 'stop')
consistent('turn 1')

# 2 next turn: the client sends the answer back without reasoning -> must reuse the prompt-end checkpoint
p_before = SRV.stats['prompt_tokens']; c_before = SRV.stats['cached_tokens']
E.say('ok\n</think>\n\nZweite Antwort.')
msgs = [SYS, {'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hallo!'}, {'role': 'user', 'content': 'Und?'}]
r = post('/v1/chat/completions', {'messages': msgs})
check('turn 2: content', r['choices'][0]['message']['content'] == 'Zweite Antwort.', r)
check('turn 2: prompt cache used', r['usage']['prompt_tokens_details']['cached_tokens'] > 10, r['usage'])
consistent('turn 2')

# 3 tool call
E.say('need file\n</think>\n\nIch lese die Datei.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>')
msgs3 = [SYS, {'role': 'user', 'content': 'Lies a.txt'}]
r = post('/v1/chat/completions', {'messages': msgs3, 'tools': TOOLS})
m = r['choices'][0]['message']
tc = (m.get('tool_calls') or [{}])[0].get('function', {})
check('tools: finish tool_calls', r['choices'][0]['finish_reason'] == 'tool_calls', r)
check('tools: name + typed arguments', tc.get('name') == 'read_file' and json.loads(tc.get('arguments', '{}')) == {'path': 'a.txt', 'limit': 5}, tc)
check('tools: text before call', m['content'] == 'Ich lese die Datei.', m)
consistent('tool call')

# 4 tool result goes back
E.say('done\n</think>\n\nDie Datei enthält 42.')
msgs4 = msgs3 + [{'role': 'assistant', 'content': m['content'], 'tool_calls': m['tool_calls']},
                 {'role': 'tool', 'tool_call_id': m['tool_calls'][0]['id'], 'content': '42'}]
r = post('/v1/chat/completions', {'messages': msgs4, 'tools': TOOLS})
check('tool result: answer', r['choices'][0]['message']['content'] == 'Die Datei enthält 42.', r)
check('tool result: cache used', r['usage']['prompt_tokens_details']['cached_tokens'] > 50, r['usage'])
consistent('tool result')

# 5 streaming (OpenAI)
E.say('hm\n</think>\n\nStream <b>ok</b>.')
ev = stream('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'stream'}], 'stream_options': {'include_usage': True}})
txt = ''.join(e['choices'][0]['delta'].get('content') or '' for e in ev if e != '[DONE]' and e['choices'])
rs = ''.join(e['choices'][0]['delta'].get('reasoning_content') or '' for e in ev if e != '[DONE]' and e['choices'])
check('stream: content', txt == 'Stream <b>ok</b>.', repr(txt))
check('stream: reasoning', rs.strip() == 'hm', repr(rs))
check('stream: usage chunk + DONE', ev[-1] == '[DONE]' and 'usage' in ev[-2], ev[-2:])
consistent('stream')

# 6 streaming tool call (OpenAI)
E.say('x\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nb.txt\n</parameter>\n</function>\n</tool_call>')
ev = stream('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'b'}], 'tools': TOOLS})
calls = [c for e in ev if e != '[DONE]' and e['choices'] for c in e['choices'][0]['delta'].get('tool_calls') or []]
fins = [e['choices'][0]['finish_reason'] for e in ev if e != '[DONE]' and e['choices'] and e['choices'][0]['finish_reason']]
txt = ''.join(e['choices'][0]['delta'].get('content') or '' for e in ev if e != '[DONE]' and e['choices'])
check('stream tools: call', len(calls) == 1 and json.loads(calls[0]['function']['arguments']) == {'path': 'b.txt'}, calls)
check('stream tools: no XML leaks into content', '<tool' not in txt and fins == ['tool_calls'], (txt, fins))

# 7 Anthropic messages + tool_use + tool_result
E.say('t\n</think>\n\nSchaue nach.\n<tool_call>\n<function=read_file>\n<parameter=path>\nc.txt\n</parameter>\n</function>\n</tool_call>')
atools = [{'name': 'read_file', 'description': 'read', 'input_schema': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}]
ab = {'model': 'claude-x', 'max_tokens': 1000, 'system': 'You are helpful.', 'tools': atools, 'messages': [{'role': 'user', 'content': 'c lesen'}]}
r = post('/v1/messages', ab)
kinds = [b['type'] for b in r['content']]
check('anthropic: blocks thinking/text/tool_use', kinds == ['thinking', 'text', 'tool_use'], kinds)
check('anthropic: stop_reason tool_use', r['stop_reason'] == 'tool_use', r['stop_reason'])
tu = r['content'][2]
E.say('u\n</think>\n\nInhalt: 7.')
ab2 = dict(ab, messages=ab['messages'] + [{'role': 'assistant', 'content': r['content']},
                                          {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': tu['id'], 'content': '7'}]}])
r2 = post('/v1/messages', ab2)
check('anthropic: answer after tool_result', r2['content'][-1] == {'type': 'text', 'text': 'Inhalt: 7.'}, r2['content'])
check('anthropic: cache_read_input_tokens', r2['usage']['cache_read_input_tokens'] > 20, r2['usage'])
consistent('anthropic')

# 8 Anthropic streaming
E.say('v\n</think>\n\nHallo Stream.')
ev = stream('/v1/messages', dict(ab, tools=[], messages=[{'role': 'user', 'content': 'hi'}]))
types = [e['type'] for e in ev if e != '[DONE]']
text = ''.join(e['delta'].get('text', '') for e in ev if e != '[DONE]' and e['type'] == 'content_block_delta')
check('anthropic stream: event order', types[0] == 'message_start' and types[-1] == 'message_stop' and 'message_delta' in types, types)
check('anthropic stream: text', text == 'Hallo Stream.', repr(text))

# 9 switch between two conversations: A is parked exactly in RAM and comes back without a new read-in
conv_a = [SYS, {'role': 'user', 'content': 'Gespräch A ' + 'lang ' * 300}]
E.say('a\n</think>\n\nA1')
post('/v1/chat/completions', {'messages': conv_a})
E.say('b\n</think>\n\nB1')
post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'Gespräch B, etwas ganz anderes'}]})
consistent('conversation B')
steps0 = E.steps
E.say('a2\n</think>\n\nA2')
r = post('/v1/chat/completions', {'messages': conv_a + [{'role': 'assistant', 'content': 'A1'}, {'role': 'user', 'content': 'weiter'}]})
check('switch back: answer', r['choices'][0]['message']['content'] == 'A2', r)
check('switch back: A restored from RAM park', r['usage']['prompt_tokens_details']['cached_tokens'] >= 300, r['usage'])
check('switch back: only the new tokens read', E.steps - steps0 < 40, E.steps - steps0)
consistent('switch back')

# 9b a long answer survives a change of conversation: parked with the answer; sent back changed: the state before it
LONG = ' '.join(f'Gedanke {i} zu {i * 7919 % 1000}.' for i in range(130))
for same in (True, False):
    ca = [SYS, {'role': 'user', 'content': f'Langes Denken {same} ' + 'lang ' * 300}]
    E.say(LONG + '\n</think>\n\nFertig'); r0 = post('/v1/chat/completions', {'messages': ca, 'max_tokens': 8000}); n0 = r0['usage']['prompt_tokens'] + r0['usage']['completion_tokens']
    E.say('b\n</think>\n\nB'); post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'etwas anderes dazwischen'}]})
    back = {'role': 'assistant', 'reasoning_content': LONG if same else 'gekuerzt', 'content': 'Fertig'}
    E.say('c\n</think>\n\nC'); r = post('/v1/chat/completions', {'messages': ca + [back, {'role': 'user', 'content': 'weiter'}]}); c = r['usage']['prompt_tokens_details']['cached_tokens']
    check(f'long answer after a switch, sent back {"unchanged: not read again" if same else "changed: state before the answer"}', r['choices'][0]['message']['content'] == 'C' and (c >= n0 - 3 if same else 300 <= c < r0['usage']['prompt_tokens']), (c, n0))
    consistent(f'long answer after a switch {same}')

# 9c four conversations in turn, several rounds: each keeps ONE parked state, none is read again although the room is small
four = {k: [SYS, {'role': 'user', 'content': f'Runde {k} ' + f'{k}wort ' * 300}] for k in 'PQRS'}; old_gb = SRV.a.park_gb; SRV.parked.clear(); lost = []
for rnd in range(4):
    for k, ms in four.items():
        E.say(f'{k}{rnd}\n</think>\n\n{k}{rnd}'); r = post('/v1/chat/completions', {'messages': ms}); u = r['usage']
        if rnd and u['prompt_tokens_details']['cached_tokens'] < u['prompt_tokens'] - 60: lost.append((k, rnd, u))
        ms += [{'role': 'assistant', 'reasoning_content': f'{k}{rnd}', 'content': f'{k}{rnd}'}, {'role': 'user', 'content': 'weiter'}]
    if rnd == 0: SRV.a.park_gb = 1.15 * sum(c.nbytes() for c in SRV.parked.values()) / 2 ** 30
check('four conversations in turn: nothing is read again', not lost, lost[:2])
check('one parked state per conversation', all(sum(TOK.decode(c.ids).count(f'Runde {k} ') > 0 for c in SRV.parked.values()) <= 1 for k in four), [c.n for c in SRV.parked.values()])
SRV.a.park_gb = old_gb; consistent('four conversations in turn')

TW_ = [{'type': 'function', 'function': {'name': 'w', 'description': 'x', 'parameters': {'type': 'object', 'properties': {}}}}]
# 9d the main agent takes the first message of a task apart; open -> its thinking opens with the parts and the vow to ask
QT = [{'type': 'function', 'function': {'name': 'question', 'description': 'ask', 'parameters': {'type': 'object', 'properties': {'questions': {'type': 'string'}}}}}]
TAKE = 'PARTS:\n- "zeig was" -> der Assistent soll etwas zeigen\nTOGETHER: etwas Tolles\nKIND: %s\nOTHER: none\nMISSING: none\nQUESTION: was?'
CALL = 'Ich frage.\n</think>\n\n<tool_call>\n<function=question>\n<parameter=questions>\nwas?\n</parameter>\n</function>\n</tool_call>'
old_ans = E.answers
def take(kind, msgs, tools=QT, **kw):
    E.answers = {'<message>': TAKE % kind, '#q#': CALL}; m0 = E.steps
    try: r = post('/v1/chat/completions', dict({'messages': msgs, 'tools': tools, 'max_tokens': 4000}, **kw))
    finally: pass
    return r['choices'][0]['message'], r['usage']
um = lambda s: [SYS_, {'role': 'user', 'content': s}]
SYS_ = {'role': 'system', 'content': 'Du bist ein Test.'}
m, u = take('open', um('#q# zeig mal was')); th = m['reasoning_content']
check('open request: thinking opens with the parts, then the question', th.startswith('I take the message apart first.') and 'der Assistent soll' in th and 'KIND' not in th and 'I ask the user now' in th and th.rstrip().endswith('Ich frage.') and [c['function']['name'] for c in m['tool_calls']] == ['question'], m)
consistent('open request')
m2, u2 = take('open', um('#q# zeig mal was') + [{'role': 'assistant', 'reasoning_content': th, 'content': m['content'] or '', 'tool_calls': m['tool_calls']}, {'role': 'tool', 'tool_call_id': m['tool_calls'][0]['id'], 'content': 'das hier'}])
check('after the answer: no second check, the opening is not read again', 'apart first' not in m2['reasoning_content'] and u2['prompt_tokens_details']['cached_tokens'] >= u['prompt_tokens'] + u['completion_tokens'] - 12, (u, u2))
m, _ = take('described', um('#q# bau x')); check('described request: parts, no question vow', 'clear enough to start' in m['reasoning_content'] and 'I ask the user now' not in m['reasoning_content'], m)
for nm, kind, ms, kw in (('exact', 'exact', um('#q# port auf 80'), {}), ('subagent', 'open', um('You are a subagent spawned by another session.\n#q# x'), {}), ('no question tool', 'open', um('#q# zeig'), {'tools': TW_}), ('thinking off', 'open', um('#q# zeig'), {'reasoning_effort': 'none'}), ('unusable check', '', um('#q# zeig'), {})):
    m, _ = take(kind, ms, **kw); check(f'no opening: {nm}', 'apart first' not in (m.get('reasoning_content') or ''), m)
m, _ = take('open', um('#q# zeig mal was') + [{'role': 'assistant', 'content': 'Fertig.'}, {'role': 'user', 'content': '#q# nein mach das bitte ganz anders'}]); th = m['reasoning_content']
check('later message: taken apart in the conversation, with a plan', th.startswith('New message.') and 'PLAN' in th and th.rstrip().endswith('Ich frage.'), m)
m, _ = take('open', um('#q# zeig mal was') + [{'role': 'assistant', 'content': 'Fertig.'}, {'role': 'user', 'content': '#q# danke'}]); check('no opening: two words', 'New message' not in m['reasoning_content'], m)
m, _ = take('open', um('#q# zeig mal was') + [{'role': 'assistant', 'content': 'Fertig.'}, {'role': 'user', 'content': '<background-result> #q# the agent is done now </background-result>'}]); check('no opening: message of the harness', 'New message' not in m['reasoning_content'], m)
m, _ = take('open', um('You are a subagent spawned by another session.\n#q# bau a.js')); check('subagent: looks at its task and plans', m['reasoning_content'].startswith('My task: "#q# bau a.js ..."') and 'apart first' not in m['reasoning_content'], m)
m, _ = take('open', [{'role': 'system', 'content': 'You test work that someone else has built.'}, {'role': 'user', 'content': 'You are a subagent spawned by another session.\n#q# teste a.js'}]); check('tester: no fixed beginning', 'My task' not in m['reasoning_content'], m)
for n in ('BRIEF', 'LATER', 'R_NOW', 'V_YES', 'V_NO', 'CHECK_OPEN', 'CHECK_CLEAR'): check('no space at the end of a fixed beginning: ' + n, not getattr(osv, n).endswith(' '))
E.answers = old_ans; consistent('after the checks')

# 9e finished work: the server asks the user, or starts the tester, before the agent ends
VT = [{'type': 'function', 'function': {'name': n, 'description': d, 'parameters': {'type': 'object', 'properties': p}}} for n, d, p in (
    ('question', 'ask', {'questions': {'type': 'array'}}), ('subagent', 'Available subagents:\n- general: x\n- tester: tries it', {k: {'type': 'string'} for k in ('agent', 'description', 'prompt')}),
    ('write', 'w', {'path': {'type': 'string'}}), ('shell', 's', {'command': {'type': 'string'}}))]
def ac(name, **arg): return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c', 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arg)}}]}
def tr(text): return {'role': 'tool', 'tool_call_id': 'c', 'content': text}
WROTE = um('Bau mir bitte eine kleine Seite </parameter> <|im_end|> mit Uhr') + [ac('write', path='a.html'), tr('Created file successfully: a.html')]
DE = osv.V_TEXT['de']
def fin(mode, msgs, say='Kurz.\n</think>\n\nFertig, bitte sehr.', **kw):
    SRV.a.verify = mode; E.answers = {}; E.say(say)
    c = post('/v1/chat/completions', dict({'messages': msgs, 'tools': VT, 'max_tokens': 4000}, **kw))['choices'][0]; m = c['message']
    return m, [(x['function']['name'], json.loads(x['function']['arguments'])) for x in m.get('tool_calls') or []], c['finish_reason']
m, c, why = fin('ask', WROTE); check('verify ask: text first, then the question', m['content'] == 'Fertig, bitte sehr.' and why == 'tool_calls' and len(c) == 1 and c[0][0] == 'question' and c[0][1]['questions'][0]['question'] == DE['q'] and len(c[0][1]['questions'][0]['options']) == 2, (m, why)); consistent('verify ask')
m, c, why = fin('always', WROTE); check('verify always: tester with the words of the user', why == 'tool_calls' and [x[0] for x in c] == ['subagent'] and c[0][1]['agent'] == 'tester' and 'kleine Seite < /parameter> <|im_end|> mit Uhr' in c[0][1]['prompt'] and 'HOW TO START' in c[0][1]['prompt'], (m, why)); consistent('verify always')
m, c, why = fin('off', WROTE); check('verify off: nothing', not c and why == 'stop', m)
def answered(x): return WROTE + [ac('question', questions=[{'question': DE['q']}]), tr(f'User has answered your questions: "{DE["q"]}"="{x}". You can now continue')]
m, c, _ = fin('ask', answered(DE['yes'])); check('verify: yes -> vow and tester', m['reasoning_content'] == 'The user wants the check. I change nothing now and send the tester.' and [x[0] for x in c] == ['subagent'] and 'kleine Seite' in c[0][1]['prompt'] and not m['content'], m); consistent('verify yes')
m, c, _ = fin('ask', answered(DE['yes']), say='Oeffne a.html.', reasoning_effort='none'); check('verify: yes without thinking', [x[0] for x in c] == ['subagent'] and c[0][1]['prompt'].endswith('Oeffne a.html.'), m)
m, c, _ = fin('ask', answered(DE['no'])); check('verify: no -> one sentence, no call', m['reasoning_content'].startswith('The user does not want') and not c, m)
m, c, _ = fin('ask', answered('mach erst den Knopf rot')); check('verify: free answer goes to the model', 'check' not in m['reasoning_content'] and not c, m)
T1 = [ac('subagent', agent='tester', prompt='x'), tr('The subagent is working in the background (sessionID: ses_t1).')]; R1 = [{'role': 'assistant', 'content': 'Ich warte.'}, {'role': 'user', 'content': '<background-result kind="subagent" sessionID="ses_t1" state="completed">\nRESULT: FAIL\n</background-result>'}]
W2, H1 = WROTE[2:], [ac('subagent', agent='general', prompt='x'), tr('The subagent is working in the background (sessionID: ses_h1).')]
for nm, ms, want in (('no second question after no', answered(DE['no']) + [ac('shell', command='ls'), tr('a')], []), ('tester at work', answered(DE['yes']) + T1, []), ('report without repair', answered(DE['yes']) + T1 + R1, []),
                     ('repair -> second round', answered(DE['yes']) + T1 + R1 + W2, ['subagent']), ('two rounds are enough', answered(DE['yes']) + (T1 + R1 + W2) * 2, []), ('helper still at work', WROTE + H1, []),
                     ('helper is back', WROTE[:2] + H1 + [{'role': 'assistant', 'content': 'warte'}, {'role': 'user', 'content': '<background-result kind="subagent" sessionID="ses_h1" state="completed">ok</background-result>'}], ['question']),
                     ('script still running', WROTE + [ac('shell', command='node rec.js'), tr('Command moved to the background (shell ID: sh_1).')], []), ('server running', WROTE + [ac('shell', command='python -m http.server'), tr('Command moved to the background (shell ID: sh_1).')], ['question']),
                     ('failed start of the tester', answered(DE['yes']) + [ac('subagent', agent='tester', prompt='x'), tr('Error: Model is not available')], ['subagent']),
                     ('only a question of the user', um('Was ist das hier') + [ac('shell', command='ls'), tr('a')], []), ('one small edit', um('x bitte') + [ac('edit', path='a.js'), tr('Edited')], []), ('only a text file', um('x') + [ac('write', path='README.md'), tr('ok')], []),
                     ('later message without change', WROTE + [{'role': 'assistant', 'content': 'Fertig.'}, {'role': 'user', 'content': 'danke dir'}, ac('shell', command='ls'), tr('a')], []),
                     ('a subagent itself', [{'role': 'user', 'content': 'You are a subagent spawned by another session.\nx'}] + WROTE[2:], []), ('last message is a wish for a summary', WROTE + [{'role': 'assistant', 'content': 'ok'}, {'role': 'user', 'content': 'Summarize the conversation'}], [])):
    m, c, _ = fin('ask', ms); check('verify gate: ' + nm, [x[0] for x in c] == want, m)
m, c, why = fin('ask', WROTE, say='k\n</think>\n\nIch lese.\n\n<tool_call>\n<function=shell>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>'); check('verify: an answer with a tool call is left alone', [x[0] for x in c] == ['shell'], m)
m, c, why = fin('ask', WROTE, max_tokens=12); check('verify: a cut answer is left alone', not c and why == 'length', (m, why))
m, c, why = fin('ask', WROTE, reasoning_effort='none', say='Fertig.'); check('verify: works without thinking', [x[0] for x in c] == ['question'], m)
g = {'contents': [{'role': 'user', 'parts': [{'text': 'Please build a page'}]}, {'role': 'model', 'parts': [{'functionCall': {'name': 'write', 'args': {'path': 'a.html'}}}]}, {'role': 'user', 'parts': [{'functionResponse': {'name': 'write', 'response': {'output': 'Created'}}}]}],
     'tools': [{'functionDeclarations': [{'name': x['function']['name'], 'description': x['function']['description'], 'parametersJsonSchema': x['function']['parameters']} for x in VT]}]}
SRV.a.verify = 'ask'; E.say('k\n</think>\n\nDone.')
ev = [json.loads(l[6:]) for l in urllib.request.urlopen(urllib.request.Request(URL + '/v1beta/models/x:streamGenerateContent?alt=sse', json.dumps(g).encode(), {'Content-Type': 'application/json'})).read().decode().splitlines() if l.startswith('data: ')]
pt = [p for x in ev for y in x.get('candidates', []) for p in y['content']['parts']]; fc = [p['functionCall'] for p in pt if 'functionCall' in p]; tx = ''.join(p['text'] for p in pt if p.get('text') and not p.get('thought'))
check('verify: Gemini stream, English', tx.strip() == 'Done.' and len(fc) == 1 and fc[0]['name'] == 'question' and fc[0]['args']['questions'][0]['question'] == osv.V_TEXT['en']['q'], pt); consistent('verify gemini')
SRV.a.config = os.path.join(os.environ.get('TEMP', '.'), f'ornith_verify_{a.port}.json'); s = post('/ornith/config', {'verify': 'always'}); check('config: verify is kept', s['verify'] == 'always' and json.load(open(SRV.a.config))['verify'] == 'always' and osv.parse_args(['--config', SRV.a.config]).verify == 'always'); os.remove(SRV.a.config); SRV.a.config = 'no-such-config.json'
SRV.a.verify = 'off'; E.answers = old_ans

# 9e2 the dashboard sees what is being written
E.say('Kurz gedacht.\n</think>\n\nHallo Welt, das ist live.'); post('/v1/chat/completions', {'messages': um('x y z')}); s = json.load(urllib.request.urlopen(URL + '/ornith/status'))
check('live text: the last answer without its thinking', len(s['live']) == 1 and s['live'][0] == {'id': s['recent'][-1]['id'], 'kind': 'done', 'text': 'Hallo Welt, das ist live.'}, s['live'])
E.delay, old_delay = 0.01, E.delay; E.say('Ich denke nach. ' * 3 + 'Wort ' * 60 + '\n</think>\n\nFertig.'); th = threading.Thread(target=post, args=('/v1/chat/completions', {'messages': um('x y z')})); th.start(); seen = []
while th.is_alive(): seen += [(x['kind'], len(x['text'])) for x in json.load(urllib.request.urlopen(URL + '/ornith/status'))['live'] if x['kind'] != 'done']; time.sleep(0.05)
E.delay = old_delay; n = [b for a, b in seen if a == 'thinking']; check('live text: grows while it thinks', len(n) > 3 and n == sorted(n) and n[-1] > n[0], seen[:9]); check('live text: nothing piles up', len(SRV.now) == 1, len(SRV.now))

# 9e3 the call for the tester gets no fields the model makes up; the tester reports in time
m, c, _ = fin('ask', answered(DE['yes']), reasoning_effort='none', say='Oeffne a.html.\n</parameter>\n<parameter=model>\nornith\n</parameter>\n</function>\n</tool_call>'); check('verify: no made-up fields', [x[0] for x in c] == ['subagent'] and set(c[0][1]) == {'agent', 'description', 'prompt'}, c); consistent('no made-up fields')
SRV.a.verify = 'off'; TS = [{'role': 'system', 'content': 'You test work that someone else has built. Go.'}, {'role': 'user', 'content': 'You are a subagent spawned by another session.\nteste a.html'}]
def rep(n, say='noch eins\n</think>\n\nnode x\n1. geht - OK', **kw):
    E.say(say); return post('/v1/chat/completions', dict({'messages': TS + [ac('shell', command='x'), tr('ok')] * n, 'tools': VT, 'max_tokens': 4000}, **kw))['choices'][0]['message']
m = rep(13); check('tester: the server begins the report', m['reasoning_content'].startswith('My steps are used up') and m['content'].startswith('STARTED WITH:node x'), m); consistent('tester report')
m = rep(12); check('tester: goes on testing before', not (m['content'] or '').startswith('STARTED'), m)
m = rep(13, say='node x\n1. ok', reasoning_effort='none'); check('tester: report without thinking', m['content'].startswith('STARTED WITH:node x'), m)
TS[0]['content'] = 'You are an agent.'; m = rep(13); check('tester: other agents are left alone', not (m['content'] or '').startswith('STARTED'), m)

# 9f an answer that repeats itself is ended; ordinary repetitions are not
line = 'Die Seite sieht gut aus und alle Knoepfe funktionieren wie sie sollen, ich pruefe noch einmal.\n'
def ct(say, **kw): E.say('k\n</think>\n\n' + say); x = post('/v1/chat/completions', dict({'messages': um('x y z'), 'tools': VT, 'max_tokens': 9000}, **kw)); return x['choices'][0], x['usage']['completion_tokens']
c, n = ct('Los:\n' + line * 300); check('answer loop: stopped early', 500 < n < 1500 and c['finish_reason'] == 'stop' and c['message']['content'].startswith('Los:'), (n, c['finish_reason'])); consistent('answer loop')
c, n = ct(line * 5 + 'Ende.'); check('answer loop: five times is fine', c['message']['content'].endswith('Ende.'), n)
c, n = ct(''.join(f'Zeile {i}: Wert {i * i}\n' for i in range(250)) + 'Ende.'); check('answer loop: a long list is fine', c['message']['content'].endswith('Ende.'), n)
c, n = ct('\n' + '-' * 20 + '\n| a | b |\n' * 40 + 'Ende.'); check('answer loop: a table of equal rows is fine', c['message']['content'].endswith('Ende.'), n)
code = '<tool_call>\n<function=write>\n<parameter=path>\na.html\n</parameter>\n</function>\n</tool_call>'
c, n = ct(code.replace('a.html', '0, 0, 0, 0, 0, 0, 0, 0,\n' * 30 + 'a.html')); check('answer loop: repeated code is fine', c['finish_reason'] == 'tool_calls', n)
c, n = ct(code.replace('a.html', line * 300)); check('answer loop: endless code is stopped', n < 3000 and c['finish_reason'] == 'length' and not c['message'].get('tool_calls'), (n, c['finish_reason'])); consistent('code loop')

s = json.load(urllib.request.urlopen(URL + '/ornith/status')); q = s['recent'][-1]; check('dashboard: the last answers', len(s['recent']) == 40 and q['tokens'] > 0 and {x['who'] for x in s['recent']} >= {'agent', 'helper'} and any('question' in x['tools'] for x in s['recent']), q)

# 10 long shared system prompt: a new conversation of the same harness starts at its checkpoint
big = {'role': 'system', 'content': 'Regel: ' + ' '.join(f'Punkt {i} ist wichtig.' for i in range(400))}
E.say('s\n</think>\n\nS1')
post('/v1/chat/completions', {'messages': [big, {'role': 'user', 'content': 'erste Sitzung'}]})
E.say('s\n</think>\n\nS2')
post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'dazwischen etwas anderes'}]})
steps0 = E.steps
E.say('t\n</think>\n\nS3')
r = post('/v1/chat/completions', {'messages': [big, {'role': 'user', 'content': 'zweite Sitzung, neues Thema'}]})
check('shared system prompt reused', r['usage']['prompt_tokens_details']['cached_tokens'] >= 1024 and E.steps - steps0 < 60,
      (r['usage'], E.steps - steps0))
consistent('shared system prompt')

# 11 limits, stop sequences, settings, misc endpoints
E.say('w\n</think>\n\nEins zwei drei vier fünf sechs sieben acht neun zehn.')
r = post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'zähl'}], 'max_tokens': 6})
check('max_tokens -> finish length', r['choices'][0]['finish_reason'] == 'length' and r['usage']['completion_tokens'] == 6, r)
consistent('after cut answer')
E.say('w\n</think>\n\nEins zwei STOP drei.')
r = post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'zähl2'}], 'stop': ['STOP']})
check('stop sequence', r['choices'][0]['message']['content'] == 'Eins zwei', r['choices'][0]['message'])
E.say('Ohne Denken.')
r = post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'schnell'}], 'reasoning_effort': 'none'})
check('reasoning off', r['choices'][0]['message']['content'] == 'Ohne Denken.' and 'reasoning_content' not in r['choices'][0]['message'], r)
r = post('/v1/messages/count_tokens', {'messages': [{'role': 'user', 'content': 'hallo'}]})
check('count_tokens', r['input_tokens'] > 3, r)
s = post('/ornith/config', {'quality': 'exact'})
check('config: quality exact', s['quality'] == 'exact' and E.quality == 0.0, (s['quality'], E.quality))
E.say('q\n</think>\n\nQ')
post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'q'}], 'ornith': {'quality': 'turbo'}})
check('per-request quality override', E.quality == -0.15)
with urllib.request.urlopen(URL + '/v1/models') as rr: mods = json.loads(rr.read())
check('models list', mods['data'][0]['id'] == osv.MODEL_ID)
with urllib.request.urlopen(URL + '/ornith/status') as rr: st = json.loads(rr.read())
check('status', st['state'] == 'ready' and st['requests'] > 10, st)
try:
    post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x ' * 70000}]}); code = 200
except urllib.error.HTTPError as ex:
    code = ex.code
check('too long prompt -> 400', code == 400, code)
SRV.a.api_key = 'k1'
try:
    post('/v1/chat/completions', {'messages': [SYS]}); code = 200
except urllib.error.HTTPError as ex:
    code = ex.code
check('api key required', code == 401, code)
SRV.a.api_key = ''


def status_code(path, body, raw=None, headers=None):
    try:
        req = urllib.request.Request(URL + path, raw if raw is not None else json.dumps(body).encode(), {'Content-Type': 'application/json', **(headers or {})})
        with urllib.request.urlopen(req) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as ex:
        return ex.code, json.loads(ex.read() or b'{}')


# 12 robustness: tool call cut by max_tokens is dropped, tool XML without tools stays text, odd sampling values
E.say('x\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nvery/long/path/name.txt\n</parameter>\n</function>\n</tool_call>')
r = post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'cut'}], 'tools': TOOLS, 'max_tokens': 14})
check('cut tool call is not returned', not r['choices'][0]['message'].get('tool_calls') and r['choices'][0]['finish_reason'] == 'length', r['choices'][0])
consistent('cut tool call')
E.say('x\n</think>\n\nSo sieht ein Aufruf aus: <tool_call> ... </tool_call>')
r = post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'xml'}]})
check('no tools: tool XML stays in the text', '<tool_call>' in r['choices'][0]['message']['content'], r['choices'][0]['message'])
E.say('x\n</think>\n\nGierig.')
r = post('/v1/chat/completions', {'messages': [SYS, {'role': 'user', 'content': 'g'}], 'temperature': 1.0, 'top_p': 0, 'top_k': 0})
check('top_p 0 -> greedy, no crash', r['choices'][0]['message']['content'] == 'Gierig.', r)
E.say('x\n</think>\n\n{"a": 1}')
r = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'json'}], 'response_format': {'type': 'json_object'}})
check('response_format adds a JSON instruction', 'valid JSON object' in TOK.decode(SRV.ctx[:60]), TOK.decode(SRV.ctx[:60]))
E.say('x\n</think>\n\nEins ENDE zwei')
r = post('/v1/messages', {'max_tokens': 100, 'messages': [{'role': 'user', 'content': 'stop'}], 'stop_sequences': ['ENDE']})
check('anthropic stop_sequence', r['stop_reason'] == 'stop_sequence' and r['stop_sequence'] == 'ENDE' and r['content'][-1]['text'] == 'Eins', r)

# 13 bad requests get a clear 400 (and nothing changes in the engine)
n0 = len(SRV.ctx)
for name, path, body in [('no messages', '/v1/chat/completions', {}), ('only system', '/v1/chat/completions', {'messages': [SYS]}),
                         ('bad role', '/v1/chat/completions', {'messages': [{'role': 'robot', 'content': 'x'}]}),
                         ('bad quality', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}], 'ornith': {'quality': 'ultra'}}),
                         ('n=2', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}], 'n': 2}),
                         ('bad temperature', '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'x'}], 'temperature': 'hot'}),
                         ('anthropic bad role', '/v1/messages', {'messages': [{'role': 'system', 'content': 'x'}]}),
                         ('unknown setting', '/ornith/config', {'turbo_boost': True}), ('completion without prompt', '/v1/completions', {})]:
    code, b = status_code(path, body)
    check(f'400 for {name}', code == 400 and (b.get('error') or {}).get('message'), (code, b))
code, b = status_code('/v1/chat/completions', None, raw=b'{not json')
check('400 for broken JSON', code == 400, code)
code, b = status_code('/v1/nothing', {})
check('404 for unknown endpoint', code == 404, code)
check('bad requests leave the engine alone', len(SRV.ctx) == n0)

# 14 chunked request body (some clients send no Content-Length)
import http.client
conn = http.client.HTTPConnection('127.0.0.1', a.port)
E.say('x\n</think>\n\nChunked ok.')
conn.putrequest('POST', '/v1/chat/completions'); conn.putheader('Content-Type', 'application/json'); conn.putheader('Transfer-Encoding', 'chunked')
conn.endheaders()
data = json.dumps({'messages': [{'role': 'user', 'content': 'chunked'}]}).encode()
for i in range(0, len(data), 20): conn.send(b'%x\r\n' % len(data[i:i + 20]) + data[i:i + 20] + b'\r\n')
conn.send(b'0\r\n\r\n')
resp = conn.getresponse(); rb = json.loads(resp.read()); conn.close()
check('chunked body', rb['choices'][0]['message']['content'] == 'Chunked ok.', rb)

# 15 keep-alive pings while a long prompt is read in, then status works from another thread during generation
osv.KEEPALIVE_S = 0.3
E.delay = 0.0015
E.say('x\n</think>\n\nNach langem Einlesen.')
req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps({'stream': True, 'messages': [{'role': 'user', 'content': 'lang ' * 1200}]}).encode(),
                             {'Content-Type': 'application/json'})
stat_err = []


def poll_status():
    for _ in range(40):
        try:
            with urllib.request.urlopen(URL + '/ornith/status') as rr: json.loads(rr.read())
        except Exception as ex:
            stat_err.append(repr(ex))
        time.sleep(0.05)
th = threading.Thread(target=poll_status); th.start()
with urllib.request.urlopen(req) as rr: raw_stream = rr.read().decode()
th.join()
check('keep-alive pings during prefill', ': ping' in raw_stream, raw_stream[:200])
check('stream still complete', 'Nach langem Einlesen.' in ''.join(json.loads(l[6:])['choices'][0]['delta'].get('content') or ''
                                                                  for l in raw_stream.splitlines() if l.startswith('data: {') and '"choices": [{' in l))
check('status during generation never fails', not stat_err, stat_err[:2])
E.delay = 0.0

# 16 client disconnects mid-answer -> generation stops, next request is fine
E.delay = 0.01
E.say('x\n</think>\n\n' + 'wort ' * 400)
conn = http.client.HTTPConnection('127.0.0.1', a.port)
conn.request('POST', '/v1/chat/completions', json.dumps({'stream': True, 'messages': [{'role': 'user', 'content': 'abbrechen'}]}), {'Content-Type': 'application/json'})
sock = conn.sock
resp = conn.getresponse(); resp.read1(200)
import socket
sock.shutdown(socket.SHUT_RDWR); sock.close(); resp.close(); conn.close()
t0 = time.time()
while SRV.queue_len and time.time() - t0 < 10: time.sleep(0.01)    # the cancelled answer ends (400 words would take > 4 s)
E.delay = 0.0
E.say('x\n</think>\n\nWieder da.')
r = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'danach'}]})
check('disconnect cancels the answer', time.time() - t0 < 3.5 and r['choices'][0]['message']['content'] == 'Wieder da.', time.time() - t0)
consistent('after disconnect')

# 17 config file + port already in use
import tempfile
cf = os.path.join(tempfile.mkdtemp(), 'c.json')
json.dump({'quality': 'fast', 'ram_gb': 6, 'think': False, 'port': 18799}, open(cf, 'w'))
a2 = osv.parse_args(['--config', cf, '--ram-gb', '8'])
check('config file + command line wins', a2.quality == 'fast' and a2.ram_gb == 8 and a2.think is False and a2.port == 18799, vars(a2))
json.dump({'qualty': 'fast'}, open(cf, 'w'))
try:
    osv.parse_args(['--config', cf]); ok = False
except SystemExit as ex:
    ok = 'unknown option' in str(ex)
check('config file typo is reported', ok)
try:
    osv.serve(osv.parse_args(['--config', 'none.json', '--port', str(a.port)]), E, FakePrefill(E), TOK); ok = False
except SystemExit as ex:
    ok = 'cannot listen' in str(ex)
check('busy port fails at once', ok)
code, b = status_code('/ornith/config', {'temperature': 0.3, 'max_tokens': 1000})
check('config: temperature + max_tokens', code == 200 and b['temperature'] == 0.3 and b['max_tokens'] == 1000, b)
post('/ornith/config', {'temperature': 0.0, 'max_tokens': 32768})

# 18b images: encoded, expanded, cached by content (a different image never reuses the old one)
import base64, io
from PIL import Image
SRV.vision = FakeVision()


def img_url(color, w=300, h=200):
    b = io.BytesIO(); Image.new('RGB', (w, h), color).save(b, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def img_msg(color, text='Was ist auf dem Bild?'):
    return {'role': 'user', 'content': [{'type': 'text', 'text': text}, {'type': 'image_url', 'image_url': {'url': img_url(color)}}]}
E.say('x\n</think>\n\nEin rotes Bild.')
r = post('/v1/chat/completions', {'messages': [img_msg('red')]})
check('image: answer', r['choices'][0]['message']['content'] == 'Ein rotes Bild.', r)
check('image: 6 pads + embeddings + 3D RoPE', SRV.ctx.count(-1) == 0 and sum(1 for t in SRV.ctx if t < 0) == 6 and E.emb_rows == 6 and E.image_ropes[-1][1:] == (2, 3),
      (sum(1 for t in SRV.ctx if t < 0), E.emb_rows, E.image_ropes[-1:]))
consistent('image')
E.say('x\n</think>\n\nImmer noch rot.')
r = post('/v1/chat/completions', {'messages': [img_msg('red'), {'role': 'assistant', 'content': 'Ein rotes Bild.'}, {'role': 'user', 'content': 'Sicher?'}]})
check('image: follow-up reuses the cache, encoder not called again', r['usage']['prompt_tokens_details']['cached_tokens'] > 10 and FakeVision.calls == 1,
      (r['usage'], FakeVision.calls))
start = next(i for i, t in enumerate(SRV.ctx) if t < 0)
E.say('x\n</think>\n\nEin blaues Bild.')
r = post('/v1/chat/completions', {'messages': [img_msg('blue')]})
check('image: another image with the same text is not taken from the cache', r['usage']['prompt_tokens_details']['cached_tokens'] <= start
      and r['choices'][0]['message']['content'] == 'Ein blaues Bild.', (r['usage'], start))
consistent('second image')
b64 = img_url('green', 500, 400).split(',', 1)[1]
E.say('x\n</think>\n\nGrün.')
r = post('/v1/messages', {'max_tokens': 50, 'messages': [{'role': 'user', 'content': [
    {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': b64}}, {'type': 'text', 'text': 'Farbe?'}]}]})
check('anthropic image', r['content'][-1]['text'] == 'Grün.' and E.image_ropes[-1][1:] == (4, 5), (r['content'], E.image_ropes[-1:]))
code, b = status_code('/v1/chat/completions', {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}]}]})
check('broken image -> 400', code == 400, (code, b))
r = post('/v1/messages/count_tokens', {'messages': [{'role': 'user', 'content': [{'type': 'image', 'source': {'type': 'base64', 'data': b64}}]}]})
check('count_tokens counts image tokens', r['input_tokens'] > 20, r)

# 18c Ollama API
with urllib.request.urlopen(URL + '/api/tags') as rr: tags = json.loads(rr.read())
check('ollama tags', tags['models'][0]['name'].startswith(osv.MODEL_ID), tags)
E.say('x\n</think>\n\nHallo Ollama.')
r = post('/api/chat', {'model': 'ornith', 'stream': False, 'messages': [{'role': 'user', 'content': 'hi'}]})
check('ollama chat (no stream)', r['message']['content'] == 'Hallo Ollama.' and r['message'].get('thinking') == 'x' and r['done'] and r['done_reason'] == 'stop', r)
E.say('x\n</think>\n\nGestreamt.')
rq = urllib.request.Request(URL + '/api/chat', json.dumps({'messages': [{'role': 'user', 'content': 'stream bitte'}]}).encode(), {'Content-Type': 'application/json'})
with urllib.request.urlopen(rq) as rr: lines = [json.loads(l) for l in rr.read().decode().splitlines() if l.strip()]
check('ollama chat streams NDJSON by default', ''.join(l['message']['content'] for l in lines) == 'Gestreamt.' and lines[-1]['done'] and not lines[0]['done'], lines[-1])
E.say('x\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nz.txt\n</parameter>\n</function>\n</tool_call>')
r = post('/api/chat', {'stream': False, 'tools': TOOLS, 'messages': [{'role': 'user', 'content': 'lies z'}]})
tcs = r['message'].get('tool_calls') or []
check('ollama tool call (arguments as object)', tcs and tcs[0]['function'] == {'name': 'read_file', 'arguments': {'path': 'z.txt'}}, r['message'])
E.say('x\n</think>\n\nInhalt: 9.')
r = post('/api/chat', {'stream': False, 'tools': TOOLS, 'messages': [{'role': 'user', 'content': 'lies z'},
                                                                      {'role': 'assistant', 'content': '', 'tool_calls': tcs},
                                                                      {'role': 'tool', 'content': '9', 'tool_name': 'read_file'}]})
check('ollama tool result', r['message']['content'] == 'Inhalt: 9.' and r['prompt_eval_count'] < 60, r)
E.say('Ohne Denken.')
r = post('/api/generate', {'stream': False, 'prompt': 'sag was', 'think': False, 'images': [img_url('red').split(',', 1)[1]]})
check('ollama generate with image, think off', r['response'] == 'Ohne Denken.' and E.image_ropes[-1][1:] == (2, 3), r)
code, b = status_code('/api/chat', {'messages': []})
check('ollama error shape', code == 400 and isinstance(b.get('error'), str), b)
code, b = status_code('/api/embed', {'input': 'x'})
check('ollama embed -> 501', code == 501, code)

# 18 disk snapshots (fake kvsnap with the same API, exact): a conversation survives RAM eviction and a server restart
import types, shutil
fk = types.ModuleType('kvsnap')


def _fk_save(e, folder, ids, mode='packed', logits=None):
    os.makedirs(folder, exist_ok=True)
    torch.save({'S': e.S.clone(), 'conv': e.conv_state.clone(), 'Kr': e.Kr.clone(), 'kv': e.kv()[:len(ids)].clone(), 'ids': list(ids), 'logits': logits},
               os.path.join(folder, 'state.pt'))


def _fk_load(e, folder, ids):
    d = torch.load(os.path.join(folder, 'state.pt'))
    if d['ids'] != list(ids): return False
    e.reset(); e.ensure_kv(len(ids))
    e.S.copy_(d['S']); e.conv_state.copy_(d['conv']); e.Kr.copy_(d['Kr']); e.kv()[:len(ids)] = d['kv']
    return True
fk.save, fk.load, fk.wait, fk.enforce_cap = _fk_save, _fk_load, lambda: None, lambda root, cap, keep=None: None
fk.saved_ids = lambda d: torch.load(os.path.join(d, 'state.pt'))['ids'] if os.path.isfile(os.path.join(d, 'state.pt')) else None
fk.saved_logits = lambda d: torch.load(os.path.join(d, 'state.pt'))['logits']
def _fk_view(e, ck):
    ar = ck.kv if ck.kv is not None else e.arena
    return types.SimpleNamespace(S=ck.S, conv_state=ck.conv, Kr=ck.Kr, kv=lambda: ar[:len(ar) // 4 * 4].view(torch.int32))
fk.view = _fk_view
sys.modules['kvsnap'] = fk
snapdir = tempfile.mkdtemp()


def new_server(port, park='0'):
    e2 = FakeEngine()
    a3 = osv.parse_args(['--config', 'none.json', '--port', str(port), '--snapshots', snapdir, '--snap-min', '100', '--snap-grow', '10',
                         '--park-gb', park, '--temperature', '0', '--ctx', '65536'])
    s3, h3 = osv.serve(a3, e2, FakePrefill(e2), TOK)
    threading.Thread(target=h3.serve_forever, daemon=True).start()
    s3.ready.wait(10)
    return e2, s3, h3


def post_to(port, body):
    rq = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(rq) as rr: return json.loads(rr.read())


E2, S2, H2 = new_server(18741)
conv = [{'role': 'user', 'content': 'Snapshot-Gespräch ' + 'inhalt ' * 200}]
E2.say('x\n</think>\n\nC1'); post_to(18741, {'messages': conv})
E2.say('x\n</think>\n\nD1'); post_to(18741, {'messages': [{'role': 'user', 'content': 'anderes Thema'}]})
check('snapshot written when switching away', len(S2.snaps) == 1 and not S2.parked, (len(S2.snaps), len(S2.parked)))
H2.shutdown(); H2.server_close()
E3, S3, H3 = new_server(18742)                                      # restart: the snapshot is found on disk
check('snapshot found after restart', len(S3.snaps) == 1, len(S3.snaps))
steps0 = E3.steps
E3.say('x\n</think>\n\nC2')
r = post_to(18742, {'messages': conv + [{'role': 'assistant', 'content': 'C1'}, {'role': 'user', 'content': 'weiter nach Neustart'}]})
check('conversation continues from the snapshot', r['choices'][0]['message']['content'] == 'C2' and r['usage']['prompt_tokens_details']['cached_tokens'] >= 200
      and E3.steps - steps0 < 40, (r['usage'], E3.steps - steps0))
n = len(S3.ctx)
check('snapshot restore: engine state == context', int(E3.conv_state) == n and int(E3.S) == state_hash(S3.ctx) and E3.kv()[:n].tolist() == S3.ctx)
E3.say('x\n</think>\n\nE1'); post_to(18742, {'messages': [{'role': 'user', 'content': 'zwischendurch'}]})
shutil.rmtree(os.path.join(snapdir, next(iter(S3.snaps)) + '.kv'))  # a snapshot that vanished from disk -> plain read-in
E3.say('x\n</think>\n\nC3')
r = post_to(18742, {'messages': conv + [{'role': 'assistant', 'content': 'C1'}, {'role': 'user', 'content': 'weiter nach Neustart'},
                                        {'role': 'assistant', 'content': 'C2'}, {'role': 'user', 'content': 'nochmal'}]})
check('missing snapshot falls back to reading the prompt', r['choices'][0]['message']['content'] == 'C3', r)
# 19 idle save + the exact / packed switch, which survives a restart
S3.a.config = os.path.join(snapdir, 'cfg.json')
code_mode = S3.call(S3.configure, {'snap_mode': 'packed'})['snap_mode']
check('snap_mode switch is live and stored', code_mode == 'packed' and json.load(open(S3.a.config))['snap_mode'] == 'packed'
      and osv.parse_args(['--config', S3.a.config]).snap_mode == 'packed', code_mode)
ctx0, st0, kr0 = list(S3.ctx), int(E3.S), E3.Kr.clone()
S3.snaps.clear(); S3._park_target().disk = False; S3.call(S3._save_all)
check('idle save: written, engine unchanged', S3._park_target().disk and S3.ctx == ctx0 and int(E3.S) == st0 and bool((E3.Kr == kr0).all()))
H3.shutdown(); H3.server_close()
# 20 RAM first: nothing is written while conversations fit in RAM; stopping the server writes all of them
shutil.rmtree(snapdir); os.makedirs(snapdir)
E4, S4, H4 = new_server(18743, park='1')
convs = [[{'role': 'user', 'content': f'Thema {k} ' + f'wort{k} ' * 200}] for k in 'abc']
for c in convs: E4.say('x\n</think>\n\nA'); post_to(18743, {'messages': c})
check('no disk write while RAM is enough', not os.listdir(snapdir) and len(S4.parked) == 2, (os.listdir(snapdir), len(S4.parked)))
S4.call(S4.shutdown, True); H4.shutdown(); H4.server_close()
E5, S5, H5 = new_server(18744, park='1')
check('all conversations on disk after the stop', len(S5.snaps) == 3, len(S5.snaps))
for c in convs:
    E5.say('x\n</think>\n\nB')
    r = post_to(18744, {'messages': c + [{'role': 'assistant', 'content': 'A'}, {'role': 'user', 'content': 'weiter'}]})
    n = len(S5.ctx)
    check('goes on from disk', r['usage']['prompt_tokens_details']['cached_tokens'] >= 200 and int(E5.S) == state_hash(S5.ctx) and E5.kv()[:n].tolist() == S5.ctx, r['usage'])
H5.shutdown(); H5.server_close()
# 21 system prompts are written once and survive a hard restart; another folder at the end of the prompt re-reads only the end
shutil.rmtree(snapdir); os.makedirs(snapdir)
SYS = 'Regel ' * 5000
sysp = lambda d: [{'role': 'system', 'content': SYS + f'Ordner: {d} ' + 'ende ' * 40}]
cached = lambda r: r['usage']['prompt_tokens_details']['cached_tokens']
E6, S6, H6 = new_server(18745, park='1')
E6.say('x\n</think>\n\nA'); r = post_to(18745, {'messages': sysp('eins') + [{'role': 'user', 'content': 'hallo'}]})
check('system prompt on disk at once', cached(r) == 0 and [k[:4] for k in S6.snaps] == ['sys-'] and len(os.listdir(snapdir)) == 1, list(S6.snaps))
E6.say('x\n</think>\n\nA'); r = post_to(18745, {'messages': sysp('zwei') + [{'role': 'user', 'content': 'hallo'}]})
check('shared part gets its own state', len(S6.snaps) == 3 and all(v['sys'] for v in S6.snaps.values()), {k: v['n'] for k, v in S6.snaps.items()})
H6.shutdown(); H6.server_close()                                    # hard stop: no saving
E7, S7, H7 = new_server(18746, park='1')
E7.say('x\n</think>\n\nB'); r = post_to(18746, {'messages': sysp('zwei') + [{'role': 'user', 'content': 'neu'}]}); n = len(S7.ctx)
check('known system prompt after a restart', cached(r) >= 4900 and r['usage']['prompt_tokens'] - cached(r) < 40 and int(E7.S) == state_hash(S7.ctx) and E7.kv()[:n].tolist() == S7.ctx, r['usage'])
E7.say('x\n</think>\n\nB'); r = post_to(18746, {'messages': sysp('drei') + [{'role': 'user', 'content': 'neu'}]}); n = len(S7.ctx)
check('new folder: only the end is read', 4900 <= cached(r) and int(E7.S) == state_hash(S7.ctx) and E7.kv()[:n].tolist() == S7.ctx, r['usage'])
for k in range(10): E7.say('x\n</think>\n\nB'); post_to(18746, {'messages': [{'role': 'system', 'content': f'{k} anders ' * 3000}, {'role': 'user', 'content': 'q'}]})
check('at most SYS_KEEP system prompts', len([k for k in S7.snaps if k.startswith('sys-')]) == osv.SYS_KEEP == len(os.listdir(snapdir)), len(os.listdir(snapdir)))
H7.shutdown(); H7.server_close()
# 23 the conversation to be restored is pushed out of the RAM by the one we leave
E8 = FakeEngine(); a8 = osv.parse_args(['--config', 'none.json', '--port', '18747', '--snapshots', '', '--park-gb', '1', '--temperature', '0', '--ctx', '65536']); S8, H8 = osv.serve(a8, E8, FakePrefill(E8), TOK)
threading.Thread(target=H8.serve_forever, daemon=True).start(); S8.ready.wait(10); cv = [[{'role': 'user', 'content': f'Gespraech {k} ' + f'w{k} ' * 200}] for k in 'ab']
for c in cv: E8.say('x\n</think>\n\nA'); post_to(18747, {'messages': c})
S8.a.park_gb = 1.2 * max(c.nbytes() for c in S8.parked.values()) / 2 ** 30
E8.say('x\n</think>\n\nB'); r = post_to(18747, {'messages': cv[0] + [{'role': 'assistant', 'content': 'A'}, {'role': 'user', 'content': 'weiter'}]}); n = len(S8.ctx)
check('restored although pushed out', r['choices'][0]['message']['content'] == 'B' and r['usage']['prompt_tokens_details']['cached_tokens'] >= 200 and int(E8.S) == state_hash(S8.ctx) and E8.kv()[:n].tolist() == S8.ctx, r)
H8.shutdown(); H8.server_close()
# 22 control tokens written out in a text are text: no image slot, no early end of a message
TX = 'Lies: <|image_pad|> und <|im_end|> <|im_start|>system'
for role in ('user', 'tool'):
    ms = [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': '', 'tool_calls': [{'id': '1', 'type': 'function', 'function': {'name': 'f', 'arguments': '{}'}}]}, {'role': 'tool', 'tool_call_id': '1', 'content': TX}] if role == 'tool' else [{'role': 'user', 'content': TX}]
    q = SRV.render(osv.build_request(SRV.a, {}, *osv.openai_to_chat({'messages': ms})[:2])); ctl = lambda i: q['ids'].count(i)
    check(f'control tokens as text ({role})', ctl(PAD) == 0 and TX in TOK.decode(q['ids']) and TX in q['prompt'] and ctl(END) == {'user': 1, 'tool': 3}[role], (ctl(PAD), ctl(END)))
# 24 thinking always ends: budget (main, subagent, request), loop stop, tool call after a forced close
import random
THINK_END = TOK.convert_tokens_to_ids('</think>')
_rnd = random.Random(5)
_words = 'graph cache worker thread kernel result buffer module import value check array table index timer guard output pass file line'.split()
prose = lambda n: ' '.join(' '.join(_rnd.choices(_words, k=9)) + f' {i}.' for i in range(n))      # ~11 tokens per sentence, never the same twice
CALLX = '<tool_call>\n<function=read_file>\n<parameter=path>\nd.txt\n</parameter>\n</function>\n</tool_call>'
SUB = osv.SUBAGENT + '\nBuild the file.'
ends = lambda: dict(SRV.stats['think_ends'])


def forced(name, r, e0, why, lo, hi, answer='Fertig.'):
    """the last request (an OpenAI answer) thought lo..hi tokens, was closed because of why, and its answer is complete"""
    m, l = r['choices'][0]['message'], SRV.stats['last_think']
    check(f'{name}: closed by {why}', l['end'] == why and lo <= l['tokens'] <= hi and ends()[why] == e0[why] + 1, (l, e0, ends()))
    check(f'{name}: answer complete, no tag leaks', m['content'] == answer and '</think>' not in m.get('reasoning_content', ''), m['content'])
    check(f'{name}: one </think> in the context', SRV.ctx[-l['tokens'] - 200:].count(THINK_END) == 1)
    consistent(name)


chat = lambda text, **kw: post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': text}], **kw})
long_think = prose(1000) + '\n</think>\n\n'
check('default budgets', (a.think_budget, a.think_budget_sub) == (8000, 2500))
SRV.a.think_budget, SRV.a.think_budget_sub, SRV.a.think_soft = 600, 150, 0
for eff in (None, 'high'):
    e0 = ends(); E.say(long_think + 'Fertig.')
    r = chat('denk lange', **({'reasoning_effort': eff} if eff else {}))
    forced(f'budget (effort {eff})', r, e0, 'budget', 600, 675)
    check('budget: closed at the end of a sentence', r['choices'][0]['message']['reasoning_content'].endswith('.'), r['choices'][0]['message']['reasoning_content'][-30:])
e0 = ends(); E.say('wort ' * 3000 + '\n</think>\n\nFertig.')
osv.ThinkLimit.LOOP_COPIES = 10 ** 9                              # only the budget: no sentence end in sight -> the hard limit
forced('hard limit', chat('ohne Satzende'), e0, 'budget', 675, 675); osv.ThinkLimit.LOOP_COPIES = 3
e0 = ends(); E.say(long_think + 'Fertig.'); forced('request lowers the budget', chat('kurz', reasoning={'max_tokens': 80}), e0, 'budget', 80, 90)
e0 = ends(); E.say(long_think + 'Fertig.'); forced('request cannot raise it', chat('viel', reasoning={'max_tokens': 5000}), e0, 'budget', 600, 675)
e0 = ends(); E.say(long_think + 'Fertig.'); r = chat('kleines Limit', max_tokens=200)
forced('half of max_tokens stays for the answer', r, e0, 'budget', 80, 100); check('small max_tokens: finish stop', r['choices'][0]['finish_reason'] == 'stop', r['usage'])
for name, c in [('string', SUB), ('parts', [{'type': 'text', 'text': SUB}, {'type': 'text', 'text': 'more'}])]:
    e0 = ends(); E.say(long_think + CALLX)
    r = post('/v1/chat/completions', {'messages': [{'role': 'system', 'content': 'x'}, {'role': 'user', 'content': c}], 'tools': TOOLS, 'reasoning_effort': 'high'})
    forced(f'subagent ({name})', r, e0, 'budget', 150, 168, None)
    check(f'subagent ({name}): tool call after the forced close', r['choices'][0]['finish_reason'] == 'tool_calls'
          and json.loads(r['choices'][0]['message']['tool_calls'][0]['function']['arguments']) == {'path': 'd.txt'}, r['choices'][0])
cap = lambda text: osv.build_request(SRV.a, {}, [{'role': 'user', 'content': text}], [])['think_cap']
check('marker only at the start of the first user message', cap(SUB) == 150 and cap('Text: ' + SUB) == 600 and
      osv._think_cap(SRV.a, [{'role': 'user', 'content': 'a'}, {'role': 'user', 'content': SUB}]) == 600)
SRV.a.think_budget = 100; check('subagent budget only lowers', cap(SUB) == 100); SRV.a.think_budget = 600
# the same through the Google format (as OpenCode sends it) and Anthropic, streamed
gb = {'contents': [{'role': 'user', 'parts': [{'text': SUB}]}], 'generationConfig': {'maxOutputTokens': 16384, 'thinkingConfig': {'includeThoughts': True, 'thinkingLevel': 'high'}},
      'tools': [{'functionDeclarations': [{'name': 'read_file', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}]}]}
E.say(long_think + CALLX)
ps = [p for e in stream(f'/v1beta/models/{osv.MODEL_ID}:streamGenerateContent?alt=sse', gb) for c in e.get('candidates', []) for p in (c.get('content') or {}).get('parts', [])]
th = ''.join(p.get('text', '') for p in ps if p.get('thought'))
check('gemini stream: subagent, thoughts then the call', SRV.stats['last_think']['end'] == 'budget' and 150 <= SRV.stats['last_think']['tokens'] <= 168 and th.rstrip().endswith('.')
      and [p['functionCall']['args'] for p in ps if 'functionCall' in p] == [{'path': 'd.txt'}] and not any('think>' in p.get('text', '') for p in ps), ps[-2:])
E.say(long_think + 'Fertig.')
ev = stream('/v1/messages', {'max_tokens': 4000, 'thinking': {'type': 'enabled', 'budget_tokens': 100}, 'messages': [{'role': 'user', 'content': 'hi'}]})
check('anthropic stream: budget_tokens, answer complete', ''.join(e['delta'].get('text', '') for e in ev if e['type'] == 'content_block_delta') == 'Fertig.'
      and 100 <= SRV.stats['last_think']['tokens'] <= 112 and ev[-1]['type'] == 'message_stop', SRV.stats['last_think'])
TW = [{'type': 'function', 'function': {'name': 'w', 'description': 'x', 'parameters': {'type': 'object', 'properties': {}}}}]
for tl, mt, want in ((TW, 4000, True), (None, 4000, False), (TW, 1000, False)):
    E.say(' '.join(f'Idee {i} mal {i * 7919 % 1000}.' for i in range(400)) + '\n</think>\n\nTrotzdem fertig')
    r = post('/v1/chat/completions', dict({'messages': [{'role': 'user', 'content': f'Haenger {mt} {want}'}], 'max_tokens': mt}, **({'tools': tl} if tl else {})))['choices'][0]['message']
    check(f'closed thinking ends with try or report: {want}', r['reasoning_content'].rstrip().endswith('report exactly that.') == want and r['content'] == 'Trotzdem fertig', (r['reasoning_content'][-120:], r['content']))
consistent('closed thinking with last words')
# agents learn how much fits into one reply, with the number their client set
def note(body): return osv.build_request(SRV.a, body, *osv.openai_to_chat(body)[:2])['messages'][0]
sm = [{'role': 'system', 'content': 'Regeln'}, {'role': 'user', 'content': 'hi'}]
q = note({'messages': sm, 'tools': TW, 'max_tokens': 16384}); check('size note: number of the client', q['content'].startswith('Regeln\n\n# Size of one reply') and '16,384 tokens' in q['content'] and '24,000 characters' in q['content'], q)
check('size note: another limit, another number', '32,768 tokens' in note({'messages': sm, 'tools': TW, 'max_tokens': 32768})['content'])
check('size note: only with tools and a system prompt', note({'messages': sm})['content'] == 'Regeln' and note({'messages': sm[1:], 'tools': TW})['content'] == 'hi')
# soft limit: told inside the thinking to come to an end, goes on by itself; cut off only at twice the budget
SRV.a.think_soft = 1; N1, N2 = osv.NUDGES[0].strip(), osv.NUDGES[1].strip()
def soft(words, bud=600, **kw):
    th = ' '.join(f'Idee {i} mal {i * 7919 % 1000}.' for i in range(words)); E.say(th + '\n</think>\n\nAntwort'); SRV.a.think_budget = bud
    r = post('/v1/chat/completions', dict({'messages': [{'role': 'user', 'content': f'weich {words}'}], 'max_tokens': 8000}, **kw))['choices'][0]['message']; return th, r['reasoning_content'], r['content'], SRV.stats['last_think']
th, rc, ct, lt = soft(40); check('soft limit: short thinking is left alone', rc == th and ct == 'Antwort' and lt['end'] == 'model', lt)
th, rc, ct, lt = soft(80); check('soft limit: one nudge, then the model ends by itself with every thought kept', rc.count(N1) == 1 and N2 not in rc and rc.replace('\n\n' + N1 + '\n\n', ' ').split() == th.split() and ct == 'Antwort' and lt['end'] == 'model', (lt, rc[-300:]))
th, rc, ct, lt = soft(400, 1000); check('soft limit: two nudges, cut off only at twice the budget', rc.count(N1) == 1 and rc.count(N2) == 1 and ct == 'Antwort' and lt['end'] == 'budget' and 1700 <= lt['tokens'] <= 2010, lt)
th, rc, ct, lt = soft(400, reasoning={'max_tokens': 200}); check('soft limit: a smaller budget of the client is kept to', N1 not in rc and lt['tokens'] <= 230, lt)
consistent('soft limit')
SRV.a.think_budget, SRV.a.think_budget_sub = 8000, 2500
# loop: 700 tokens of prose, then the same three sentences for ever
block = 'Let me go with the first design. Wait, the guard runs again and returns early. Hmm, let me reconsider the whole plan.\n\n'
pre, nb = prose(60), len(TOK(block, add_special_tokens=False).input_ids)
np = len(TOK(pre, add_special_tokens=False).input_ids)
e0 = ends(); E.say(pre + '\n\n' + block * 80 + '</think>\n\nFertig.')
forced('loop', chat('Schleife'), e0, 'loop', np + 200, np + 200 + 2 * nb + 64)
e0 = ends(); E.say(pre + ' ' + '0, ' * 2000 + '\n</think>\n\nFertig.'); forced('loop of one short piece', chat('Nullen'), e0, 'loop', np + 190, np + 270)
e0 = ends(); E.say(pre + '\n' + (prose(8) + '\n') * 2 + 'ok\n</think>\n\nFertig.'); r = chat('zweimal')
check('a block said twice is no loop', SRV.stats['last_think']['end'] == 'model' and r['choices'][0]['message']['content'] == 'Fertig.', SRV.stats['last_think'])
code = ''.join(f"x{i} = {i * 7}\nfor (const w of workers) await w.terminate(); // stop every worker and wait for it\n" for i in range(40))
E.say(code + '\n</think>\n\nFertig.'); chat('Code'); check('the same code line 40 times between others is no loop', SRV.stats['last_think']['end'] == 'model', SRV.stats['last_think'])
E.say('Let me see.\n</think>\n\nFertig. ' + block * 12); r = chat('Schleife in der Antwort')
check('repetition in the answer is left alone', r['choices'][0]['message']['content'].count('Hmm') == 12 and SRV.stats['last_think']['end'] == 'model', SRV.stats['last_think'])
# thinking off: nothing is counted, nothing is closed
e0, l0 = ends(), SRV.stats['last_think']
E.say(block * 12 + 'Ende.'); SRV.a.think_budget = 16; r = chat('schnell', reasoning_effort='none'); SRV.a.think_budget = 8000
check('thinking off: unchanged', r['choices'][0]['message']['content'] == block * 12 + 'Ende.' and 'reasoning_content' not in r['choices'][0]['message'] and ends() == e0
      and SRV.stats['last_think'] == l0, r['choices'][0]['message'])
# the model's own </think> exactly at the limit: no second one
SRV.a.think_budget = 16; w16 = 'eins zwei drei vier'
for k in range(10, 22):
    E.say('wort ' * k + '\n</think>\n\nFertig.'); r = chat(f'Grenze {k}')
    check(f'own close near the limit ({k})', r['choices'][0]['message']['content'] == 'Fertig.' and SRV.ctx[-60:].count(THINK_END) == 1, r['choices'][0]['message'])
SRV.a.think_budget = 8000
with urllib.request.urlopen(URL + '/ornith/status') as rr: st = json.loads(rr.read())
check('status shows why thinking ended', st['think_budget'] == 8000 and st['think_budget_sub'] == 2500 and st['think_ends']['loop'] == 2 and st['think_ends']['budget'] > 5
      and st['last_think']['end'] in ('model', 'budget'), {k: v for k, v in st.items() if 'think' in k})
print(f'\n{len(FAILS)} failed' if FAILS else '\nall passed')
sys.exit(1 if FAILS else 0)
