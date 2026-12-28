"""Parallel requests (multi.py) with the fake engine: every answer follows from the tokens in the slot's own cache and every move of
a state is checked against its hash, so a mix-up between conversations fails. Run: python test_multi.py"""
import http.client, json, os, shutil, socket, sys, tempfile, threading, time, types, urllib.request
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ornith_serve as osv, multi
from fake_engine import FakeEngine, FakeMultiQ, FakePrefill, FakeVision, state_hash, tokenizer

TOK = tokenizer()
SNAP = tempfile.mkdtemp(prefix='ornith-multi-')
FAILS, PORT = [], [int(os.environ.get('TEST_PORT', 18950))]
multi.JOIN_S = 0.05
UNEXPECTED = []                                                   # errors the scheduler swallowed and only logged


def _exc():
    import traceback
    UNEXPECTED.append(repr(sys.exc_info()[1])); traceback.print_exc()
multi.traceback = types.SimpleNamespace(print_exc=_exc, print_exception=lambda *a: None)


def check(name, cond, info=''):
    print(('ok   ' if cond else 'FAIL ') + name + (f'  [{info}]' if info and not cond else ''), flush=True)
    if not cond: FAILS.append(name)


# a disk snapshot module with kvsnap's functions
fk = types.ModuleType('kvsnap')


def _save(e, folder, ids, mode='exact', logits=None):
    kv = e.kv()[:len(ids)].clone()
    assert int(e.S) == state_hash(ids) and kv.tolist() == list(ids), 'snapshot of the wrong cache rows'
    os.makedirs(folder, exist_ok=True)
    torch.save({'S': e.S.clone(), 'conv': e.conv_state.clone(), 'Kr': e.Kr.clone(), 'kv': kv, 'ids': list(ids), 'logits': logits}, os.path.join(folder, 'state.pt'))


def _load(e, folder, ids):
    d = torch.load(os.path.join(folder, 'state.pt'))
    e.reset(); e.ensure_kv(len(ids))
    e.S.copy_(d['S']); e.conv_state.copy_(d['conv']); e.Kr.copy_(d['Kr']); e.kv()[:len(ids)] = d['kv']
    return d['ids'] == list(ids)


def _view(e, ck):
    ar = ck.kv if ck.kv is not None else e.arena
    return types.SimpleNamespace(S=ck.S, conv_state=ck.conv, Kr=ck.Kr, kv=lambda: ar[:len(ar) // 4 * 4].view(torch.int32))
fk.save, fk.load, fk.view, fk.wait, fk.enforce_cap = _save, _load, _view, lambda: None, lambda *a, **k: None
fk.saved_ids = lambda d: torch.load(os.path.join(d, 'state.pt'))['ids'] if os.path.isfile(os.path.join(d, 'state.pt')) else None
fk.saved_logits = lambda d: torch.load(os.path.join(d, 'state.pt'))['logits']
sys.modules['kvsnap'] = fk


class Srv:
    def __init__(self, snap='', park='1', ctx=65536, **kw):
        self.e = FakeEngine(TOK, max_ctx=ctx)
        self.e.answers = {'#none#': ''}
        PORT[0] += 1
        self.port = PORT[0]
        self.a = osv.parse_args(['--config', 'none.json', '--port', str(self.port), '--snapshots', snap, '--snap-min', '100', '--snap-grow', '10', '--park-gb', park,
                                 '--temperature', '0', '--ctx', str(ctx), '--agents', '4', '--agents-hold', '0.4'] + [x for k, v in kw.items() for x in ('--' + k.replace('_', '-'), str(v))])
        self.a.config = os.path.join(SNAP, f'cfg{self.port}.json')
        self.s, self.h = osv.serve(self.a, self.e, FakePrefill(self.e), TOK)
        threading.Thread(target=self.h.serve_forever, daemon=True).start()
        assert self.s.ready.wait(20)

    def conn(self, path, body):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60)
        c.request('POST', path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        return c

    def post(self, path, body):
        c = self.conn(path, body); r = c.getresponse()
        return r.status, json.loads(r.read())

    def ask(self, msgs, **kw): return self.post('/v1/chat/completions', dict({'messages': msgs}, **kw))

    def stop(self): self.h.shutdown(); self.h.server_close()

    def wait(self, cond, t=15):
        t0 = time.time()
        while not cond() and time.time() - t0 < t: time.sleep(0.005)
        return cond()

    def sane(self, name):
        """what the server believes and what engine and slots hold is the same (run on the GPU thread)"""
        def f():
            bad = []
            for v in self.s.sched.views():
                if v.slot is None: n, S, t = int(self.e.conv_state), int(self.e.S), self.e.kv()[:len(v.ctx)].tolist()
                else: st = self.s.sched.m.st[v.slot]; n, S, t = st.pos, int(st.S), st.kv[:st.pos].tolist()
                if n != len(v.ctx) or S != state_hash(v.ctx) or t != v.ctx: bad.append((v.slot, n, len(v.ctx)))
                for k in v.live:
                    if k.ids != v.ctx[:k.n] or int(k.S) != state_hash(k.ids): bad.append(('ckpt', v.slot, k.n))
            for k in self.s.parked.values():
                if int(k.S) != state_hash(k.ids) or k.kv.view(torch.int32)[:k.n].tolist() != k.ids: bad.append(('parked', k.n))
            return bad
        out = []
        orig, self.s.configure = self.s.configure, lambda b: out.append(f()) or {}
        try: self.s.call(self.s.configure, {})
        finally: self.s.configure = orig
        check(name + ': all states belong to their conversations', out == [[]], out)


class Stream(threading.Thread):
    """a streaming request; content, the time of every piece, final state"""

    def __init__(self, srv, msgs, **kw):
        super().__init__(daemon=True)
        self.srv, self.body, self.text, self.times, self.calls, self.fin, self.err, self.usage = srv, dict({'messages': msgs, 'stream': True, 'stream_options': {'include_usage': True}}, **kw), '', [], [], None, None, None
        self.start()

    def run(self):
        self.c = self.srv.conn('/v1/chat/completions', self.body)
        try:
            self.r = self.c.getresponse()
            for line in self.r:
                line = line.decode()
                if not line.startswith('data: {'): continue
                d = json.loads(line[6:])
                if 'error' in d: self.err = d['error']['message']; continue
                self.usage = d.get('usage') or self.usage
                for ch in d['choices']:
                    if ch['delta'].get('content') or ch['delta'].get('reasoning_content'): self.times.append(time.time())
                    self.text += ch['delta'].get('content') or ''
                    self.calls += ch['delta'].get('tool_calls') or []
                    self.fin = ch['finish_reason'] or self.fin
        except (OSError, ValueError, AttributeError, http.client.HTTPException) as ex:
            self.err = self.err or repr(ex)

    def cut(self):
        s = self.c.sock or self.r.fp.raw._sock
        s.shutdown(socket.SHUT_RDWR); s.close()


def ans(name, n): return 'x\n</think>\n\n' + ' '.join(f'{name}{i}' for i in range(n))
def text(name, n): return ' '.join(f'{name}{i}' for i in range(n))
def user(t): return {'role': 'user', 'content': t}
def overlap(ss): return max(s.times[0] for s in ss) < min(s.times[-1] for s in ss)


# ---- 1 parallel streams
A = Srv()
e, s = A.e, A.s
e.answers = {f'#{k}#': ans(k, 60 + 10 * i) for i, k in enumerate(['ant', 'bee', 'cat', 'dog', 'elk', 'fox'])}
code, r = A.ask([user('#ant# alone')])
check('one request: single engine, no switch', r['choices'][0]['message']['content'] == text('ant', 60) and s.sched.switches == 0 and s.sched.m is None)
e.delay = 0.004
for names in (['ant', 'bee'], ['ant', 'bee', 'cat'], ['ant', 'bee', 'cat', 'dog']):
    e.slots_used = 0
    ss = [Stream(A, [user(f'#{k}# question of {k}, {len(names)} at once')]) for k in names]
    for x in ss: x.join(60)
    check(f'{len(names)} streams: own answer each', [x.text for x in ss] == [text(k, 60 + 10 * i) for i, k in enumerate(names)] and all(x.fin == 'stop' for x in ss), [(x.text[:40], x.err) for x in ss])
    check(f'{len(names)} streams: really at the same time', e.slots_used == len(names) and overlap(ss), e.slots_used)
    A.sane(f'{len(names)} streams')

# ---- 2 join and leave, back to single, and again
A.wait(lambda: s.sched.m is None)
sw = s.sched.switches
e.answers['#long#'] = ans('long', 300)
L = Stream(A, [user('#long# story')]); A.wait(lambda: len(L.times) > 20)
check('a lone answer runs in the single engine', s.sched.m is None and s.main.conv is not None)
J = Stream(A, [user('#bee# joins')]); J.join(30)
check('joined while the other goes on', J.text == text('bee', 70) and L.is_alive() and s.sched.m is not None)
n = len(L.times); ok = A.wait(lambda: s.sched.m is None)
check('back to single with the answer still running', ok and L.is_alive(), (ok, L.is_alive()))
J = Stream(A, [user('#cat# joins later')]); J.join(30)
L.join(60)
check('mode switched back and forth, long answer complete', L.text == text('long', 300) and J.text == text('cat', 80) and s.sched.switches - sw >= 3, (L.err, len(L.text), s.sched.switches - sw))
A.sane('after the switches')

# ---- 3 follow-ups find their conversation wherever it is
A.wait(lambda: s.sched.m is None)
convs = {k: [user(f'#{k}# topic ' + f'{k}word ' * 300)] for k in ('ant', 'bee', 'cat')}
A.a.agents_hold = 5
ss = {k: Stream(A, m) for k, m in convs.items()}
for x in ss.values(): x.join(60)
for where in ('slot', 'parked / live'):
    if where == 'slot': check('idle: the conversations stay in their slots', sum(bool(v.ctx) for v in s.sched.slots) == 3)
    if where != 'slot': check('idle: slots closed', A.wait(lambda: s.sched.m is None))
    for k in convs: convs[k] += [{'role': 'assistant', 'content': ss[k].text}, user(f'#{k}# more ({where})')]
    st0 = e.steps
    ss = {k: Stream(A, m) for k, m in convs.items()}
    for x in ss.values(): x.join(60)
    got = {k: x.usage['prompt_tokens_details']['cached_tokens'] for k, x in ss.items()}
    check(f'follow-up from {where}: cache used, right answers', all(v >= 300 for v in got.values()) and all(ss[k].text == e.answers[f'#{k}#'].split('\n\n')[1] for k in ss), got)
    A.sane(f'follow-up from {where}')
    A.a.agents_hold = 0.4

# ---- 4 shared system prompt, all at once
A.wait(lambda: s.sched.m is None)
SYS = {'role': 'system', 'content': 'Rules: ' + ' '.join(f'Point {i} matters.' for i in range(1200))}
st0, e.delay = e.steps, 0.001
ss = [Stream(A, [SYS, user(f'#{k}# sub task')]) for k in ('ant', 'bee', 'cat', 'dog')]
for x in ss: x.join(90)
sysn = min(x.usage['prompt_tokens'] for x in ss)
gen = sum(x.usage['completion_tokens'] for x in ss)
check('shared system prompt read once', e.steps - st0 - gen < sysn + 400 and sum(x.usage['prompt_tokens_details']['cached_tokens'] > 4096 for x in ss) == 3, (e.steps - st0 - gen, sysn, [x.usage for x in ss]))
check('shared system prompt: right answers', [x.text for x in ss] == [text(k, 60 + 10 * i) for i, k in enumerate(['ant', 'bee', 'cat', 'dog'])], [x.err for x in ss])
A.sane('shared system prompt')

# ---- 5 a long prompt does not stop the running answers (takt fixed = the old clock)
e.delay = 0.002; A.a.takt = 'fixed'; A.a.read_share = 0.5
e.answers['#long#'] = ans('long', 350)
L = Stream(A, [user('#long# again')]); A.wait(lambda: len(L.times) > 20)
P = Stream(A, [user('text ' * 20000 + '#dog#')]); A.wait(lambda: P.times)
during = [t for t in L.times if P.times and t < P.times[0]]
gaps = [b - a for a, b in zip(during, during[1:])]
L.join(60); P.join(60)
check('long prompt: read in pieces with tokens of the other stream in between', max(gaps) < 1.7 and sum(g > 0.3 for g in gaps) >= 4, (max(gaps), sum(g > 0.3 for g in gaps)))
check('long prompt: both answers right', L.text == text('long', 350) and P.text == text('dog', 90), (L.err, P.err))
# the other way round: a short question arrives while a long prompt is being read by the single engine
A.wait(lambda: s.sched.m is None)
e.delay = 0.0003
P = Stream(A, [user('other ' * 30000 + '#cat#')]); time.sleep(0.4)
Q = Stream(A, [user('#ant# quick')]); Q.join(60); quick = not P.times
P.join(60)
check('a short question overtakes the reading of a long prompt', quick and Q.text == text('ant', 60) and P.text == text('cat', 80), (quick, Q.err, P.err))
A.sane('long prompts')

# ---- 5b takt cap / layers. Costs of the real engine (v3) at a tenth of the time: 0.63 s per piece + 1.14 ms per token, 44 ms per pass
P_ = multi.Pace()
sizes = lambda rem, stall, p0=1500: (lambda out: [out.append(P_.piece(rem - sum(out), p0, stall)) or out[-1] for _ in iter(lambda: sum(out) < rem, False)])([])
check('piece size: 4096 when nobody generates', sizes(20000, None) == [4096] * 3 + [4096, 3616] or sizes(20000, None)[0] == 4096, sizes(20000, None))
check('piece size: 1024 for 1.5 s, 1536 for 2.2 s, at least 1024', sizes(16000, 1.5)[0] == 1024 and sizes(16000, 2.2)[0] == 1536 and P_.piece(9000, 120000, 0.5) == 1024 and P_.piece(9000, 120000, 1.5, 256) == 256)
check('piece size: all read, no small rest', all(sum(sizes(r, st)) == r and (len(sizes(r, st)) == 1 or min(sizes(r, st)) >= 512) for r in (1, 15, 700, 1025, 1100, 2047, 2049, 4097, 5000, 9999) for st in (1.5, 2.2, None)))
for _ in range(20): P_.learn(1024, 1500, 0.9); P_.learn(4096, 1500, 2.7)
check('piece size: a faster reader gets bigger pieces', P_.piece(16000, 1500, 1.5) >= 2048, (P_.k, P_.piece(16000, 1500, 1.5)))
from fake_engine import FakeMultiQ as FM
e.answers['#long#'] = ans('long', 500)
READS = []; old_pf = FM.prefill
def spy(self, b, ids, pf, p0=0, log=None, tick=None): READS.append((b, len(ids), bool(tick))); return old_pf(self, b, ids, pf, p0=p0, log=log, tick=tick)
FM.prefill = spy
GAP, SPEED = {}, {}
for takt in ('fixed', 'cap', 'layers'):
    A.wait(lambda: s.sched.m is None)
    s.sched.pace = multi.Pace(); s.sched.pace.k = {True: .1, False: .1}
    e.delay, e.read_cost = 0.0044, (0.063, 0.000114)
    r = A.post('/ornith/config', {'takt': takt, 'read_stall': 0.2 if takt == 'cap' else 1.5})[1]
    L = Stream(A, [user(f'#long# {takt}')]); A.wait(lambda: len(L.times) > 20)
    X = Stream(A, [user('#fox# start')]); X.join(30); READS.clear()
    P = Stream(A, [user(f'{takt} ' + 'text ' * 16000 + '#dog#')]); t0 = time.time(); A.wait(lambda: P.times)
    during = [t for t in L.times if t0 < t < P.times[0]]
    GAP[takt], SPEED[takt] = max(b - a for a, b in zip(during, during[1:])), 16000 / (P.times[0] - t0)
    big = [n for _, n, _ in READS if n > 100]; tk = [x for *_, x in READS]
    L.join(60); P.join(60)
    check(f'takt {takt}: both answers right', L.text == text('long', 500) and P.text == text('dog', 90), (L.err, P.err, len(L.text)))
    check(f'takt {takt}: piece sizes', r['takt'] == takt and max(big) <= {'fixed': 4096, 'cap': 1536, 'layers': 2048}[takt] and any(tk) == (takt == 'layers'), (big, tk))
    A.sane(f'takt {takt}')
print('     longest gap', {k: round(v, 3) for k, v in GAP.items()}, 'reading tok/s', {k: round(v) for k, v in SPEED.items()})
check('longest gap: fixed > cap > layers', GAP['fixed'] > 1.6 * GAP['cap'] > 1.6 * GAP['layers'], GAP)
class _C:
    def __init__(self, op, n=0): self.op, self.view, self.req = op, type('V', (), {'ctx': [0] * n})(), {'ids': []}
def bal(*cs):
    old = s.sched.active, s.sched.pace; s.sched.active, s.sched.pace, s.sched.answer = lambda: list(cs), type(old[1])(), 400.0      # the real engine's times, not what the fake one taught
    try: return s.sched._balance()
    finally: s.sched.active, s.sched.pace = old
R_, W_ = lambda n: _C(([0] * n, 0, None)), lambda n=0: _C(5, n); BL = (bal(R_(8000), R_(8000), R_(8000), W_()), bal(R_(8000), W_()), bal(R_(8000), W_(), W_(), W_()), bal(R_(100), W_(), W_(), W_()))
check('automatic share: many readers -> reading first, many writers or a short text -> writing first', BL[0] < BL[1] < BL[2] <= BL[3] and min(BL) >= 0.25 and max(BL) <= 3, BL)
check('takt: wrong values are refused', all(A.post('/ornith/config', b)[0] == 400 for b in ({'takt': 'x'}, {'read_stall': 0}, {'read_share': 'a'}, {'read_min': 1})) and s.a.takt == 'layers')

# two readers beside a writer: a short prompt does not wait for all of a long one, both advance
for takt in ('cap', 'layers'):
    s.a.takt, s.a.read_stall = takt, 0.2
    L = Stream(A, [user(f'#long# fair {takt}')]); A.wait(lambda: len(L.times) > 20)
    P = Stream(A, [user(f'fair {takt} ' + 'text ' * 16000 + '#dog#')]); A.wait(lambda: any(len(c.op[0]) < 13000 for c in s.sched.active() if isinstance(c.op, tuple)))
    READS.clear(); Q = Stream(A, [user(f'short {takt} ' + 'word ' * 3000 + '#ant#')]); A.wait(lambda: Q.times)
    first = not P.times; order = [b for b, n, _ in READS if n > 100]
    for x in (L, P, Q): x.join(60)
    check(f'takt {takt}: two readers take turns, the short one is first', first and len(set(order)) == 2 and [x.text for x in (L, P, Q)] == [text('long', 500), text('dog', 90), text('ant', 60)], (first, order, [x.err for x in (L, P, Q)]))

# takt layers: things that go wrong in the middle of a piece (the fake engine refuses any change of the pool there)
def reading(): return FM.busy or any(getattr(s.sched.m, 'busy', False) for _ in [0])
def pair(q, tag):
    A.wait(lambda: s.sched.m is None)
    L = Stream(A, [user(f'#long# {tag}')]); A.wait(lambda: len(L.times) > 10)
    W = Stream(A, [user(f'{q} {tag}')]); A.wait(lambda: len(W.times) > 3)
    P = Stream(A, [user(f'{tag} ' + 'text ' * 9000 + '#dog#')]); A.wait(reading)
    return L, W, P
s.a.takt = 'layers'
L, W, P = pair('#elk#', 'cancel'); W.cut()
for x in (L, P): x.join(60)
check('layers: a writer that leaves in the middle of a piece', L.text == text('long', 500) and P.text == text('dog', 90), (L.err, P.err)); A.sane('layers cancel')
e.answers['#gnu#'] = ans('gnu', 200); old = osv.Server._sample; HIT = []
def bad(self, *a):
    if self.sched.inside and self.cur.conv and '#gnu#' in self.cur.conv.req['prompt']: HIT.append(1); raise RuntimeError('sampling broke')
    return old(self, *a)
osv.Server._sample = bad
L, W, P = pair('#gnu#', 'sample')
for x in (L, W, P): x.join(60)
osv.Server._sample = old
check('layers: an error of a writer in the middle of a piece ends only that one', HIT and 'sampling broke' in (W.err or '') and L.text == text('long', 500) and P.text == text('dog', 90), (HIT, L.err, W.err, P.err)); A.sane('layers error')
old_step = FM.step
def bad_step(self, toks):
    if self.busy: raise RuntimeError('poisoned pass')
    return old_step(self, toks)
FM.step = bad_step
L, W, P = pair('#gnu#', 'pass')
for x in (L, W, P): x.join(60)
FM.step = old_step
check('layers: a pass that fails in the middle of a piece: all end, the server lives on', all('poisoned pass' in (x.err or '') for x in (L, W, P)) and A.ask([user('#ant# after it')])[1]['choices'][0]['message']['content'] == text('ant', 60), [x.err for x in (L, W, P)]); A.sane('layers failed pass')
FM.poison_read = TOK(' zebra', add_special_tokens=False).input_ids[0]
A.wait(lambda: s.sched.m is None)
L = Stream(A, [user('#long# reader fails')]); A.wait(lambda: len(L.times) > 10)
P = Stream(A, [user('text ' * 3000 + ' zebra #dog#')])
for x in (L, P): x.join(60)
FM.poison_read = None
check('layers: the reader fails, the writer goes on', 'poisoned prompt' in (P.err or '') and L.text == text('long', 500), (L.err, P.err)); A.sane('layers reader fails')
# writers that reach the end of their KV chunk while a piece is read
A.wait(lambda: s.sched.m is None)
L = Stream(A, [user('pad ' * 3900 + '#long# border')]); A.wait(lambda: len(L.times) > 10)
P = Stream(A, [user('border ' + 'text ' * 9000 + '#dog#')])
for x in (L, P): x.join(60)
check('layers: a writer crosses a chunk border', L.text == text('long', 500) and P.text == text('dog', 90), (L.err, P.err)); A.sane('layers border')
FM.prefill = old_pf; e.read_cost = None; s.a.takt, s.a.read_stall = 'cap', 1.5; e.answers['#long#'] = ans('long', 350)

# ---- 6 cancel in the middle, tool calls in parallel
e.delay = 0.004
ss = [Stream(A, [user(f'#{k}# cancel test')]) for k in ('long', 'bee', 'cat')]
A.wait(lambda: len(ss[0].times) > 5 and s.sched.m)
ss[0].cut(); t0 = time.time()
gone = A.wait(lambda: not any(c.cancel.is_set() for c in s.sched.active()), 5) and A.wait(lambda: len(s.sched.active()) <= 2, 5)
for x in ss[1:]: x.join(30)
check('cancel: that one ends, the others go on', gone and time.time() - t0 < 5 and [x.text for x in ss[1:]] == [text('bee', 70), text('cat', 80)], [x.err for x in ss])
A.sane('cancel')
TOOLS = [{'type': 'function', 'function': {'name': 'read_file', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}}]
for k in 'pqr': e.answers[f'#{k}#'] = f'x\n</think>\n\nLook {k}.\n<tool_call>\n<function=read_file>\n<parameter=path>\n{k}.txt\n</parameter>\n</function>\n</tool_call>'
ss = [Stream(A, [user(f'#{k}# tool')], tools=TOOLS) for k in 'pqr']
for x in ss: x.join(30)
check('tool calls in parallel', [(x.text.strip(), x.fin, json.loads(x.calls[0]['function']['arguments'])) for x in ss if x.calls] == [(f'Look {k}.', 'tool_calls', {'path': f'{k}.txt'}) for k in 'pqr'], [(x.text, x.fin, x.calls, x.err) for x in ss])
A.sane('tool calls')

# ---- 6b thinking is limited while the conversation changes places (single -> slot -> single)
A.wait(lambda: s.sched.m is None)
bud = A.a.think_budget, A.a.think_budget_sub
A.a.think_budget, A.a.think_budget_sub, A.a.think_soft = 300, 40, 0
wordy = ' '.join(f't{i}' for i in range(700))
loopy = ' '.join(f's{i}' for i in range(10)) + '\n' + 'Go with the first plan. Wait, that fails again. Let me think about it once more.\n' * 90
e.answers.update({'#wordy#': wordy + '\n</think>\n\nDone wordy.', '#loopy#': loopy + '</think>\n\nDone loopy.', '#sub#': wordy + '\n</think>\n\nDone sub.'})
e.delay = 0.004
ends = dict(s.stats['think_ends'])
W = Stream(A, [user('#wordy# one')]); A.wait(lambda: len(W.times) > 20); alone = s.sched.m is None
ss = [Stream(A, [user('#loopy# two')]), Stream(A, [user(osv.SUBAGENT + ' #sub#')])]
A.wait(lambda: s.sched.m is not None); slots = s.sched.m is not None and W.is_alive()
for x in [W] + ss: x.join(60)
check('limits in the slots: budget begun in the single engine, loop, subagent', alone and slots and [x.text for x in [W] + ss] == ['Done wordy.', 'Done loopy.', 'Done sub.'], [(x.text[:60], x.err) for x in [W] + ss])
now = s.stats['think_ends']
check('limits in the slots: reasons counted', (now['budget'] - ends['budget'], now['loop'] - ends['loop']) == (2, 1), (ends, now))
check('limits in the slots: lengths', 300 <= W.usage['completion_tokens'] <= 360 and ss[0].usage['completion_tokens'] < 330 and 40 <= ss[1].usage['completion_tokens'] <= 60, [x.usage for x in [W] + ss])
A.sane('limits in the slots')
A.wait(lambda: s.sched.m is None)
A.a.think_budget = 900
W = Stream(A, [user('#wordy# again')]); J = Stream(A, [user('#ant# joins')]); J.join(30)
A.wait(lambda: s.sched.m is None); back = W.is_alive(); W.join(60)
check('closed after coming back to the single engine', back and W.text == 'Done wordy.' and 900 <= W.usage['completion_tokens'] <= 1020, (back, W.text[:60], W.usage))
A.sane('closed after coming back')
A.a.think_budget, A.a.think_budget_sub = bud

# ---- 7 errors
FakeMultiQ.poison_read = TOK(' zebra', add_special_tokens=False).input_ids[0]
ss = [Stream(A, [user('#long# errors')])]; A.wait(lambda: len(ss[0].times) > 5)
ss += [Stream(A, [user('#bee# zebra ' + 'pad ' * 100)]), Stream(A, [user('#cat# fine')])]
for x in ss: x.join(60)
check('error in one slot: only that request fails', 'poisoned prompt' in (ss[1].err or '') and ss[0].text == text('long', 350) and ss[2].text == text('cat', 80), [x.err for x in ss])
FakeMultiQ.poison_read = None
A.sane('error in one slot')
old = osv.Server._sample
def bad(self, *a):
    if self.cur.conv and '#dog#' in self.cur.conv.req['prompt'] and len(self.ctx) > len(self.cur.conv.req['ids']) + 10: raise RuntimeError('sampling broke')
    return old(self, *a)
osv.Server._sample = bad
ss = [Stream(A, [user(f'#{k}# sampling')]) for k in ('bee', 'dog', 'cat')]
for x in ss: x.join(60)
osv.Server._sample = old
check('error while generating: only that request fails', 'sampling broke' in (ss[1].err or '') and [ss[0].text, ss[2].text] == [text('bee', 70), text('cat', 80)], [x.err for x in ss])
FakeMultiQ.poison = TOK('dog50', add_special_tokens=False).input_ids[0]
ss = [Stream(A, [user(f'#{k}# pass fails')]) for k in ('bee', 'dog')]
for x in ss: x.join(60)
FakeMultiQ.poison = None
check('a pass that fails ends the running ones, the server lives on', any('poisoned pass' in (x.err or '') for x in ss) and A.ask([user('#ant# after')])[1]['choices'][0]['message']['content'] == text('ant', 60), [x.err for x in ss])
A.sane('failed pass')

# ---- 8 more requests than slots, settings while running, images wait for the single engine
code, r = A.post('/ornith/config', {'agents': 2})
check('agents: live setting, stored', r['agents'] == 2 and json.load(open(A.a.config))['agents'] == 2 and A.post('/ornith/config', {'agents': 9})[0] == 400)
e.slots_used, names = 0, ['ant', 'bee', 'cat', 'dog', 'elk', 'fox']
ss = [Stream(A, [user(f'#{k}# overflow')]) for k in names]
A.wait(lambda: s.sched.m and len(s.sched.active()) == 2)
stt = json.loads(urllib.request.urlopen(f'http://127.0.0.1:{A.port}/ornith/status').read())
check('status shows the slots', stt['mode'] == 'multi' and len(stt['slots']) == 2 and all(v['state'] in ('reading', 'generating') for v in stt['slots']) and stt['queue'] == 6, stt)
t0 = time.time(); r = A.post('/ornith/config', {'agents': 4, 'quality': 'exact'})[1]
check('settings answer at once while requests run', time.time() - t0 < 0.5 and r['agents'] == 4 and any(x.is_alive() for x in ss), time.time() - t0)
for x in ss: x.join(60)
check('queue overflow: all answered, never more than allowed', [x.text for x in ss] == [text(k, 60 + 10 * i) for i, k in enumerate(names)] and e.slots_used == 2, (e.slots_used, [x.err for x in ss]))
A.post('/ornith/config', {'quality': 'fast'})
import base64, io
from PIL import Image
s.vision = FakeVision()
b = io.BytesIO(); Image.new('RGB', (300, 200), 'red').save(b, 'PNG')
img = {'role': 'user', 'content': [{'type': 'text', 'text': '#elk# picture'}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()}}]}
ss = [Stream(A, [user('#ant# before')]), Stream(A, [user('#bee# before')])]; A.wait(lambda: len(s.sched.active()) == 2)
I = Stream(A, [img]); time.sleep(0.05); T = Stream(A, [user('#cat# after the picture')])
for x in ss + [I, T]: x.join(60)
check('a request with a picture waits, runs alone and is not overtaken', I.text == text('elk', 100) and T.text == text('cat', 80) and I.times[0] < T.times[0] and ss[0].text == text('ant', 60), (I.err, T.err))
other = [Stream(A, [user('#ant# q')]), Stream(A, [user('#bee# q')], ornith={'quality': 'turbo'})]
for x in other: x.join(60)
check('another quality is not mixed into the pass', not overlap(other) and other[1].text == text('bee', 70), [x.err for x in other])
A.stop()

# ---- 9 the shared context is full: pause and go on, nothing is cut
B = Srv(ctx=16384, agents_ctx=16384)
multi.RESERVE = 100
B.e.answers = {'#a#': ans('a', 900), '#b#': ans('b', 900)}
ss = [Stream(B, [user('one ' * 6500 + '#a#')]), Stream(B, [user('two ' * 6500 + '#b#')])]
paused = B.wait(lambda: any(isinstance(w, multi.Conv) and w.saved for w in B.s.sched.wait), 60)
for x in ss: x.join(120)
check('context full: one is paused, both answers complete', paused and [x.text for x in ss] == [text('a', 900), text('b', 900)], (paused, [(x.err, x.fin, len(x.text)) for x in ss]))
B.sane('context full'); B.stop()
FakeMultiQ.limit = 8192                                            # the card has less room than asked for
B = Srv(ctx=16384); B.e.delay = 0.001
B.e.answers = {'#a#': ans('a', 300), '#b#': ans('b', 60)}
ss = [Stream(B, [user('one ' * 5000 + '#a#')]), Stream(B, [user('two ' * 5000 + '#b#')])]
for x in ss: x.join(60)
FakeMultiQ.limit = None; multi.RESERVE = 4096
check('a smaller pool than planned: one after the other, no flapping', [x.text for x in ss] == [text('a', 300), text('b', 60)] and B.s.sched.switches <= 2, (B.s.sched.switches, [x.err for x in ss]))
B.stop()

# ---- 10 shutdown while several answers run, everything is there after the restart
C = Srv(snap=os.path.join(SNAP, 's')); C.e.delay = 0.004
C.e.answers = {f'#{k}#': ans(k, 400) for k in 'abc'}
convs = {k: [user(f'#{k}# topic ' + f'{k}word ' * 300)] for k in 'abc'}
ss = [Stream(C, m) for m in convs.values()]
C.wait(lambda: all(len(x.times) > 10 for x in ss))
t0 = time.time(); C.s.submit(C.s.shutdown, True).get(timeout=4.5); dt = time.time() - t0
for x in ss: x.join(10)
check('window closed in multi mode: saved in time', dt < 4 and len(C.s.snaps) == 3 and C.s.sched.m is not None, (dt, len(C.s.snaps)))
C.stop()
D = Srv(snap=os.path.join(SNAP, 's')); D.e.delay = 0.004
D.e.answers = {f'#{k}#': ans(k, 50) for k in 'abc'}
ss = [Stream(D, m) for m in convs.values()]
for x in ss: x.join(30)
check('after the restart every conversation comes from disk into its slot', D.e.slots_used == 3 and all(x.usage['prompt_tokens_details']['cached_tokens'] >= 300 for x in ss)
      and [x.text for x in ss] == [text(k, 50) for k in 'abc'], (D.e.slots_used, [(x.usage, x.err) for x in ss]))
D.sane('after the restart')
D.wait(lambda: D.s.sched.m is None)
D.s.call(D.s.shutdown); D.stop()
check('no swallowed errors', not UNEXPECTED, UNEXPECTED)
shutil.rmtree(SNAP, ignore_errors=True)
print(f'\n{len(FAILS)} failed: {FAILS}' if FAILS else '\nall passed')
sys.exit(1 if FAILS else 0)
