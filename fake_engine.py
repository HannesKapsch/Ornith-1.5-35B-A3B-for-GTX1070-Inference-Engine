"""A fake engine with the interface of the real one, for tests and for working on the server without a GPU or the weights
(python ornith_serve.py --fake). It needs only the tokenizer files.

Its 'state' is a running hash of (position, token) and its KV cache stores the token of each position, so tests can check
that the prefix cache restored exactly the state of a conversation. It answers with the text given to say() (default: a
fixed note), token by token through the normal sampling path. With `answers` set the answer depends on the last user turn
that is in the KV cache, so a conversation that got the wrong cache gives the wrong answer."""
import os, time
import torch
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
M = (1 << 61) - 1


def tokenizer():
    """the model's tokenizer: from an installation (install.json / ORNITH_MODEL), else downloaded from Hugging Face (~20 MB)"""
    dirs = [os.environ.get('ORNITH_MODEL'), os.path.join(HERE, '..', 'ornith', 'model')]
    try:
        import json
        dirs.insert(0, json.load(open(os.path.join(HERE, 'install.json'), encoding='utf-8')).get('model_dir'))
    except (OSError, ValueError):
        pass
    for d in dirs:
        if d and os.path.isfile(os.path.join(d, 'tokenizer.json')): return AutoTokenizer.from_pretrained(d)
    return AutoTokenizer.from_pretrained('ornith-ai/Ornith-1.5-35B-A3B-NVFP4')


def state_hash(ids):
    h = 0
    for p, t in enumerate(ids): h = (h * 1000003 + t * 7919 + p) % M
    return h


class FakeEngine:
    CK, RING = 4096, 6144
    DEFAULT = 'This answer comes from the fake engine of ornith-serve (no model loaded).'

    def __init__(self, tok, max_ctx=65536):
        self.tok, self.max_ctx, self.V = tok, max_ctx, len(tok)
        self.END = tok.convert_tokens_to_ids('<|im_end|>')
        self.IM_START = tok.convert_tokens_to_ids('<|im_start|>')
        self.PAD = tok.convert_tokens_to_ids('<|image_pad|>')
        self.THINK_END = tok.convert_tokens_to_ids('</think>')
        self.CSB = self.CK * 4                                       # one int32 token per position
        self.arena = torch.zeros(max_ctx * 4 + self.CSB, dtype=torch.uint8)
        self.S = torch.zeros(1, dtype=torch.int64)                  # running hash of (pos, tok)
        self.conv_state = torch.zeros(1, dtype=torch.int64)         # number of tokens read
        self.Kr = torch.zeros(self.RING, dtype=torch.int64); self.Vr = self.Kr.clone()
        self.logits = torch.zeros(self.V)
        self.kv_chunks, self.steps, self.quality, self.delay, self.read_cost = 0, 0, None, 0.0, None      # read_cost: (seconds per piece, seconds per token) in a slot
        self.image_ropes, self.emb_rows = [], 0
        self.answers, self._ans, self.quiet, self.MultiQ, self.slots_used = {}, {}, False, FakeMultiQ, 0
        self.say('x\n</think>\n\n' + self.DEFAULT)

    def kv(self): return self.arena[:self.max_ctx * 4].view(torch.int32)

    def reset(self):
        self.S.zero_(); self.conv_state.zero_(); self.Kr.zero_(); self.kv_chunks = 0

    def ensure_kv(self, n): self.kv_chunks = max(self.kv_chunks, (n + self.CK - 1) // self.CK)

    def rope_state(self, n): return {'n': n}

    def set_rope_state(self, st): pass

    def set_quality(self, a, b): self.quality = b

    def add_image_rope(self, p0, gh, gw): self.image_ropes.append((p0, gh, gw))

    def set_langs(self, **kw): self.langs = kw

    def vram_split(self): return self.kv_chunks * self.CSB / 2 ** 30, 1.0

    def step(self, tok, pos):
        assert int(self.conv_state) == pos, f'state holds {int(self.conv_state)} tokens, asked to read position {pos}'
        self.ensure_kv(pos + 1)
        self.kv()[pos] = tok
        self.S[0] = (int(self.S) * 1000003 + tok * 7919 + pos) % M
        self.conv_state[0] = pos + 1
        self.Kr[pos % self.RING] = tok
        self.steps += 1
        if self.delay: time.sleep(self.delay)
        if self.quiet: return
        if self.answers: self.next_logits(self.kv()[:pos + 1], self.logits); return
        if tok == self.IM_START: self.gi = 0                        # a new prompt is read: answer from the start again
        else: self.gi = self.follow(self.script, self.gi, tok)
        self.logits.fill_(0); self.logits[self.script[min(self.gi, len(self.script) - 1)]] = 1

    def follow(self, script, n, t):
        """place in the script after token t; a think block the server closed early goes on after the script's own </think>"""
        if n < len(script) and t == script[n]: return n + 1
        if t == self.THINK_END and t in script[n:]: return script.index(t, n) + 1
        return n

    def next_logits(self, kv, out):
        """the next token follows from the tokens alone: the last <|im_start|> .. = what is answered so far, the turn before = the question"""
        t = kv[max(0, len(kv) - 6000):].tolist()
        heads = [i for i, x in enumerate(t) if x == self.IM_START]
        i, j = heads[-1] if heads else 0, heads[-2] if len(heads) > 1 else 0
        q = self.tok.decode(t[j:i])
        text = next((a for k, a in self.answers.items() if k in q), 'x\n</think>\n\n' + self.DEFAULT)
        if text not in self._ans: self._ans[text] = self.tok(text, add_special_tokens=False).input_ids + [self.END]
        script, n = self._ans[text], 0
        for x in t[i + 1:]: n = self.follow(script, n, x)
        out.fill_(0); out[script[min(n, len(script) - 1)]] = 1

    def say(self, text):
        """what the fake model answers next (the prompt ends inside <think>, so start with 'x\\n</think>\\n\\n')"""
        self.script, self.gi = self.tok(text, add_special_tokens=False).input_ids + [self.END], 0
        self.logits.fill_(0); self.logits[self.script[0]] = 1


class FakePrefill:
    def __init__(self, e): self.e = e

    def run(self, ids, p0=0, log=None, emb=None):
        if emb is not None:
            assert len(emb[0]) == len(emb[1]) and all(ids[int(j)] == self.e.PAD for j in emb[0]), 'embedding rows must sit on image pads'
            self.e.emb_rows += len(emb[0])
        for i, t in enumerate(ids):
            self.e.quiet = bool(self.e.answers) and i + 1 < len(ids)
            self.e.step(t, p0 + i)
            self.e.quiet = False
            if log and ((i + 1) % 4096 == 0 or i + 1 == len(ids)): log(f'prefill {i + 1}/{len(ids)} tokens (0s)')


class PoolFull(RuntimeError): pass


class Stale(RuntimeError): pass


class _Ck:
    """checkpoint of a slot (MULTI_CONTRACT.md): the KV rows stay in the slot until add_kv()"""

    def __init__(self, m, b, ids, msg_end):
        s = m.st[b]
        self.ids, self.n, self.msg_end, self.disk, self.rope, self._kv = list(ids), len(ids), msg_end, False, {'n': len(ids)}, None
        self.S, self.conv, self.logits = s.S.clone(), s.conv.clone(), m.LOG[b].clone()
        self.Kr = m.to_ring(s, m.e.RING); self.Vr = torch.zeros_like(self.Kr)
        self.home = (m, b, s.epoch, len(s.cuts))

    def rows(self):
        m, b, ep, k = self.home
        s = m.st[b] if m.open else None
        return s if s and s.epoch == ep and all(c >= self.n for c in s.cuts[k:]) else None

    @property
    def kv(self): self.add_kv(); return self._kv                  # like the real one: looking at it copies the rows

    def add_kv(self, e=None):
        if self._kv is not None: return
        s = self.rows()
        if s is None: raise Stale(f'the rows of this checkpoint ({self.n} tokens) are gone')
        m = self.home[0]
        self._kv = s.kv[:-(-self.n // m.e.CK) * m.e.CSB // 4].clone().view(torch.uint8)

    def nbytes(self): return sum(x.numel() * x.element_size() for x in (self.S, self.conv, self.Kr, self.Vr, self.logits, self._kv) if x is not None)

    def restore(self, e, full):
        assert full, 'a slot checkpoint has no KV rows in the engine'
        if full:
            e.reset(); e.ensure_kv(max(1, self.n)); e.arena[:self.kv.numel()].copy_(self.kv)
        e.S.copy_(self.S); e.conv_state.copy_(self.conv); e.Kr.copy_(self.Kr); e.Vr.copy_(self.Vr); e.logits.copy_(self.logits)


class _Slot: pass


class FakeMultiQ:
    """MultiQ as MULTI_CONTRACT.md describes it. Every slot has its own tokens and running hash, its ring has another length than the
    engine's, freed memory is overwritten with junk, and whenever a state moves the hash is checked against the tokens. poison: a token
    that makes step() fail; poison_read: one that makes prefill() fail"""
    WIN = 4096
    poison = poison_read = None
    passes = tokens = 0
    TICK, LAYERS, busy = True, 40, False                          # busy: a piece is being read, the pool must stay as it is
    limit = None                                                  # tokens the arena has room for (less than asked: a smaller pool)

    def __init__(self, eng, B, ctx=8192, log=None):
        self.e, self.B, self.CK, self.chunks, self.open = eng, B, eng.CK, -(-min(ctx, self.limit or ctx) // eng.CK), True
        self.ctx = self.chunks * self.CK
        self.LOG, self.st, self.reads = torch.zeros(B, eng.V), [_Slot() for _ in range(B)], []
        for s in self.st: s.epoch = 0; self._clear(s)
        assert self.free() >= 0

    pos = property(lambda self: [s.pos for s in self.st])

    def _clear(self, s):
        assert not self.busy, 'slot emptied in the middle of a piece'
        s.kv, s.S, s.conv = torch.full((0,), -7, dtype=torch.int32), torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64)
        s.ring, s.pos, s.epoch, s.cuts = torch.full((self.WIN,), -7, dtype=torch.int64), 0, s.epoch + 1, []
        s.used = False                                            # as in the real one: only prefill at 0, restore and load open a slot

    def free(self): return self.chunks - self.e.kv_chunks - sum(len(s.kv) // self.CK for s in self.st)

    def room(self, b): s = self.st[b]; return self.free() * self.CK + len(s.kv) - s.pos

    def can_step(self, b): s = self.st[b]; return s.used and s.pos < len(s.kv)

    def _grow(self, s, n):
        k = -(-n // self.CK) - len(s.kv) // self.CK
        assert k <= 0 or not self.busy, 'pool changed in the middle of a piece'
        if k > self.free(): raise PoolFull('context pool full')
        if k > 0: s.kv = torch.cat([s.kv, torch.full((k * self.CK,), -7, dtype=torch.int32)])

    def check(self, b, ids=None):
        s = self.st[b]; t = s.kv[:s.pos].tolist()
        assert int(s.conv) == s.pos and int(s.S) == state_hash(t), f'slot {b}: state does not belong to its tokens'
        assert ids is None or t[:len(ids)] == list(ids), f'slot {b} holds other tokens than the server thinks'
        for p in range(max(0, s.pos - self.WIN), s.pos): assert int(s.ring[p % self.WIN]) == t[p], f'slot {b}: ring row {p}'

    def to_ring(self, s, R):
        out = torch.zeros(R, dtype=torch.int64)
        p = torch.arange(max(0, s.pos - min(R, self.WIN)), s.pos)
        out[p % R] = s.ring[p % self.WIN]
        return out

    def _from_ring(self, s, ring):
        p = torch.arange(max(0, s.pos - self.WIN), s.pos)
        s.ring[p % self.WIN] = ring[p % len(ring)]

    def _put(self, s, t):
        s.kv[s.pos] = t; s.ring[s.pos % self.WIN] = t
        s.S[0] = (int(s.S) * 1000003 + t * 7919 + s.pos) % M
        s.pos += 1; s.conv[0] = s.pos

    def prefill(self, b, ids, pf, p0=0, log=None, tick=None):
        s = self.st[b]
        assert not self.busy, 'two pieces at once'
        if p0 == 0: self._clear(s); s.used = True
        assert s.used, f'slot {b} is not open'
        assert p0 == s.pos, f'slot {b} holds {s.pos} tokens, asked to read position {p0}'
        assert self.e.kv_chunks == 0, 'the single engine still holds a conversation'
        self._grow(s, p0 + len(ids))
        if self.poison_read in ids: raise RuntimeError('poisoned prompt')
        self.reads.append((b, p0, len(ids))); self.e.arena.fill_(249)
        a, c = self.e.read_cost or (0, self.e.delay / 10)
        if tick:
            for o in self.st:                                     # as the real one: a writer near the end of its chunk gets the next one first
                if o is not s and o.used and len(o.kv) - o.pos < 256:
                    try: self._grow(o, o.pos + 256)
                    except PoolFull: pass
            self.busy = True
            try:
                for l in range(self.LAYERS):
                    time.sleep((a + c * len(ids)) / self.LAYERS)
                    if tick and l + 1 < self.LAYERS and tick(l) is False: tick = None
            finally: self.busy = False
        elif a or c: time.sleep(a + c * len(ids))
        for t in ids: self._put(s, t)
        self.e.steps += len(ids)
        self.e.next_logits(s.kv[:s.pos], self.LOG[b])
        if log: log(f'prefill {len(ids)}/{len(ids)} tokens (0s)')
        return self.LOG[b]

    def step(self, toks):
        act = [b for b, t in enumerate(toks) if t is not None]
        assert self.open and len(toks) == self.B and act and all(self.st[b].used for b in act), 'step into a slot that is not open'
        need = sum(self.st[b].pos == len(self.st[b].kv) for b in act)
        if need > self.free(): raise PoolFull('context pool full')
        if self.poison is not None and self.poison in toks: raise RuntimeError('poisoned pass')
        if self.e.delay: time.sleep(self.e.delay)
        for b in act:
            s = self.st[b]
            self._grow(s, s.pos + 1); self._put(s, toks[b]); self.e.next_logits(s.kv[:s.pos], self.LOG[b])
        self.e.steps += len(act); FakeMultiQ.passes += 1; FakeMultiQ.tokens += len(act); self.e.slots_used = max(self.e.slots_used, len(act))
        return self.LOG, [int(self.LOG[b].argmax()) if b in act else None for b in range(self.B)]

    def checkpoint(self, b, ids, msg_end=False):
        assert len(ids) == self.st[b].pos
        self.check(b, ids); return _Ck(self, b, ids, msg_end)

    def restore(self, b, ck):
        s = self.st[b]
        assert not self.busy, 'restore in the middle of a piece'
        if getattr(ck, 'home', (0, 0))[:2] == (self, b) and ck.rows() is s: s.cuts.append(ck.n)
        elif ck.kv is None: raise Stale('no rows for this checkpoint')
        else:
            old = s.kv; s.kv = s.kv[:0]
            try: self._grow(s, ck.n)
            except PoolFull: s.kv = old; raise
            kv = s.kv; self._clear(s); s.kv, s.used = kv, True
            s.kv[:ck.n] = ck.kv.view(torch.int32)[:ck.n]
        s.pos = ck.n; s.S.copy_(ck.S); s.conv.copy_(ck.conv); s.ring.fill_(-7); self._from_ring(s, ck.Kr); self.LOG[b].copy_(ck.logits)
        self.check(b, ck.ids)

    def load_from_engine(self, b, n, move=False):
        s, e = self.st[b], self.e
        assert int(e.conv_state) == n, f'the engine holds {int(e.conv_state)} tokens, not {n}'
        kv, ck, S, ring, lg = e.kv()[:n].clone(), e.kv_chunks, e.S.clone(), e.Kr.clone(), e.logits.clone()
        self._clear(s); s.used = True
        if move: e.reset(); e.arena.fill_(249)
        self._grow(s, n)
        s.kv[:n] = kv; s.pos = n; s.conv[0] = n; s.S.copy_(S); self._from_ring(s, ring); self.LOG[b].copy_(lg)
        self.check(b)

    def store_to_engine(self, b, move=False):
        s, e = self.st[b], self.e
        self.check(b)
        t, S, n, ring = s.kv[:s.pos].clone(), s.S.clone(), s.pos, self.to_ring(s, e.RING)
        if move: self._clear(s)
        e.reset(); e.ensure_kv(n); e.kv()[:n] = t; e.S.copy_(S); e.conv_state[0] = n; e.Kr.copy_(ring); e.logits.copy_(self.LOG[b])

    def reset(self, b): self._clear(self.st[b]); self.LOG[b].zero_()

    def close(self): self.open = False; self.LOG = None; self.st = []


class FakeVision:
    """grid from the image size: (h // 100) x (w // 100) tokens"""
    calls = 0

    def encode(self, img):
        FakeVision.calls += 1
        gh, gw = max(1, img.size[1] // 100), max(1, img.size[0] // 100)
        return torch.zeros(gh * gw, 2048), (gh, gw)
