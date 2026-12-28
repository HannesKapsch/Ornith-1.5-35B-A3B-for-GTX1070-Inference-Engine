"""Several conversations at once (one token each per pass, engine/multi_q3.py) for ornith_serve.py.

ornith_serve.Server._generate is a generator: it yields what the engine has to do next (a token to step, or a piece of the
prompt to read) and never touches the engine's step itself. So the same code runs a conversation alone in the single engine
or in one slot of MultiQ, and a conversation can change places between two tokens. Scheduler drives them (GPU thread):

  single  one request, the engine as always. A second request that fits opens MultiQ (after JOIN_S)
  multi   up to --agents slots. Reading a prompt goes in pieces with token steps of the others in between (--takt, see Pace). Back to single when at most one is left for --agents-hold seconds, or when a request needs it

Waiting requests are strictly first come, first served: one that does not fit (images, context, another quality, no slot)
holds back later ones until it can run, so none can starve. When the shared context pool runs full, the youngest
conversation is paused (exact copy in RAM) and goes on later. Finished conversations stay in their slot as cache."""
import collections, queue, re, time, traceback

JOIN_S = 0.5            # a request waits this long before the engine is switched for it (the running answer may just end)
READ_CHUNK = 4096       # largest piece of a prompt; takt fixed: always this
READ_SHARE = 0.5        # takt fixed: after a piece that took t seconds the others generate for READ_SHARE * t (else --read-share)
MIN_PIECE = 1024        # default of --read-min: with a short context smaller pieces cost nearly as much time as this one (200-600 tokens: 0.9-1.6 s)
LAYER_PIECE = 2048      # takt layers: piece while others generate (90 % of the speed of 4096, half the wait for a new request)
PASS_S = 0.04           # seconds per token of an answer, for the automatic share
SHARES = (0.25, 3.0)    # its limits: nobody stands still
TAKTS = ('cap', 'fixed', 'layers')
RESERVE = 4096          # context a conversation must have left to be let in (or come back)
LIVE_CKPTS = 2          # checkpoints per slot (~115 MB RAM each)
NEEDS = ('room', 'prefill', 'step', 'checkpoint', 'restore', 'load_from_engine', 'store_to_engine', 'reset', 'close')


class Split(Exception):
    """raised in the prefill's progress callback: stop here, n tokens are in the engine"""


def in_ram(ck):
    """does ck carry its KV rows? (a slot checkpoint copies them as soon as .kv is looked at)"""
    return (ck._kv if hasattr(ck, '_kv') else ck.kv) is not None


def drop_kv(ck):
    if hasattr(ck, '_kv'): ck._kv = None
    else: ck.kv = None


class Pace:
    """how long a piece takes, and how long the next one may be. Start values: engine_v3, 4096-token context 1530;
    corrected by what the pieces really take, separately for small (only the needed experts are fetched) and big ones

      fixed   pieces of 4096, then READ_SHARE of their time for the others (as before)
      cap     nobody generates: 4096. Else the largest piece that takes at most --read-stall seconds, but at least --read-min tokens
      layers  the others get their share between two LAYERS of the piece (engine with TICK, else cap)"""
    N, T = (0, 64, 200, 350, 600, 1024, 1500, 4096), (.24, .45, .89, 1.60, 1.60, 1.79, 2.13, 5.32)
    DEEP = 0.041                                                  # s per 4096 tokens and 1000 tokens of context before them
    SMALL = 384

    def __init__(self): self.k = {True: 1.0, False: 1.0}

    def _base(self, n, p0):
        i = next((i for i in range(1, len(self.N)) if n <= self.N[i]), len(self.N) - 1)
        (a, b), (ta, tb) = self.N[i - 1:i + 1], self.T[i - 1:i + 1]
        return ta + (tb - ta) * (n - a) / (b - a) + self.DEEP * n / 4096 * max(0, p0 - 1500) / 1000

    def guess(self, n, p0): return self._base(n, p0) * self.k[n <= self.SMALL]

    def learn(self, n, p0, t):
        if n < 64: return                                         # stepped, or too short to say anything
        k = self.k[n <= self.SMALL]
        r = min(2.0, max(0.5, t / self._base(n, p0) / k))         # one odd piece (kernels being compiled) must not decide
        self.k[n <= self.SMALL] = min(20.0, max(1e-3, k * r ** 0.4))

    def piece(self, rem, p0, stall=None, least=MIN_PIECE):
        """tokens to read next of rem; stall: seconds it may take (None: no limit)"""
        n = READ_CHUNK if stall is None else max([c for c in (384, 512, 768, 1024, 1536, 2048, 3072, READ_CHUNK) if c > least and self.guess(c, p0) <= stall], default=least)
        return self.cut(rem, p0, n)

    def cut(self, rem, p0, n):
        """n, but no small rest: it would cost a pass of its own"""
        if rem <= n: return rem
        if rem >= 2 * n: return n
        h = -(-rem // 2)
        return rem if rem <= READ_CHUNK and self.guess(h, p0) > 0.75 * self.guess(rem, p0) else h


class View:
    """a place that holds one conversation: tokens in it (cache keys), its checkpoints, the request it works on"""
    slot = None

    def __init__(self, e=None):
        self.e, self.ctx, self.live, self.conv, self.used = e, [], [], None, 0.0


class Slot(View):
    """one slot of MultiQ; stands in for the engine (reset, logits; everything else is the engine's)"""

    def __init__(self, m, b, eng):
        super().__init__(self)
        self.m, self.slot, self.eng = m, b, eng

    def __getattr__(self, name): return getattr(self.__dict__['eng'], name)

    @property
    def logits(self): return self.m.LOG[self.slot]

    def reset(self): self.m.reset(self.slot)

    def room(self): return self.m.room(self.slot)


class Conv:
    """one request: its generator, what it wants next (op), where it runs"""

    def __init__(self, srv, req, emit, cancel, out):
        self.req, self.cancel, self.out, self.t0 = req, cancel, out, time.time()
        self.gen = srv._generate(req, emit, cancel)
        self.op, self.view, self.langs, self.t_read = None, None, {}, 0.0
        self.turn = None                                          # prompt tokens read, for a fair turn among several readers
        self.saved = None                                         # paused: (checkpoint with KV or None, ctx, live)

    def tokens(self): return max(len(self.req['ids']), len(self.saved[1] if self.saved else self.view.ctx if self.view else ()))


class Scheduler:
    def __init__(self, srv, mod):
        self.s, self.mod = srv, mod                               # mod: ornith_serve's globals (it may run as __main__)
        self.wait = collections.deque()                           # Conv, or (fn, args, out)
        self.limit = None                                         # tokens the pool really got, once it was open
        self.settings = []                                        # configure jobs: run between two tokens
        self.pace, self.inside, self.dirty, self.sick = Pace(), False, [], None      # inside: a piece is being read, the pool must not change
        self.last = {}                                            # the last piece, for the status
        self.answer = 400.0                                       # tokens of a typical answer (running mean), for the automatic share
        self.m, self.slots, self.cls, self.retry, self.read_at, self.alone, self.switches = None, [], None, 0.0, 0.0, False, 0

    def set_engine(self, cls):
        """cls: the MultiQ class, or None"""
        miss = [n for n in NEEDS if not hasattr(cls, n)] if cls else ['no multi engine']
        self.cls = None if miss else cls
        if miss: self.mod['log'](f'one request at a time ({", ".join(miss)})')

    def views(self): return [self.s.main] + self.slots

    def active(self): return [v.conv for v in self.views() if v.conv]

    # ---------------------------------------------------------------- jobs
    def _sort(self, job):
        fn, args, out = job
        s = self.s
        if fn == s.generate: self.wait.append(Conv(s, *args, out)); return
        if fn == s.configure and (self.m or self.active()) and 'ram_gb' not in args[0]: self.settings.append(job); return
        if fn == s.shutdown and args and args[0]:                 # window closed: no time to finish the answers
            for c in self.active() + [w for w in self.wait if isinstance(w, Conv)]: c.cancel.set()
        self.wait.append(job)

    def drain(self):
        while True:
            try: self._sort(self.s.jobs.get_nowait())
            except queue.Empty: return

    def next(self, timeout):
        """the next thing for the worker; queue.Empty after timeout"""
        if not self.wait: self._sort(self.s.jobs.get(timeout=timeout))
        return self.wait.popleft()

    def run_job(self, job):
        fn, args, out = job
        try:
            res = ('ok', fn(*args))
        except BaseException as ex:
            if not isinstance(ex, self.mod['BadRequest']): traceback.print_exc()
            res = ('err', ex)
        out.put(res)

    def _between(self):
        self.drain()
        while self.settings: self.run_job(self.settings.pop(0))

    # ---------------------------------------------------------------- one conversation
    def _end(self, c, res):
        """every request gets exactly one answer"""
        if c.view: c.view.conv, c.view.used, c.view = None, time.time(), None
        c.saved = None
        if not self.active(): self.mod['STATUS'].update(state='ready', what='', done=0, total=0)
        c.out.put(res)

    def _fail(self, c, ex):
        c.gen.close()
        if not isinstance(ex, self.mod['BadRequest']): traceback.print_exception(type(ex), ex, ex.__traceback__)
        if c.view and not isinstance(ex, self.mod['Cancelled']):  # engine and context may disagree now: start clean
            if self.inside: self.dirty.append(c.view)             # its memory is given back when the piece is done
            else: self._fresh(c.view)
        self._end(c, ('err', ex))

    def _fresh(self, v):
        self.s.cur = v
        try: self.s._prepare_fresh()
        except Exception: traceback.print_exc()

    def _advance(self, c, val=None):
        """run the request's own code up to the next thing the engine has to do; False: it is finished"""
        self.s.cur = c.view
        try:
            c.op = c.gen.send(val); return True
        except StopIteration as r:
            if isinstance(r.value, dict) and r.value.get('completion_tokens'): self.answer += 0.2 * (r.value['completion_tokens'] - self.answer)
            self._end(c, ('ok', r.value))
        except BaseException as ex: self._fail(c, ex)
        return False

    def _progress(self, p0, stop=None):
        def cb(msg):
            m = re.match(r'prefill (\d+)/(\d+)', msg)
            if not m: return
            k, n = int(m.group(1)), int(m.group(2))
            self.mod['STATUS'].update(what='reading prompt', done=p0 + k, total=p0 + n)
            if k < n and stop and stop(): raise Split(k)
        return cb

    def _drop_cancelled(self, c):
        """a request whose client left before it started"""
        if not c.cancel.is_set() or (c.op is not None and not c.saved): return False
        if c.saved and c.saved[2]: self.s._park(c.saved[2][-1])
        self._fail(c, self.mod['Cancelled']('cancelled')); return True

    # ---------------------------------------------------------------- single engine
    def run(self, c):
        """serve c and everything that joins it"""
        try:
            while c: c = self._many() if self._single(c) else None
        except BaseException as ex:                               # a bug or a broken engine: everyone gets an answer, the server lives on
            for c in self.active(): self._fail(c, ex)
            if self.m: self._close(self.m)
            self.s.cur = self.s.main
            self.s._prepare_fresh()

    def _single(self, c):
        """c in the single engine until it is finished; True: it moved to a slot"""
        s = self.s
        if self._drop_cancelled(c): return False
        s.cur = c.view = s.main; s.main.conv = c
        try:
            if c.saved: self._resume(c)
        except Exception as ex: self._fail(c, ex); return False
        alive = c.op is not None or self._advance(c)
        while alive:
            if s.a.agents > 1:
                self._between()
                if self._join() and self._open(c): return True
                if c.view is None: return False                   # failed while moving
            try:
                if isinstance(c.op, tuple): val = self._read(c, *c.op)
                else: s.e.step(c.op, len(s.ctx)); s.ctx.append(c.op); val = None
            except BaseException as ex: self._fail(c, ex); return False
            alive = self._advance(c, val)
        return False

    def _read(self, c, ids, p0, emb):
        """the whole piece, unless someone else can start meanwhile or the client left; returns the tokens read"""
        def stop():
            if emb is not None: return False
            if self.s.a.agents > 1: self.drain()
            return c.cancel.is_set() or self._join()
        try: self.s.pf.run(ids, p0=p0, log=self._progress(p0, stop), **({'emb': emb} if emb is not None else {}))
        except Split as sp: return sp.args[0]
        return len(ids)

    # ---------------------------------------------------------------- who may run together
    def _join(self):
        """is it worth opening the slots for the first waiting request?"""
        if self.s.a.agents < 2 or not self.cls or not self.wait or time.time() < self.retry: return False
        h = self.wait[0]
        return isinstance(h, Conv) and not h.cancel.is_set() and time.time() - h.t0 >= JOIN_S and self._fits(h)

    def pool(self): return min(self.s.a.agents_ctx or self.s.a.ctx, self.limit or 1 << 30)

    def _fits(self, h):
        s, act, CK = self.s, self.active(), self.s.eng.CK
        if len(act) >= s.a.agents or (self.m and len(act) >= len(self.slots)): return False
        if any(c.req['images'] for c in act + [h]): return False
        own = h.req['ornith'].get('quality')                      # the engine has one quality for all slots
        own = self.mod['QUALITY_ALIAS'].get(own, own)
        if (own or s.a.quality) != s.quality and (own or any(c.req['ornith'].get('quality') for c in act)): return False
        return sum(-(-(c.tokens() + RESERVE) // CK) for c in act + [h]) <= self.pool() // CK

    def _held(self, h):
        """another conversation is reading the system prompt h starts with: wait for its checkpoint instead of reading it twice"""
        for c in self.active():
            n = c.req['sys_len']
            if n >= 1024 and len(c.view.ctx) < n and h.req['keys'][:n] == c.req['keys'][:n]: return self.s.a.cache
        return False

    # ---------------------------------------------------------------- single <-> multi
    def _open(self, c):
        """c goes on in slot 0; False: it stays where it is"""
        s, t = self.s, time.time()
        try:
            s._save_hot()
            m = self.cls(s.eng, s.a.agents, ctx=self.pool(), log=self.mod['log'])
        except Exception as ex:
            self.mod['log'](f'cannot run requests in parallel now: {type(ex).__name__}: {ex}'); self.retry = time.time() + 60; return False
        try:
            keep = s._park_target() if s.live else None
            if keep: keep.add_kv(s.eng)                           # its rows would be lost with the single engine's cache
            live = [k for k in s.live if in_ram(k)]
            if s.ctx: m.load_from_engine(0, len(s.ctx), move=True)
        except Exception as ex:
            self._close(m); self._fail(c, ex); return False
        self.m, self.limit, self.slots = m, m.ctx, [Slot(m, b, s.eng) for b in range(s.a.agents)]
        v, s.main.conv = self.slots[0], None
        v.ctx, v.live, v.conv, c.view = s.main.ctx, live[-LIVE_CKPTS:], c, v
        s.main.ctx, s.main.live = [], []
        s.cur = v; s._load_hot(); self.switches += 1; self.alone = False
        self.mod['log'](f'parallel: up to {len(self.slots)} conversations (switched in {time.time() - t:.1f}s)')
        return True

    def _close(self, m):
        for fn in (m.close, self.s.eng.reset):
            try: fn()
            except Exception: traceback.print_exc()
        self.m, self.slots, self.s.cur = None, [], self.s.main

    def _leave(self, c=None):
        """back to the single engine with c (or the conversation used last); the others are parked"""
        s, m, t = self.s, self.m, time.time()
        keep = c.view if c else max((v for v in self.slots if v.live), key=lambda v: v.used, default=None)
        for v in sorted((v for v in self.slots if v is not keep), key=lambda v: v.used): self._empty(v)
        try:
            if keep and keep.ctx:
                lg = keep.logits.clone()
                m.store_to_engine(keep.slot, move=True)
                s.eng.logits.copy_(lg)
                s.main.ctx, s.main.live = keep.ctx, [self.mod['Ckpt'].of(k) for k in keep.live]
            m.close()
        except Exception as ex:
            self._close(m); s.main.ctx, s.main.live = [], []
            if c: self._fail(c, ex)
            else: traceback.print_exc()
            return None
        self.m, self.slots, s.cur = None, [], s.main
        if c: c.view, s.main.conv = s.main, c
        s._load_hot(); self.switches += 1
        self.mod['log'](f'one conversation again (switched in {time.time() - t:.1f}s)')
        return c

    # ---------------------------------------------------------------- slots
    def _empty(self, v):
        """free slot v; its conversation is parked"""
        s, cur = self.s, self.s.cur
        s.cur = v
        try:
            if v.live: s._park_live()
        except Exception: traceback.print_exc()
        s._prepare_fresh(); s.cur = cur

    def _pause(self, c):
        """c leaves its slot unfinished: exact copy in RAM, first in the queue by its age"""
        v = c.view
        ck, live = None, []
        if v.ctx:
            ck = self.m.checkpoint(v.slot, v.ctx); ck.add_kv()
            for k in v.live:
                k = self.mod['Ckpt'].of(k)
                if k.kv is None: k.kv = ck.kv[:-(-k.n // self.s.eng.CK) * self.s.eng.CSB]     # the same rows, no second copy
                live.append(k)
        c.saved, c.view, v.conv, v.ctx, v.live = (ck, v.ctx, live), None, None, [], []
        self.m.reset(v.slot)
        i = next((i for i, w in enumerate(self.wait) if isinstance(w, Conv) and w.t0 > c.t0), len(self.wait))
        self.wait.insert(i, c)
        self.mod['log'](f'[{c.req.get("rid", "-")}] paused at {len(c.saved[1])} tokens: the shared context is full')

    def _resume(self, c):
        """bring a paused conversation into c.view"""
        s = self.s
        s.cur = c.view
        if s.live: s._park_live()
        ck, ctx, live = c.saved
        s._prepare_fresh()
        if ck: s._restore(ck, True)
        s.ctx, s.live, c.saved = ctx, live, None

    def _squeeze(self):
        """get context back: an idle conversation goes to RAM, else the youngest running one is paused; False: only one is left"""
        idle = min((v for v in self.slots if not v.conv and v.ctx), key=lambda v: v.used, default=None)
        if idle: self._empty(idle); return True
        act = self.active()
        if len(act) < 2: self.alone = True; return False
        self._pause(max(act, key=lambda c: c.t0)); return True

    def _need(self, c, n):
        """make room for n more tokens of c; False: c cannot go on in its slot now"""
        while c.view and c.view.room() < n:
            if not self._squeeze(): return False
        return c.view is not None

    def _pick(self, h):
        """the slot for h: the one that holds its conversation, else an empty one, else the one unused for longest"""
        s, ids = self.s, h.req['keys']
        hit = lambda k: k.n <= len(ids) and ids[:k.n] == k.ids
        idle = [v for v in self.slots if not v.conv]
        if not h.saved:
            v = max((v for v in idle if v.live and hit(v.live[-1])), key=lambda v: v.live[-1].n, default=None)
            if v: return v
        v = min(idle, key=lambda v: (bool(v.ctx), v.used))
        if v.ctx: self._empty(v)
        if not h.saved and s.a.cache:                             # a prefix only another slot holds (a branch of its conversation)
            known = max([s._parked_for(ids)[1]] + [d['n'] for d in s.snaps.values() if ids[:d['n']] == d['ids']], default=0)
            w, k = max(((w, k) for w in self.slots for k in w.live if hit(k)), key=lambda x: x[1].n, default=(None, None))
            if k and k.n > known: s.cur = w; s._park(k)
        return v

    def _admit(self):
        while self.wait and isinstance(self.wait[0], Conv):
            h = self.wait[0]
            if h.cancel.is_set(): self.wait.popleft(); self._drop_cancelled(h); continue
            if not self._fits(h) or self._held(h): return
            self.wait.popleft()
            try:
                v = self._pick(h)
                h.view, v.conv = v, h
                while v.room() < h.tokens() - len(v.ctx) + 1:     # idle conversations make room, running ones do not
                    w = min((w for w in self.slots if not w.conv and w.ctx), key=lambda w: w.used, default=None)
                    if not w: break
                    self._empty(w)
                if v.room() < h.tokens() - len(v.ctx) + 1 and len(self.active()) > 1:
                    h.view = v.conv = None; self.wait.appendleft(h); return      # less room than _fits thought
                if h.saved: self._resume(h)
            except Exception as ex: self._fail(h, ex); continue
            if h.op is None: self._advance(h)

    # ---------------------------------------------------------------- multi: all slots
    def _many(self):
        """run the slots; returns the conversation that goes on alone in the single engine, or None"""
        s, hold, busy = self.s, self.s.a.agents_hold, time.time()
        while self.m:
            self._between(); self._admit()
            act, now = self.active(), time.time()
            if len(act) > 1: busy = now
            if not act:
                if self.wait:
                    if not isinstance(self.wait[0], Conv) and self.wait[0][0] == s.shutdown: self.run_job(self.wait.popleft()); continue
                    return self._leave()
                try: self._sort(s.jobs.get(timeout=max(0.01, busy + hold - now)))
                except queue.Empty: return self._leave()
                continue
            if self.alone or (len(act) == 1 and now - busy > hold and not (self.wait and isinstance(self.wait[0], Conv) and self._fits(self.wait[0]))):
                if len(act) == 1: return self._leave(act[0])
                self.alone = False
            read = [c for c in act if isinstance(c.op, tuple)]
            if read and (len(read) == len(act) or now >= self.read_at):
                c = self._turn(read)
                wait = self._chunk(c, len(read) < len(act))
                c.t_read = time.time(); self.read_at = c.t_read + wait
            step = [c for c in act if c.view and not isinstance(c.op, tuple)]
            if step: self._step(step)
        return None

    def _turn(self, read):
        """whose prompt is read next: the one with the fewest tokens so far; a new one starts level with the others"""
        if self.s.a.takt == 'fixed': return min(read, key=lambda c: c.t_read)
        base = min((c.turn for c in read if c.turn is not None), default=0)
        for c in read:
            if c.turn is None: c.turn = base
        return min(read, key=lambda c: (c.turn, len(c.op[0])))

    def _balance(self):
        """automatic share: seconds the others generate per second of reading, so that both queues run empty at about the same time.
        Many or long prompts: reading comes first; a few new tokens next to long answers: writing stays in front. The side with more
        conversations counts more, because more of them are held up"""
        act = self.active()
        if len(act) < 3: return READ_SHARE                        # one reads, one writes: measured, reading first is not slower (load_bench 27.12.)
        rs = [c for c in act if isinstance(c.op, tuple)]
        read = sum(self.pace.guess(len(c.op[0]), c.op[1]) for c in rs)
        write = sum(max(50.0, self.answer - max(0, len(c.view.ctx) - len(c.req['ids']))) for c in act if c.view and not isinstance(c.op, tuple)) * PASS_S
        return min(SHARES[1], max(SHARES[0], write / max(read, .1) * (len(act) - len(rs)) / max(1, len(rs))))

    def _chunk(self, c, others):
        """read the next piece of c; returns the seconds the others may generate before the next one"""
        a, t0 = self.s.a, time.time()
        ids, p0, _ = c.op
        if c.cancel.is_set(): self._fail(c, self.mod['Cancelled']('cancelled')); return 0.0
        takt = a.takt if a.takt != 'layers' or getattr(self.m, 'TICK', False) else 'cap'
        layers = takt == 'layers' and others
        if takt == 'fixed': n = min(len(ids), READ_CHUNK)
        elif layers: n = self.pace.cut(len(ids), p0, LAYER_PIECE)
        else: n = self.pace.piece(len(ids), p0, a.read_stall if others else None, a.read_min)
        share = a.read_share or self._balance()
        if not self._need(c, n): return 0.0
        tick, book = self._ticker(c, share) if layers else (None, None)
        v, err = c.view, None
        t1, self.inside = time.time(), layers
        try: self.m.prefill(v.slot, ids[:n], self.s.pf, p0=p0, log=self._progress(p0), **({'tick': tick} if layers else {}))
        except Exception as ex: err = ex
        finally: self.inside = False
        t = time.time() - t1 - (book['wrote'] if layers else 0.0)
        for w in self.dirty: self._fresh(w)
        self.dirty = []
        if self.sick:                                             # a pass of the others failed on the way
            ex, self.sick = self.sick, None
            self._broken(ex); return 0.0
        if err:
            if type(err).__name__ == 'PoolFull': self._squeeze()
            else: self._fail(c, err)
            return (time.time() - t0) * share
        self.pace.learn(n, p0, t)
        c.turn = (c.turn or 0) + n
        self.last = {'takt': takt, 'tokens': n, 'share': round(share, 2), 'read_s': round(t, 2), 'others_s': round(book['wrote'], 2) if layers else 0.0}
        self._advance(c, n)
        return max(0.0, book['owed']) if layers else (time.time() - t0) * share

    def _ticker(self, c, share):
        """the engine calls tick(l) between two layers of c's piece (the card is idle then): the others generate until they had their
        share of the time. Only tokens: nothing here may take or give back memory of the pool. tick returns False when nobody is left"""
        book = {'owed': 0.0, 'wrote': 0.0, 't': time.time()}

        def tick(l):
            book['owed'] += (time.time() - book['t']) * share
            while book['owed'] > 0:
                cs = [w for w in self.active() if w is not c and w.op is not None and not isinstance(w.op, tuple) and w.view.ctx and self.m.can_step(w.view.slot)]
                if not cs or self.sick: return False
                t = time.time()
                toks = [None] * len(self.slots)
                for w in cs: toks[w.view.slot] = w.op
                try: self.m.step(toks)
                except BaseException as ex: self.sick = ex; return False
                for w in cs: w.view.ctx.append(w.op)
                for w in cs: self._advance(w)
                self.s.cur = c.view
                t = time.time() - t; book['owed'] -= t; book['wrote'] += t
            book['t'] = time.time()
            return True
        return tick, book

    def _first(self, c):
        try: self.m.prefill(c.view.slot, [c.op], self.s.pf, p0=0)
        except Exception as ex:
            if type(ex).__name__ == 'PoolFull': self._squeeze()
            else: self._fail(c, ex)
            return
        c.view.ctx.append(c.op); self._advance(c)

    def _step(self, cs):
        for c in cs: self._need(c, 1)
        for c in cs:                                              # step() does not open an empty slot, prefill() at 0 does
            if c.view and not c.view.ctx: self._first(c)
        cs = [c for c in cs if c.view and not isinstance(c.op, tuple) and c.view.ctx and c.view.room() > 0]
        if not cs: return
        toks = [None] * len(self.slots)
        for c in cs: toks[c.view.slot] = c.op
        self.mod['STATUS'].update(state='busy', **({'what': f'generating ({len(cs)} at once)', 'done': 0, 'total': 0} if len(cs) == len(self.active()) else {}))
        try: self.m.step(toks)
        except BaseException as ex:
            if type(ex).__name__ == 'PoolFull': self._squeeze(); return      # several slots needed the last piece
            self._broken(ex); return
        for c in cs: c.view.ctx.append(c.op)
        for c in cs: self._advance(c)

    def _broken(self, ex):
        """a pass failed: nobody knows which state is still right, all running ones end here"""
        for v in self.slots:
            if not v.conv: self._empty(v)
        for c in self.active(): self._fail(c, ex)
        self._close(self.m)
