"""Builds the weights of the engine from two public MIT-licensed files on Hugging Face. Only the parts that are needed are downloaded
(about 19 of 39 GB), each layer is repacked right away, checked against engine/weights.json and never loaded again after an abort.

  python fetch_weights.py DIR          writes DIR\\experts_q.bin + .json (3-bit experts), DIR\\model (everything else), DIR\\mtp_q4.pt (predictor)
"""
import hashlib, json, os, struct, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ENGINE = os.path.join(HERE, 'engine'); sys.path.insert(0, ENGINE)
import numpy as np
from gguf_index import index
from pack_q import BS, GT, NE, NL, NW, PARTS, pack_part, part_offsets

SPEC = os.path.join(ENGINE, 'weights.json')               # repositories, pinned revisions, checksums
HUB = os.environ.get('ORNITH_MIRROR', 'https://huggingface.co').rstrip('/')
SMALL = ('config.json', 'generation_config.json', 'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json', 'preprocessor_config.json',
         'processor_config.json', 'video_preprocessor_config.json', 'README.md')
PIECE, LINES = 16 << 20, 12
got = [0, time.time()]                                    # bytes, start: for the progress line


def say(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def request(url, a=None, b=None):
    h = {'User-Agent': 'ornith-installer'}
    if a is not None: h['Range'] = f'bytes={a}-{b - 1}'
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30)


class Remote:
    """one file of a repository, read in pieces over several connections"""

    def __init__(self, repo, rev, name): self.url = f'{HUB}/{repo}/resolve/{rev}/{name}'

    def piece(self, a, b, out):
        for tr in range(12):
            try:
                with request(self.url, a, b) as r:
                    if r.status != 206: raise OSError(f'the server ignored the range (status {r.status})')
                    o = 0
                    while o < b - a:
                        n = r.readinto(out[o:])
                        if not n: raise EOFError('connection closed')
                        o += n; got[0] += n
                return
            except Exception as ex:
                if tr == 11: raise SystemExit(f'ERROR: download failed ({ex}). Run the installer again, it goes on where it stopped.')
                time.sleep(min(30, 1 + 2 * tr))

    def read(self, a, b, pool):
        buf = np.empty(b - a, np.uint8); m = memoryview(buf)
        list(pool.map(lambda s: self.piece(s, min(b, s + PIECE), m[s - a:min(b, s + PIECE) - a]), range(a, b, PIECE)))
        return buf


def progress(what, k, n, total):
    v = got[0] / max(.1, time.time() - got[1]); left = (total * 1e9 - got[0]) / max(1, v) / 60
    say(f'{what} {k}/{n}, {got[0] / 1e9:.1f} GB loaded, {v / 1e6:.0f} MB/s' + (f', about {left:.0f} min left' if left > 1 else ''))


def experts(d, S, pool, learn):
    out, state = os.path.join(d, 'experts_q.bin'), os.path.join(d, 'experts_q.progress')
    if os.path.isfile(out) and os.path.isfile(out[:-4] + '.json'): say('experts: already there'); return
    r = Remote(S['experts']['repo'], S['experts']['rev'], S['experts']['file']); _, T = index(bytes(r.read(0, 32 << 20, pool)))
    ty = [[GT[T[f'blk.{l}.ffn_{nm}_exps.weight'][0]] for nm, _, _ in PARTS] for l in range(NL)]
    blob = [sum(part_offsets(t)['size'] for t in a) for a in ty]; lo = [int(v) * NE for v in np.cumsum([0] + blob)]
    J = dict(types=ty, blob=blob, layer_off=lo[:-1], size=lo[-1]); tmp = out + '.part'
    done = set(json.load(open(state))) if os.path.isfile(state) and os.path.isfile(tmp) else set()
    if not os.path.isfile(tmp) or os.path.getsize(tmp) != J['size']:
        done = set()
        with open(tmp, 'wb') as f: f.truncate(J['size'])
    work = ThreadPoolExecutor(max(2, min(8, os.cpu_count() or 4)))
    for l in range(NL):
        if l in done: continue
        L = np.empty((NE, blob[l]), np.uint8); o = 0
        for p, (nm, N, K) in enumerate(PARTS):
            t = ty[l][p]; n = NW // 256 * BS[t]; sz = part_offsets(t)['size']; off = T[f'blk.{l}.ffn_{nm}_exps.weight'][2]
            raw = r.read(off, off + n * NE, pool).reshape(NE, n)
            list(work.map(lambda e: pack_part(raw[e], t, N, L[e, o:o + sz]), range(NE))); o += sz
        h = hashlib.sha256(L).hexdigest()
        if learn is not None: learn.setdefault('layers', {})[str(l)] = h
        elif h != S['experts']['layers'][l]: raise SystemExit(f'ERROR: layer {l} has the wrong checksum. Run the installer again.')
        with open(tmp, 'r+b') as f: f.seek(lo[l]); f.write(L)
        done.add(l); json.dump(sorted(done), open(state, 'w')); progress('experts: layer', len(done), NL, S['gb'])
    with open(out[:-4] + '.json', 'w') as f: json.dump(J, f)
    os.replace(tmp, out); os.remove(state)


def rest(d, S, pool, learn):
    """every tensor that is not a routed expert of the 40 layers, as smaller safetensors files with the same content"""
    M = S['model']; dst = os.path.join(d, 'model'); os.makedirs(dst, exist_ok=True)
    for f in SMALL:
        p = os.path.join(dst, f)
        if not os.path.isfile(p):
            with request(f'{HUB}/{M["repo"]}/resolve/{M["rev"]}/{f}') as r, open(p + '.tmp', 'wb') as w: w.write(r.read())
            os.replace(p + '.tmp', p)
    for i, name in enumerate(M['files']):
        p = os.path.join(dst, f'nonexpert-{i + 1}.safetensors')
        if os.path.isfile(p): say(f'model: part {i + 1} already there'); continue
        r = Remote(M['repo'], M['rev'], name); n = struct.unpack('<Q', bytes(r.read(0, 8, pool)))[0]; H = json.loads(bytes(r.read(8, 8 + n, pool)))
        keep = sorted(((k, v) for k, v in H.items() if k != '__metadata__' and not (k.startswith('model.language_model.layers.') and '.mlp.experts.' in k)), key=lambda x: x[1]['data_offsets'])
        head, runs, o = {'__metadata__': {'format': 'pt'}}, [], 0
        for k, v in keep:
            a, b = v['data_offsets']; head[k] = {'dtype': v['dtype'], 'shape': v['shape'], 'data_offsets': [o, o + b - a]}; o += b - a
            if runs and runs[-1][1] == a: runs[-1][1] = b
            else: runs.append([a, b])
        hj = json.dumps(head, separators=(',', ':')).encode(); hj += b' ' * (-len(hj) % 8); sha = hashlib.sha256(hj)
        with open(p + '.tmp', 'wb') as w:
            w.write(struct.pack('<Q', len(hj)) + hj); near, base = [], 8 + n
            for a, b in runs:                              # small gaps are read along: far fewer requests
                if near and a - near[-1][1] < 1 << 20 and b - near[-1][0] < 512 << 20: near[-1][1] = b; near[-1][2].append((a, b))
                else: near.append([a, b, [(a, b)]])
            for a, b, parts in near:
                buf = r.read(base + a, base + b, pool)
                for x, y in parts: w.write(buf[x - a:y - a]); sha.update(buf[x - a:y - a])
        if learn is not None: learn.setdefault('files', {})[str(i)] = sha.hexdigest()
        elif sha.hexdigest() != M['sha256'][i]: raise SystemExit(f'ERROR: {name} has the wrong checksum. Run the installer again.')
        os.replace(p + '.tmp', p); progress('model: part', i + 1, len(M['files']), S['gb'])


def predictor(d):
    p = os.path.join(d, 'mtp_q4.pt')
    if os.path.isfile(p): say('predictor: already there'); return
    say('building the predictor (on the graphics card, about a minute)')
    subprocess.run([sys.executable, os.path.join(ENGINE, 'mtp_layer.py'), 'pack', '4'], check=True, cwd=ENGINE,
                   env=dict(os.environ, ORNITH_MODEL=os.path.join(d, 'model'), ORNITH_MTP=p + '.tmp'))
    os.replace(p + '.tmp', p)


def main(d, learn=None, gpu=True):
    S = json.load(open(SPEC)); os.makedirs(d, exist_ok=True)
    with ThreadPoolExecutor(LINES) as pool: experts(d, S, pool, learn); rest(d, S, pool, learn)
    if gpu: predictor(d)
    say('weights are complete')


if __name__ == '__main__':
    if len(sys.argv) != 2: raise SystemExit(__doc__)
    main(os.path.abspath(sys.argv[1]))
