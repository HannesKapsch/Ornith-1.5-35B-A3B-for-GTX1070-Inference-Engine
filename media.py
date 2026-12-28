"""Video and audio attachments for ornith-serve. The model reads text and images only, so
  video -> a few small frames, each after its time, plus the transcript of the sound track
  audio -> the transcript with times
Everything runs on this PC and on the CPU: ffmpeg/ffprobe decode, a speech recognizer (below) writes the transcript.

Speech recognizer (--asr): 'auto' = the first Python on this PC that has the faster-whisper package; a python.exe = that one;
any other program = called as  PROGRAM file.wav MODEL SECONDS , must print {"lang": "de", "seg": [[start, end, "text"], ...]};
'off' = none. Nothing is ever downloaded: the Whisper model (--asr-model) must already be in the Hugging Face cache or a folder.

Results are deterministic and cached by content, because clients resend the file with every turn and the prefix cache must match.
This file is also the recognizer process itself (python media.py --asr ...), so its top level imports only the standard library."""
import collections, glob, hashlib, json, math, os, shutil, subprocess, sys, tempfile, threading, time

CFG = {'frames': 12, 'pixels': 640 * 360, 'asr': 'auto', 'model': 'small', 'minutes': 30.0}   # set from the command line
MAX_BYTES = 100 * 2 ** 20
FRAMES_S, DECODE_S = 90, 120                 # time limits in seconds: all frames of a video / reading its sound
MAX_DIM_PIXELS = 40_000_000                  # larger frames (8K is 33 MP) are refused by the decoder
# containers ffmpeg may open. No playlists (hls, concat, dash, sdp ...): those can name other local files or URLs
FORMATS = 'mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,flv,asf,mpeg,mpegts,mpegvideo,h264,hevc,gif,mp3,wav,w64,ogg,flac,aac,aiff,amr,caf,au'
LOCAL = ['-protocol_whitelist', 'file', '-format_whitelist', FORMATS]
LOCK = threading.Lock()                      # one file at a time (CPU)
CACHE = collections.OrderedDict()            # key -> parts
CALLS = collections.Counter()                # started programs, for the tests and the status page


class MediaError(ValueError):
    """the file cannot be used: answered with 400 and the message"""


def clock(t):
    t = round(t * 10)
    return f'{t // 600}:{t % 600 // 10:02d}.{t % 10}'


def _run(cmd, timeout, what, env=None):
    """run a program without a shell and without a window, below normal priority -> stdout bytes"""
    CALLS[what] += 1
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 0
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=max(0.1, timeout), creationflags=flags, env=env)
    except subprocess.TimeoutExpired:         # run() has killed the program and waited for it
        raise MediaError(f'{what} took longer than {timeout:.0f} s')
    except OSError as ex:
        raise MediaError(f'cannot start {what}: {ex.strerror}')
    if r.returncode:
        err = r.stderr.decode('utf-8', 'replace').strip().splitlines()
        raise MediaError(f'{what} failed: {err[-1].split("in.bin: ")[-1][-300:] if err else "exit code " + str(r.returncode)}')
    return r.stdout


def _tool(name):
    p = shutil.which(name)
    if not p: raise MediaError(f'{name} is not installed (or not on PATH): audio and video cannot be read')
    return p


def _probe(path):
    """-> {'dur': seconds, 'video': (w, h) or None, 'audio': bool}"""
    try:
        d = json.loads(_run([_tool('ffprobe'), '-v', 'error', *LOCAL, '-show_entries',
                             'format=duration:stream=codec_type,width,height,duration:stream_disposition=attached_pic', '-of', 'json', path], 30, 'ffprobe'))
    except ValueError as ex:
        raise ex if isinstance(ex, MediaError) else MediaError('ffprobe gave no answer')
    streams = d.get('streams') or []
    vid = next((s for s in streams if s.get('codec_type') == 'video' and not (s.get('disposition') or {}).get('attached_pic')), None)   # not the cover of an mp3
    out = {'video': (vid.get('width') or 0, vid.get('height') or 0) if vid else None, 'audio': any(s.get('codec_type') == 'audio' for s in streams)}
    if not vid and not out['audio']: raise MediaError('no picture and no sound in this file')

    def num(x):
        try: x = float(x)
        except (TypeError, ValueError): return 0.0
        return x if math.isfinite(x) and x > 0 else 0.0
    out['dur'] = num((vid or {}).get('duration')) or num((d.get('format') or {}).get('duration'))
    if not out['dur']:                       # browser recordings carry no duration: walk through the packets
        log = _run([_tool('ffmpeg'), '-nostdin', '-v', 'error', *LOCAL, '-i', path, '-map', '0:v:0' if vid else '0:a:0', '-c', 'copy',
                    '-f', 'null', '-progress', 'pipe:1', '-'], DECODE_S, 'ffmpeg (length)').decode('ascii', 'replace')
        out['dur'] = max([num(l[12:]) / 1e6 for l in log.splitlines() if l.startswith('out_time_us=')] or [0.0])
    return out


def _frames(path, dur):
    """[(time, PNG bytes)]: one frame per second, at least 3, at most CFG['frames'], from the middle of equal pieces"""
    n = max(1, min(CFG['frames'], max(3, math.ceil(dur)))) if dur > 0.1 else 1
    k = f'min(1,sqrt({CFG["pixels"]}/(iw*sar*ih)))'
    vf = f"scale=w='max(2,round(iw*sar*{k}))':h='max(2,round(ih*{k}))',setsar=1"
    out, end = [], time.monotonic() + FRAMES_S
    for i in range(n):
        t = dur * (i + 0.5) / n if n > 1 else 0.0
        left = end - time.monotonic()
        if left <= 0: raise MediaError(f'reading the frames took longer than {FRAMES_S} s')
        png = _run([_tool('ffmpeg'), '-nostdin', '-v', 'error', *LOCAL, '-max_pixels', str(MAX_DIM_PIXELS), '-ss', f'{t:.3f}', '-i', path,
                    '-map', '0:v:0', '-frames:v', '1', '-vf', vf, '-c:v', 'png', '-f', 'image2pipe', 'pipe:1'], left, 'ffmpeg (frame)')
        if png: out.append((t, png))         # empty: the picture ends before the sound does
    if not out: raise MediaError('no frame could be read from this video')
    return out


# ====================================================================================================== speech
def _has_whisper(py):
    root = os.path.dirname(os.path.abspath(py))
    return any(os.path.isdir(os.path.join(d, 'faster_whisper')) for r in (root, os.path.dirname(root))
               for d in [os.path.join(r, 'Lib', 'site-packages'), *glob.glob(os.path.join(glob.escape(r), 'lib', 'python3*', 'site-packages'))])


def recognizer():
    """command of the speech recognizer, or None"""
    a = CFG['asr']
    if a == 'off': return None
    if a != 'auto':
        if not os.path.isfile(a): return None
        return [a, '-I', '-X', 'utf8', os.path.abspath(__file__), '--asr'] if os.path.basename(a).lower().startswith('python') else [a]
    cand = [sys.executable, shutil.which('python') or '', *sorted(glob.glob(os.path.join(glob.escape(os.environ.get('LOCALAPPDATA') or '-'), 'Programs', 'Python', 'Python3*', 'python.exe')), reverse=True)]
    py = next((p for p in cand if p and os.path.isfile(p) and _has_whisper(p)), None)
    return [py, '-I', '-X', 'utf8', os.path.abspath(__file__), '--asr'] if py else None


def _transcript(path, tmp, dur):
    """text of the sound track, one line per piece: [0:00.0 - 0:05.0] words"""
    cmd = recognizer()
    if not cmd: raise MediaError('no speech recognizer: install the Python package faster-whisper with a Whisper model, or set --asr')
    limit = CFG['minutes'] * 60
    wav = os.path.join(tmp, 'sound.wav')
    _run([_tool('ffmpeg'), '-nostdin', '-v', 'error', *LOCAL, '-i', path, '-map', '0:a:0', '-t', f'{limit:.0f}', '-ac', '1', '-ar', '16000',
          '-c:a', 'pcm_s16le', '-f', 'wav', wav], DECODE_S, 'ffmpeg (sound)')
    secs = 60 + min(dur, limit)              # far above the measured time (about 1/6 of the length)
    raw = _run([*cmd, wav, CFG['model'], f'{secs:.0f}'], secs + 5, 'speech recognizer',
               dict(os.environ, CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1')).decode('utf-8', 'replace').strip().splitlines()
    try:
        d = json.loads(raw[-1])
        if d.get('error'): raise MediaError(f'speech recognizer: {d["error"]}')
        seg = [(float(s), float(e), ' '.join(str(t).split())) for s, e, t in d['seg']]
    except (IndexError, KeyError, TypeError, AttributeError, ValueError) as ex:
        raise ex if isinstance(ex, MediaError) else MediaError('speech recognizer: unreadable answer')
    head = f'transcript by speech recognition, language {str(d.get("lang") or "?")[:8]}, may contain mistakes'
    lines, at = [], 0.0
    for s, e, t in [x for x in seg if x[2]] + [(min(dur, limit), 0, '')]:
        if s - at > 5: lines.append(f'[{clock(at)} - {clock(s)}] (no words recognized)')      # silence, music, or speech that was missed
        if t: lines.append(f'[{clock(s)} - {clock(e)}] {t}')
        at = max(at, e)
    if dur > limit + 1: lines.append(f'[only the first {CFG["minutes"]:g} minutes were transcribed]')
    return f'({head})\n' + '\n'.join(lines) if seg else '(no speech recognized)'


def _sweep():
    """remove folders left behind by a server that was killed while it read a file"""
    for d in glob.glob(os.path.join(glob.escape(tempfile.gettempdir()), 'ornith_av_*')):
        try:
            if time.time() - os.path.getmtime(d) > 86400: shutil.rmtree(d, ignore_errors=True)
        except OSError: pass


def parts(data, mime='', name=''):
    """bytes of an audio or video file -> text / image parts for the chat template"""
    if not data: raise MediaError('empty audio or video file')
    if len(data) > MAX_BYTES: raise MediaError(f'audio or video file larger than {MAX_BYTES // 2 ** 20} MB')
    want_video = not mime.startswith('audio/')
    name = ' '.join(str(name or '').split())[:120]
    key = (hashlib.sha1(data).hexdigest(), want_video, name, tuple(CFG.items()))
    with LOCK:
        if key in CACHE: CACHE.move_to_end(key); return CACHE[key]
        if not CALLS: _sweep()
        with tempfile.TemporaryDirectory(prefix='ornith_av_', ignore_cleanup_errors=True) as tmp:
            path = os.path.join(tmp, 'in.bin')   # fixed name: nothing from the request reaches a command line
            with open(path, 'wb') as f: f.write(data)
            t0 = time.time()
            p = _probe(path)
            label = f' "{name}"' if name else ''
            text = lambda s: {'type': 'text', 'text': s}
            if want_video and p['video']:
                fr = _frames(path, p['dur'])
                out = [text(f'\n[video file{label}, {clock(p["dur"])} long, {p["video"][0]}x{p["video"][1]}, shown as {len(fr)} still frames in order, each after its time]')]
                for t, png in fr: out += [text(f'\n[{clock(t)}]\n'), {'type': 'image', 'image': png}]
                if p['audio']:
                    try: snd = _transcript(path, tmp, p['dur'])
                    except MediaError as ex: snd = f'(not available: {ex})'     # the picture is still worth an answer
                else: snd = '(this video has none)'
                out.append(text(f'\n[sound track] {snd}\n[end of video]\n'))
            elif p['audio']:
                out = [text(f'[audio file{label}, {clock(p["dur"])} long] {_transcript(path, tmp, p["dur"])}\n[end of audio]')]
            else: raise MediaError('no sound in this file')
        print(time.strftime('%H:%M:%S'), f'{"video" if len(out) > 1 else "audio"} {clock(p["dur"])} -> {sum(q["type"] == "image" for q in out)} frames, '
              f'{sum(len(q.get("text", "")) for q in out)} characters in {time.time() - t0:.1f}s', file=sys.stderr, flush=True)
        CACHE[key] = out
        while len(CACHE) > 32: CACHE.popitem(last=False)
        return out


# ====================================================================================================== recognizer process
def _asr_main(wav, model, secs):
    """faster-whisper on the CPU, one JSON line on stdout; ends itself after secs, also if the server is gone by then"""
    dog = threading.Timer(float(secs), lambda: os._exit(3)); dog.daemon = True; dog.start()
    try:
        from faster_whisper import WhisperModel
        try:
            m = WhisperModel(model, device='cpu', compute_type='int8', cpu_threads=max(1, (os.cpu_count() or 2) // 2), local_files_only=True)
        except Exception as ex:
            raise RuntimeError(f'Whisper model "{model}" is not on this PC or cannot be loaded, and nothing is downloaded ({type(ex).__name__})')
        seg, info = m.transcribe(wav, temperature=0.0, vad_filter=True, condition_on_previous_text=False,
                                   multilingual=True)            # same text every time, no loops, language checked every 30 s
        print(json.dumps({'lang': info.language, 'seg': [[round(s.start, 1), round(s.end, 1), s.text] for s in seg]}))
    except Exception as ex:
        print(json.dumps({'error': f'{type(ex).__name__}: {ex}' if not isinstance(ex, RuntimeError) else str(ex)}))


if __name__ == '__main__' and sys.argv[1:2] == ['--asr']: _asr_main(*sys.argv[2:5])
