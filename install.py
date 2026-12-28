"""Installer / uninstaller: Ornith-1.5-35B-A3B on a GTX 1070, ready to use in OpenCode (Windows).

  .\\install.bat --dir D:\\ornith            install everything (after an abort: run it again, it goes on where it stopped)
  .\\install.bat status                     what is installed where
  .\\install.bat uninstall                  remove what the installer created (asks first; --yes skips the question)

Steps: check GPU / RAM / disk -> Python environment -> weights (fetch_weights.py: 18 GB from Hugging Face, checked) -> kernels and a test
question -> OpenCode agent + provider (files of its own, nothing of yours is changed) -> three icons on the desktop.
Everything is recorded in <dir>\\ornith-install.json, and the uninstaller removes only what is listed there.
"""
import argparse, ctypes, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, 'engine')
POINTER = os.path.join(HERE, 'install.json')               # the code side: where the data of this installation lives
WEIGHTS_GB, SPARE_GB = 18.9, 1.0
REQUIREMENTS = os.path.join(HERE, 'requirements.txt')     # pinned versions (PyTorch CUDA 12.6 index inside)
TOOLS = os.path.join(HERE, '.tools')                         # install.bat puts uv + a private Python here if none was found
HOME = os.path.join(HERE, 'state')                           # settings, conversation snapshots
sys.path.insert(0, os.path.join(HERE, 'opencode'))


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def fail(msg):
    print(f'\nERROR: {msg}', file=sys.stderr, flush=True)
    sys.exit(1)


def free_gb(path):
    if os.environ.get('ORNITH_TEST_FREE_GB'): return float(os.environ['ORNITH_TEST_FREE_GB'])   # tests: pretend a full disk
    while not os.path.exists(path): path = os.path.dirname(path)
    return shutil.disk_usage(path).free / 2 ** 30


def ram_gb():
    class MS(ctypes.Structure):
        _fields_ = [('len', ctypes.c_ulong), ('load', ctypes.c_ulong), ('total', ctypes.c_ulonglong), ('avail', ctypes.c_ulonglong),
                    ('tp', ctypes.c_ulonglong), ('ap', ctypes.c_ulonglong), ('tv', ctypes.c_ulonglong), ('av', ctypes.c_ulonglong), ('x', ctypes.c_ulonglong)]
    m = MS(); m.len = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.total / 2 ** 30


class Manifest:
    """<dir>/ornith-install.json: settings, finished steps and every path the installer created"""

    def __init__(self, d):
        self.path = os.path.join(d, 'ornith-install.json')
        self.m = json.load(open(self.path, encoding='utf-8')) if os.path.isfile(self.path) else {'dir': d, 'done': [], 'created': []}

    def save(self):
        with open(self.path + '.tmp', 'w', encoding='utf-8') as f: json.dump(self.m, f, indent=1)
        os.replace(self.path + '.tmp', self.path)

    def done(self, step): return step in self.m['done']

    def mark(self, step):
        if step not in self.m['done']: self.m['done'].append(step)
        self.save()

    def created(self, p):
        p = os.path.abspath(p)
        if p not in self.m['created']: self.m['created'].append(p)
        self.save()


def run(cmd, progress=None, **kw):
    """run a command; progress(proc) -> status line or None, printed every 10 s while it runs"""
    say('>', ' '.join(f'"{c}"' if ' ' in c else c for c in cmd[:3]) + (' ...' if len(cmd) > 3 else ''))
    p = subprocess.Popen(cmd, **kw)
    while True:
        try:
            p.wait(10); break
        except subprocess.TimeoutExpired:
            line = progress(p) if progress else None
            if line: say(line)
    if p.returncode: fail(f'command failed with exit code {p.returncode}: {cmd[0]} ...')


def written_by(p):
    """bytes a process (and its children) wrote so far; None without psutil"""
    try:
        import psutil
        pr = psutil.Process(p.pid)
        return sum(x.io_counters().write_bytes for x in [pr] + pr.children(recursive=True))
    except Exception:
        return None


def rate_line(what, total_gb):
    """progress callback: '<what> 12.3 / 21.8 GB, 38 MB/s, about 4 min left' from the bytes the process wrote"""
    st = {'t0': time.time(), 'hist': []}

    def f(p):
        b = written_by(p)
        if b is None: return None
        now = time.time()
        st['hist'] = [(t, x) for t, x in st['hist'] if now - t <= 60] + [(now, b)]   # rate over the last minute: Windows
        t1, b1 = st['hist'][0] if len(st['hist']) > 1 else (st['t0'], 0)              # writes in bursts, 10 s alone jumps 0..max
        v = (b - b1) / max(1e-6, now - t1)
        left = (total_gb * 2 ** 30 - b) / v / 60 if v > 1e5 else None
        eta = '' if not left or left <= 0 else ', less than a minute left' if left < 1 else f', about {left:.0f} min left'
        return f'{what} {b / 2 ** 30:.1f} / {total_gb} GB, {v / 2 ** 20:.0f} MB/s' + eta
    return f


def slow_disk(path):
    """True if path is on a USB / spinning disk (Windows)"""
    if os.name != 'nt': return False
    try:
        d = os.path.splitdrive(os.path.abspath(path))[0].rstrip(':')
        out = subprocess.run(['powershell', '-NoProfile', '-Command',
                              f'$d = Get-Partition -DriveLetter {d} | Get-Disk; "$($d.BusType)"; (Get-PhysicalDisk | Where-Object DeviceId -eq $d.Number).MediaType'],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return any(x in ('USB', 'HDD') for x in out)
    except Exception:
        return False


# ====================================================================================================== steps
def check(a):
    say('checking the PC')
    if os.name != 'nt': say('warning: only tested on Windows 10/11')
    if not ((3, 10) <= sys.version_info[:2] <= (3, 12)) and not a.python:
        fail(f'Python {sys.version.split()[0]}: use Python 3.10 to 3.12 (the pinned packages exist for these)')
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,compute_cap,driver_version', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        name, mem, cc, drv = [x.strip() for x in q.split(',')]
    except Exception:
        fail('nvidia-smi not found: install the NVIDIA driver first')
    say(f'GPU {name}, {mem} MiB, sm_{cc.replace(".", "")}, driver {drv}')
    if (cc != '6.1' or int(mem) < 7600) and not a.force:
        fail(f'{name} is not a GTX 1070-class card (Pascal sm_61, 8 GB). ornith-serve is built for it only; --force installs anyway.')
    r = ram_gb() if os.name == 'nt' else 0
    if r and r < 15: fail(f'{r:.0f} GB RAM: at least 16 GB are needed (32 GB recommended)')
    if r and r < 30 and not a.force: fail(f'{r:.0f} GB RAM: this version keeps all experts in RAM and needs 32 GB. Version 1.0.2 also runs with 16 GB.')
    need = 0 if a.weights_from or os.path.isfile(os.path.join(a.dir, 'mtp_q4.pt')) else WEIGHTS_GB + SPARE_GB
    if not a.python: need += 7                                    # venv with PyTorch + CUDA libraries
    have = free_gb(a.dir)
    say(f'disk {a.dir}: {have:.0f} GB free, about {need:.0f} GB needed')
    if have < need + 1 and not a.force:
        fail(f'not enough space in {a.dir}: {need + 1 - have:.0f} GB missing. Free some space or choose another --dir '
             f'(an external drive works, just slower).')
    if slow_disk(a.dir):
        say(f'warning: {a.dir} is on a USB or spinning disk. The server reads 13 GB at every start, that takes minutes there. An internal SSD is recommended.')


def python_env(a, man):
    if a.python:
        py = os.path.abspath(a.python)
        if not os.path.isfile(py): fail(f'--python {py} does not exist')
        man.m.update(python=py, venv_created=False); man.save()
    elif not man.done('venv'):
        venv = os.path.join(a.dir, 'venv')
        say(f'creating the Python environment in {venv} (about 6 GB with CUDA libraries)')
        run([sys.executable, '-m', 'venv', venv])
        man.created(venv)
        py = os.path.join(venv, 'Scripts', 'python.exe') if os.name == 'nt' else os.path.join(venv, 'bin', 'python')
        run([py, '-m', 'pip', 'install', '--upgrade', 'pip'])
        say('installing the packages (PyTorch with CUDA is a 2.5 GB download)')
        run([py, '-m', 'pip', 'install', '-r', REQUIREMENTS], progress=rate_line('packages', 6.0))
        man.m.update(python=py, venv_created=True); man.mark('venv')
    py = man.m['python']
    run([py, '-c', 'import torch, cupy, transformers, safetensors, PIL; assert torch.cuda.is_available(), "torch sees no CUDA GPU"; '
                   'print("torch", torch.__version__, "GPU", torch.cuda.get_device_name(0))'])
    return py


def weights(a, man, py):
    """-> folder with experts_q.bin, model and mtp_q4.pt"""
    if a.weights_from:
        src = os.path.abspath(a.weights_from); miss = [f for f in ('experts_q.bin', 'experts_q.json', 'model', 'mtp_q4.pt') if not os.path.exists(os.path.join(src, f))]
        if miss: fail(f'--weights-from {src}: {", ".join(miss)} missing there')
        say(f'using the weights in {src} (the uninstaller leaves them alone)'); return src
    for f in ('experts_q.bin', 'experts_q.json', 'experts_q.bin.part', 'experts_q.progress', 'model', 'mtp_q4.pt'): man.created(os.path.join(a.dir, f))
    say(f'building the weights in {a.dir} (18 GB from Hugging Face)')
    run([py, '-u', os.path.join(HERE, 'fetch_weights.py'), a.dir]); man.mark('weights')
    return a.dir


def finish(a, man, py, src):
    pointer = {'dir': a.dir, 'python': py, 'model_dir': os.path.join(src, 'model'), 'experts_bin': os.path.join(src, 'experts_q.bin'), 'predictor': os.path.join(src, 'mtp_q4.pt'),
               'port': a.port, 'installed': time.strftime('%Y-%m-%d %H:%M')}
    with open(POINTER, 'w', encoding='utf-8') as f: json.dump(pointer, f, indent=1)
    man.m['pointer'] = POINTER; man.created(POINTER); man.mark('installed')


def desktop():
    if os.environ.get('ORNITH_TEST_DESKTOP'): return os.environ['ORNITH_TEST_DESKTOP']
    try: return subprocess.run(['powershell', '-NoProfile', '-Command', "[Environment]::GetFolderPath('Desktop')"], capture_output=True, text=True, timeout=30).stdout.strip()      # may be moved to OneDrive
    except Exception: return ''


def icons(a, man):
    d = desktop()
    if not os.path.isdir(d): say('desktop folder not found: no icons'); return
    for name, script in (('Ornith start', 'start.ps1'), ('Ornith stop', 'stop.ps1'), ('Ornith dashboard', 'dashboard.ps1')):
        p = os.path.join(d, name + '.bat')
        if os.path.exists(p) and p not in man.m['created']: say(f'{p} exists already: left as it is'); continue
        man.created(p)
        with open(p, 'w', encoding='mbcs' if os.name == 'nt' else 'utf-8', newline='') as f:
            f.write(f'@echo off\r\ntitle {name}\r\npowershell -NoProfile -ExecutionPolicy Bypass -File "{os.path.join(HERE, "scripts", script)}"\r\nif errorlevel 1 pause\r\n')
        say(f'icon: {p}')


def opencode(a, man):
    import setup as oc
    v = oc.version()
    if not v: say('OpenCode was not found. Get it from https://opencode.ai, everything is prepared for it.')
    elif not v.startswith(oc.TESTED + '.'): say(f'note: tested with OpenCode {oc.TESTED}, found {v}')
    todo = oc.install(a.port, say); man.mark('opencode')
    for t in todo: print('\nTO DO:', t)


def smoke(man):
    """start the server, ask one question over the OpenAI API, stop it"""
    import urllib.request
    py, port = man.m['python'], 18999
    say('smoke test: starting the server (the first start compiles the kernels, this takes a minute or two)')
    p = subprocess.Popen([py, '-X', 'utf8', os.path.join(HERE, 'ornith_serve.py'), '--port', str(port), '--snapshots', ''], cwd=HERE)
    try:
        t0 = time.time()
        while time.time() - t0 < 1800:
            if p.poll() is not None: fail('the server stopped during start-up (see the messages above)')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5) as r:
                    if json.loads(r.read())['status'] == 'ready': break
            except Exception:
                pass
            time.sleep(5)
        else:
            fail('the server was not ready after 30 minutes')
        body = json.dumps({'messages': [{'role': 'user', 'content': 'Antworte nur mit einem Wort: Wie heißt die Hauptstadt von Frankreich?'}],
                           'reasoning_effort': 'none', 'max_tokens': 20, 'temperature': 0}).encode()
        t1 = time.time()
        with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', body, {'Content-Type': 'application/json'}), timeout=600) as r:
            ans = json.loads(r.read())
        txt = ans['choices'][0]['message']['content']
        say(f'smoke test answer: {txt!r} ({time.time() - t1:.1f}s, start-up {t1 - t0:.0f}s)')
        if 'paris' not in txt.lower(): say('warning: unexpected answer - check the install')
    finally:
        p.terminate()
        try: p.wait(30)
        except subprocess.TimeoutExpired: p.kill()


# ====================================================================================================== status / uninstall
def find_manifest(a):
    d = a.dir
    if not d and os.path.isfile(POINTER):
        d = json.load(open(POINTER, encoding='utf-8')).get('dir')
    if not d or not os.path.isfile(os.path.join(d, 'ornith-install.json')):
        fail('no installation found (give --dir of the installation)')
    return Manifest(d)


def size_of(p):
    if os.path.isfile(p): return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)


def status(a):
    man = find_manifest(a)
    say(f'installation in {man.m["dir"]}: steps done {man.m["done"]}')
    for p in man.m['created']:
        say(f'  {p}: ' + (f'{size_of(p) / 2 ** 30:.2f} GB' if os.path.exists(p) else 'missing'))


def uninstall(a):
    man = find_manifest(a)
    items = [q for p in man.m['created'] for q in (p, p + '.tmp') if os.path.exists(q)]   # .tmp: a step that was aborted
    extra = [p for p in (HOME,) if os.path.exists(p) and not a.keep_settings]   # settings, hot experts, conversation snapshots
    print('\nThe uninstaller deletes:')
    for p in items + extra: print(f'  {p}  ({size_of(p) / 2 ** 30:.2f} GB)')
    if man.done('opencode'): print('  the agents ornith and ornith-tester and the provider ornith in the OpenCode settings')
    print(f'  {man.path}')
    print('The program code (this folder) stays.')
    if not a.yes and input('\nDelete these files? Type "yes": ').strip().lower() not in ('yes', 'ja', 'y', 'j'):
        print('nothing deleted'); return
    if man.done('opencode'):
        import setup as oc
        oc.uninstall(say)
    later = []
    for p in items + extra:
        if os.path.abspath(sys.executable).startswith(os.path.abspath(p) + os.sep) and os.name == 'nt':
            # the uninstaller runs on the private Python inside this folder: delete it right after this process ends
            subprocess.Popen(f'cmd /c ping -n 4 127.0.0.1 >nul & rmdir /s /q "{p}"', creationflags=0x00000008 | 0x00000200,   # string: keep the quotes as they are
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            say(f'{p} is deleted a few seconds after the uninstaller ends')
            later.append(os.path.abspath(p))
            continue
        try:
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
            say(f'deleted {p}')
        except OSError as ex:
            say(f'could not delete {p}: {ex} (is the server still running?)')
    os.remove(man.path)
    d = man.m['dir']
    rest = [f for f in os.listdir(d) if os.path.join(d, f) not in later] if os.path.isdir(d) else []
    if os.path.isdir(d) and not os.listdir(d):
        try: os.rmdir(d)
        except OSError: pass
    elif rest:
        say(f'{d} still contains files the installer did not create: left in place')
    say('uninstalled')


def main():
    ap = argparse.ArgumentParser(description='install / uninstall ornith-serve with the Ornith-1.5-35B-A3B weights',
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument('action', nargs='?', default='install', choices=['install', 'status', 'uninstall'])
    ap.add_argument('--dir', help='where the weights (and the Python environment) go, about 26 GB')
    ap.add_argument('--python', help='use this existing Python (with the packages) instead of creating a venv')
    ap.add_argument('--weights-from', help='use the weights of another installation folder instead of downloading them')
    ap.add_argument('--port', type=int, default=8000, help='port of the server that OpenCode is told')
    ap.add_argument('--no-opencode', action='store_true', help='leave the OpenCode settings alone')
    ap.add_argument('--no-icons', action='store_true', help='no icons on the desktop')
    ap.add_argument('--no-test', action='store_true', help='skip the smoke test at the end')
    ap.add_argument('--force', action='store_true', help='install although the GPU / disk checks fail')
    ap.add_argument('--yes', action='store_true', help='uninstall without asking')
    ap.add_argument('--keep-settings', action='store_true', help=f'uninstall: keep {HOME} (settings, conversation snapshots)')
    a = ap.parse_args()
    if a.dir: a.dir = os.path.abspath(a.dir)
    if a.action == 'status': return status(a)
    if a.action == 'uninstall': return uninstall(a)
    if not a.dir: fail('give the target folder: python install.py --dir D:\\ornith')
    check(a)                                                      # before anything is created
    os.makedirs(a.dir, exist_ok=True)
    man = Manifest(a.dir)
    if os.path.abspath(sys.executable).startswith(TOOLS + os.sep): man.created(TOOLS)   # private Python from install.bat
    py = python_env(a, man)
    src = weights(a, man, py)
    finish(a, man, py, src)
    if not a.no_test: smoke(man)
    if not a.no_opencode: opencode(a, man)
    if not a.no_icons: icons(a, man)
    print('\nDone. Double-click "Ornith start" on the desktop, then open OpenCode and pick the agent "ornith".\n')


if __name__ == '__main__':
    main()
