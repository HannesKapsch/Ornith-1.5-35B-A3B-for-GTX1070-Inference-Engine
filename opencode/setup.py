"""Connects OpenCode (2.x) with the Ornith server by adding files of its own. Your settings, agents and models stay as they are.

  python opencode/setup.py install      agents\\ornith.md, agents\\ornith-tester.md and the provider in opencode.json
  python opencode/setup.py uninstall    removes exactly that
  python opencode/setup.py status
"""
import json, os, re, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); MODEL = 'ornith/ornith-1.5-35b-a3b'; TESTED = '2.6'
MARK = '<!-- installed by ornith-serve -->'
PROVIDER = {'name': 'Ornith (local)', 'package': '@opencode/ai/providers/google', 'settings': {'baseURL': 'http://127.0.0.1:{port}/v1beta', 'apiKey': 'local'},
            'models': {'ornith-1.5-35b-a3b': {'name': 'Ornith 1.5 35B', 'limit': {'context': 184320, 'output': 32768},
                       'capabilities': {'tools': True, 'input': ['text', 'image', 'pdf', 'audio', 'video'], 'output': ['text'], 'temperature': True,
                                        'reasoning': {'supported': True, 'toggle': True, 'effort': ['none', 'low', 'medium', 'high']}}}}}
AGENTS = {'ornith': {'description': 'Ornith, tuned for the local model: plans first, asks when a request is open, works with at most one helper', 'mode': 'primary', 'model': MODEL},
          'ornith-tester': {'description': "Tries out finished work like a user would and reports what does not work. Repairs nothing. Brief: the user's request word for word, how to start it, where the files are.",
                            'mode': 'all', 'model': MODEL, 'steps': 16,
                            'permissions': [{'action': 'subagent', 'resource': '*', 'effect': 'deny'}, {'action': 'edit', 'resource': '*', 'effect': 'deny'},
                                            {'action': 'edit', 'resource': '**/_check/**', 'effect': 'allow'}, {'action': 'edit', 'resource': '_check/**', 'effect': 'allow'},
                                            {'action': 'browser', 'resource': '*', 'effect': 'allow'}]}}


def config_dir(): return os.path.join(os.environ.get('XDG_CONFIG_HOME') or os.path.join(os.path.expanduser('~'), '.config'), 'opencode')


def version():
    exe = shutil.which('opencode') or next((p for p in (os.path.join(os.path.expanduser('~'), '.opencode', 'bin', 'opencode.cmd'),) if os.path.isfile(p)), None)
    if not exe: return None
    try: return re.search(r'\d+\.\d+\.\d+', subprocess.run([exe, '--version'], capture_output=True, text=True, timeout=60).stdout)[0]
    except Exception: return None


def agent_file(name):
    body = open(os.path.join(HERE, {'ornith': 'ornith.md', 'ornith-tester': 'tester.md'}[name]), encoding='utf-8').read().strip()
    head = '\n'.join(f'{k}: {json.dumps(v, ensure_ascii=False)}' for k, v in AGENTS[name].items())      # JSON is valid YAML
    return f'---\n{head}\n---\n{body.replace("{{WEBTEST}}", os.path.join(HERE, "webtest.mjs").replace(os.sep, "/"))}\n\n{MARK}\n'


def write(p, text):
    with open(p + '.tmp', 'w', encoding='utf-8', newline='\n') as f: f.write(text)
    os.replace(p + '.tmp', p)


def install(port=8000, say=print):
    """-> list of things the user has to do by hand (empty when all is set up)"""
    d, todo = config_dir(), []; os.makedirs(os.path.join(d, 'agents'), exist_ok=True)
    for n in AGENTS:
        p = os.path.join(d, 'agents', n + '.md')
        if os.path.isfile(p) and MARK not in open(p, encoding='utf-8').read(): todo.append(f'{p} exists and is not ours: left as it is'); continue
        write(p, agent_file(n)); say(f'OpenCode agent: {p}')
    prov = json.loads(json.dumps(PROVIDER).replace('{port}', str(port))); p, c = os.path.join(d, 'opencode.json'), os.path.join(d, 'opencode.jsonc')
    if os.path.isfile(c) and re.search(r'"ornith"\s*:', open(c, encoding='utf-8').read()): say(f'OpenCode provider "ornith" is already in {c}: left as it is'); return todo
    try: cfg = json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else {'$schema': 'https://opencode.ai/config.json'}
    except ValueError: cfg = None
    if cfg is None or not isinstance(cfg.get('providers', {}), dict):
        todo.append(f'{p} has comments or a form this program does not touch. Add this under "providers" yourself:\n' + json.dumps({'ornith': prov}, indent=2)); return todo
    if os.path.isfile(p) and not os.path.isfile(p + '.before-ornith'): shutil.copy2(p, p + '.before-ornith')
    cfg.setdefault('providers', {})['ornith'] = prov; write(p, json.dumps(cfg, indent=2, ensure_ascii=False) + '\n'); say(f'OpenCode provider: {p}')
    return todo


def uninstall(say=print):
    d = config_dir()
    for n in AGENTS:
        p = os.path.join(d, 'agents', n + '.md')
        if os.path.isfile(p) and MARK in open(p, encoding='utf-8').read(): os.remove(p); say(f'deleted {p}')
    p = os.path.join(d, 'opencode.json')
    try: cfg = json.load(open(p, encoding='utf-8'))
    except (OSError, ValueError): return
    o = (cfg.get('providers') or {}).get('ornith')
    if not isinstance(o, dict) or o.get('name') != PROVIDER['name']: return
    del cfg['providers']['ornith']
    if not cfg['providers']: del cfg['providers']
    if set(cfg) <= {'$schema'}: os.remove(p); say(f'deleted {p}')
    else: write(p, json.dumps(cfg, indent=2, ensure_ascii=False) + '\n'); say(f'removed the provider from {p}')
    b = p + '.before-ornith'
    if os.path.isfile(b): os.remove(b)


if __name__ == '__main__':
    a = sys.argv[1] if len(sys.argv) > 1 else ''
    if a == 'install':
        for t in install(): print('\nTO DO:', t)
    elif a == 'uninstall': uninstall()
    elif a == 'status':
        d = config_dir(); print('OpenCode', version() or 'not found'); [print(p, 'present' if os.path.isfile(p) else 'missing') for p in [os.path.join(d, 'agents', n + '.md') for n in AGENTS]]
    else: print(__doc__)
