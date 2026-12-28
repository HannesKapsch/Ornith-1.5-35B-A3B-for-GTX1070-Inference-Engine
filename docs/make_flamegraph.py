"""Draws docs/flamegraph.svg from docs/time_per_token.json: five bars, the same scale, every block as wide as the time it takes."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); E = json.load(open(os.path.join(D, 'time_per_token.json')))['engines']
ROWS = [('v0', 'v0: the first engine', '4-bit experts, the starting point'),
        ('llama', 'llama.cpp, for comparison', '4-bit experts, most of them computed by the CPU'),
        ('v1', 'v1', '4-bit experts + all optimizations from October'),
        ('v1q3', 'v1 with 3-bit experts', '3-bit experts, all in RAM + the same optimizations from October, none from December'),
        ('v2', 'v2', '3-bit experts + all optimizations from October and December')]
ROWS = [r for r in ROWS if r[0] in E]
TREE = [('Attention and memory', [('matrices', 'Fixed matrices', '#7fb2c4'), ('state', 'Memory, attention', '#a9cbd6'), ('attn', 'Fixed matrices and memory', '#7fb2c4')]),
        ('Experts', [('router', 'Pick experts', '#f2c9a1'), ('vram', 'Experts in VRAM', '#eda86a'), ('ram', 'Experts from RAM', '#dd7a35'), ('cpu', 'Experts on the CPU', '#b5543a')]),
        ('Output', [('word', 'Word matrix', '#b8c98f')]),
        ('Waiting', [('wait', 'Handover, CPU, copies', '#c9cdd1')])]
W, L, S = 1040, 20, 1000 / sum(E['v0'].values())               # S: pixels per millisecond, the same for all
T = {'Attention and memory': '#5b98ae', 'Experts': '#d98a48', 'Output': '#98ad66', 'Waiting': '#a9afb5'}
out, y = [], 58
def text(x, y, s, size=13, bold=False, anchor='start', fill='#17262b'):
    out.append(f'<text x="{x:.1f}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}"' + (' font-weight="600"' if bold else '') + f'>{s}</text>')
def box(x, y, w, h, fill, label, ms, two=False):
    out.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w - 1, .5):.1f}" height="{h}" fill="{fill}" rx="2"><title>{label}: {ms:.2f} ms</title></rect>')
    if two and w > len(label) * 6.6 + 8: text(x + 6, y + 18, label); text(x + 6, y + 35, f'{ms:.1f} ms', 12, fill='#33464c')
    elif two and w > 40: text(x + 5, y + 27, f'{ms:.1f}', 12)
    elif not two and w > len(label) * 7 + 50: text(x + 6, y + 17, f'{label} {ms:.1f}', 12.5, True)
text(L, 32, 'Where the time of one token goes', 20, True); text(W - L, 32, 'same scale everywhere', 13, anchor='end', fill='#55696e')
for e, name, sub in ROWS:
    t = sum(E[e].values()); text(L, y + 14, f'{name}: {t:.1f} ms' if ':' not in name else f'{name}, {t:.1f} ms', 15, True); text(L, y + 31, sub, 12.5, fill='#55696e'); y += 40; x = L
    for g, kids in TREE:
        if not any(E[e].get(k) for k, *_ in kids): continue
        s = sum(E[e].get(k, 0) for k, *_ in kids); box(x, y, s * S, 24, T[g], g, s); xx = x
        for k, n, c in [z for z in kids if E[e].get(z[0])]: box(xx, y + 25, E[e][k] * S, 44, c, n, E[e][k], True); xx += E[e][k] * S
        x += s * S
    y += 92
x = L
for g, kids in TREE:
    for k, n, c in kids:
        if k == 'attn': continue
        w = len(n) * 6.9 + 34
        if x + w > W - L: x, y = L, y + 22
        out.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="2" fill="{c}"/>'); text(x + 17, y, n, 12.5); x += w
y += 24; text(L, y, 'One pass in exact mode, short text, GTX 1070 at PCIe 3.0 x16. The predictor of v2 (a second token in many passes) is not included. In llama.cpp, waiting is part of the other blocks.', 12, fill='#55696e')
open(os.path.join(D, 'flamegraph.svg'), 'w', encoding='utf-8', newline='\n').write(
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{y + 18}" viewBox="0 0 {W} {y + 18}" font-family="Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-label="Time per token of llama.cpp and four versions of this engine">'
    f'<rect width="{W}" height="{y + 18}" fill="#fbfdfc" rx="10"/>' + ''.join(out) + '</svg>\n')
print('flamegraph.svg', y + 18)
