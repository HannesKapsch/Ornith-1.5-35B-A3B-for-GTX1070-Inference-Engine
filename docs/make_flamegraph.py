"""Draws docs/flamegraph.svg from docs/time_per_token.json: three engines, the same scale, every block as wide as the time it takes."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); E = json.load(open(os.path.join(D, 'time_per_token.json')))['engines']
ROWS = [('nv', 'v1: 4-bit experts'), ('q3', 'v1 with 3-bit experts'), ('new', 'v2: 3-bit experts and all optimizations')]
TREE = [('Attention and memory', [('matrices', 'Fixed matrices', '#7fb2c4'), ('state', 'Memory, attention', '#a9cbd6')]),
        ('Experts', [('router', 'Pick experts', '#f2c9a1'), ('vram', 'Experts in VRAM', '#eda86a'), ('ram', 'Experts from RAM', '#dd7a35')]),
        ('Output', [('word', 'Word matrix', '#b8c98f')]),
        ('Waiting', [('wait', 'Handover, CPU, copies', '#c9cdd1')])]
W, L, S = 1040, 20, 1000 / sum(E['nv'].values())               # S: pixels per millisecond, the same for all three
T = {'Attention and memory': '#5b98ae', 'Experts': '#d98a48', 'Output': '#98ad66', 'Waiting': '#a9afb5'}
out, y = [], 58
def text(x, y, s, size=13, bold=False, anchor='start', fill='#17262b'):
    out.append(f'<text x="{x:.1f}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}"' + (' font-weight="600"' if bold else '') + f'>{s}</text>')
def box(x, y, w, h, fill, label, ms, two=False):
    out.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w - 1, .5):.1f}" height="{h}" fill="{fill}" rx="2"><title>{label}: {ms:.2f} ms</title></rect>')
    if two and w > len(label) * 6.6 + 8: text(x + 6, y + 18, label); text(x + 6, y + 35, f'{ms:.1f} ms', 12, fill='#33464c')
    elif two and w > 40: text(x + 5, y + 27, f'{ms:.1f}', 12)
    elif not two and w > len(label) * 7 + 50: text(x + 6, y + 17, f'{label} {ms:.1f}', 12.5, True)
text(L, 32, 'Where the time of one token goes', 20, True); text(W - L, 32, 'same scale in all three', 13, anchor='end', fill='#55696e')
for e, name in ROWS:
    t = sum(E[e].values()); text(L, y + 14, name, 15, True); text(L + t * S, y + 14, f'{t:.1f} ms', 15, True, 'end'); y += 22; x = L
    for g, kids in TREE:
        s = sum(E[e][k] for k, *_ in kids); box(x, y, s * S, 24, T[g], g, s); xx = x
        for k, n, c in kids: box(xx, y + 25, E[e][k] * S, 44, c, n, E[e][k], True); xx += E[e][k] * S
        x += s * S
    y += 92
x = L
for g, kids in TREE:
    for k, n, c in kids:
        w = len(n) * 6.9 + 34
        if x + w > W - L: x, y = L, y + 22
        out.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="2" fill="{c}"/>'); text(x + 17, y, n, 12.5); x += w
y += 24; text(L, y, 'One pass in exact mode, short text, GTX 1070 at PCIe 3.0 x16. The predictor of v2 (a second token in many passes) is not included.', 12, fill='#55696e')
open(os.path.join(D, 'flamegraph.svg'), 'w', encoding='utf-8', newline='\n').write(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {y + 18}" font-family="Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-label="Time per token of three engine versions">'
    f'<rect width="{W}" height="{y + 18}" fill="#fbfdfc" rx="10"/>' + ''.join(out) + '</svg>\n')
print('flamegraph.svg', y + 18)
