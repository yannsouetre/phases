"""Builds assets/architecture.svg, the Phases architecture diagram. Adapted from Tore's tools/make_diagram.py.

Copyright (c) 2026 Yann Souetre. MIT License. Run: python tools/make_diagram.py
"""
import math
import os

FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
GRAY = dict(fill="#F1EFE8", stroke="#888780", title="#2C2C2A", sub="#5F5E5A")
HOTBOX = dict(fill="#E8F1FA", stroke="#2F6FB0", title="#123A63", sub="#235A91")
BANK = dict(fill="#C6DDF2", stroke="#235A91", title="#0F2F52", sub="#1D4B7A")
NOTE = dict(HOTBOX, fill="#FFFFFF")
LINE, HOT = "#5F5E5A", "#2F6FB0"


def box(x, y, w, h, title, sub=None, c=GRAY, sw=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    s = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{c["fill"]}" '
         f'stroke="{c["stroke"]}" stroke-width="{sw}"{d}/>')
    cx = x + w / 2
    if sub:
        s += (f'<text x="{cx}" y="{y + h / 2 - 9}" class="t" fill="{c["title"]}">{title}</text>'
              f'<text x="{cx}" y="{y + h / 2 + 10}" class="s" fill="{c["sub"]}">{sub}</text>')
    else:
        s += f'<text x="{cx}" y="{y + h / 2}" class="t" fill="{c["title"]}">{title}</text>'
    return s


def arrow(d, color=LINE, dash=None):
    m = "ah" if color == HOT else "ag"
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.5"{ds} marker-end="url(#{m})"/>'


def frame(x, y, w, h, label, color="#B4B2A9", text="#5F5E5A"):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="none" stroke="{color}" '
            f'stroke-width="1" stroke-dasharray="4 4"/>'
            f'<text x="{x + 16}" y="{y + 20}" class="l" fill="{text}">{label}</text>')


def dials(x, y, w, h, title, sub, angles, c=BANK):
    """The bank: a box holding one small dial per oscillator shown, each hand at its phase."""
    s = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{c["fill"]}" stroke="{c["stroke"]}" '
         f'stroke-width="2"/>'
         f'<text x="{x + w / 2}" y="{y + 19}" class="t" fill="{c["title"]}">{title}</text>'
         f'<text x="{x + w / 2}" y="{y + 38}" class="s" fill="{c["sub"]}">{sub}</text>')
    r, step = 11, (w - 40) / (len(angles) - 1)
    for i, a in enumerate(angles):
        cx, cy = x + 20 + i * step, y + h - 24
        hx, hy = cx + r * math.cos(math.radians(a)), cy - r * math.sin(math.radians(a))
        s += (f'<circle cx="{cx:.1f}" cy="{cy}" r="{r}" fill="#FFFFFF" stroke="{c["stroke"]}" stroke-width="1.2"/>'
              f'<line x1="{cx:.1f}" y1="{cy}" x2="{hx:.1f}" y2="{hy:.1f}" stroke="{c["title"]}" stroke-width="1.8" '
              f'stroke-linecap="round"/><circle cx="{hx:.1f}" cy="{hy:.1f}" r="2.4" fill="{c["title"]}"/>')
    return s


def build():
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 800" width="680" height="800" '
         f'role="img" aria-labelledby="tt dd" font-family="{FONT}">',
         '<title id="tt">Phases architecture</title>',
         '<desc id="dd">Left: a standard GPT stack in two stages. Right: a bank of K oscillators, updated at every '
         'token. The tokens push the phases, the oscillators pull on each other through a learned coupling J, and '
         'each one turns at its own pace. The high stage reads the cosines and sines of the phases before each '
         'token. The control is the same bank with the coupling removed.</desc>',
         '<defs>'
         f'<marker id="ag" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
         f'<path d="M2 1L8 5L2 9" fill="none" stroke="{LINE}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker>'
         f'<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
         f'<path d="M2 1L8 5L2 9" fill="none" stroke="{HOT}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker>'
         '<style>.t{font-size:14px;font-weight:600;text-anchor:middle;dominant-baseline:central}'
         '.s{font-size:12px;text-anchor:middle;dominant-baseline:central}'
         '.l{font-size:12px;dominant-baseline:central}</style></defs>',
         '<rect x="0.5" y="0.5" width="679" height="799" rx="14" fill="#FFFFFF" stroke="#E5E3DC"/>']
    # frames
    p += [frame(30, 126, 240, 240, "High stage ×N"), frame(30, 406, 240, 164, "Low stage ×N"),
          frame(384, 126, 252, 444, "Oscillator bank, at every token", HOT, "#235A91")]
    # token path (standard GPT)
    p += [box(50, 40, 200, 56, "Linear + softmax", "next token"),
          box(50, 162, 200, 44, "Feed forward"),
          box(50, 226, 200, 56, "Cross-attention", "reads the bank", HOTBOX),
          box(50, 302, 200, 44, "Masked attention"),
          box(50, 442, 200, 44, "Feed forward"),
          box(50, 506, 200, 44, "Masked attention"),
          box(50, 610, 200, 44, "Token embedding"),
          box(50, 694, 200, 44, "Input tokens")]
    for y1, y2 in [(694, 658), (610, 554), (506, 490), (442, 350), (302, 286), (226, 210), (162, 100)]:
        p.append(arrow(f"M150 {y1} L150 {y2}"))
    # the bank
    p += [box(400, 154, 200, 56, "Reading", "cosines and sines, by group", HOTBOX),
          dials(400, 232, 200, 88, "K oscillators", "each one a phase on a circle", [70, 200, 335, 120, 20, 260]),
          box(400, 342, 200, 56, "Own motion", "each turns at its own pace", HOTBOX),
          box(400, 420, 200, 56, "Coupling J (under test)", "they pull on each other", HOTBOX, sw=2.5),
          box(400, 498, 200, 56, "Tokens push the phases", "kick + forcing", HOTBOX),
          box(400, 610, 200, 56, "Control: J = 0", "same bank, coupling removed", NOTE, dash="5 4"),
          box(400, 694, 200, 44, "Control: a plain GRU", None, NOTE, dash="5 4")]
    for y1, y2 in [(498, 480), (420, 402), (342, 324), (232, 214)]:
        p.append(arrow(f"M500 {y1} L500 {y2}", HOT))
    p += [arrow("M150 386 L318 386 L318 526 L396 526", HOT),        # low stage -> bank
          arrow("M400 182 L330 182 L330 254 L254 254", HOT),        # reading -> high stage
          arrow("M600 276 L620 276 L620 526 L604 526", HOT, "5 4")]  # state carried to the next token
    # legend
    p += ['<rect x="50" y="764" width="14" height="14" rx="3" fill="#F1EFE8" stroke="#888780"/>',
          '<text x="72" y="771" class="l" fill="#5F5E5A">Standard GPT</text>',
          '<rect x="176" y="764" width="14" height="14" rx="3" fill="#E8F1FA" stroke="#2F6FB0"/>',
          '<text x="198" y="771" class="l" fill="#5F5E5A">Phases addition</text>',
          f'<line x1="316" y1="771" x2="352" y2="771" stroke="{HOT}" stroke-width="1.5" stroke-dasharray="5 4"/>',
          '<text x="362" y="771" class="l" fill="#5F5E5A">State carried to the next token</text>',
          '</svg>']
    return "\n".join(p)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(root, "assets"), exist_ok=True)
    out = os.path.join(root, "assets", "architecture.svg")
    open(out, "w").write(build())
    print("wrote", out)
