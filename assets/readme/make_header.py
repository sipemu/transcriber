"""Draws the README header, assets/readme/header.svg and header-mobile.svg: the wordmark, a speech
waveform coloured by speaker, and the transcript lines it turns into. Run: python3 make_header.py"""

import math, os, random

BG = "#0F1226"
BLUE, AMBER, GREEN = "#60A5FA", "#FBBF24", "#34D399"
SPEAKERS = [BLUE, AMBER, GREEN, BLUE]
ICON = '''<g transform="translate({x} {y}) scale({s})">
    <defs><linearGradient id="icon-bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3B82F6"/><stop offset="1" stop-color="#6D28D9"/></linearGradient></defs>
    <rect x="8" y="8" width="240" height="240" rx="56" fill="url(#icon-bg)"/>
    <rect x="58" y="52" width="48" height="84" rx="24" fill="#fff"/>
    <path d="M42 114 a40 40 0 0 0 80 0" fill="none" stroke="#fff" stroke-width="12" stroke-linecap="round"/>
    <line x1="82" y1="154" x2="82" y2="182" stroke="#fff" stroke-width="12" stroke-linecap="round"/>
    <line x1="60" y1="190" x2="104" y2="190" stroke="#fff" stroke-width="12" stroke-linecap="round"/>
    <rect x="138" y="70" width="78" height="16" rx="8" fill="#FBBF24"/>
    <rect x="138" y="104" width="60" height="16" rx="8" fill="#34D399"/>
    <rect x="138" y="138" width="78" height="16" rx="8" fill="#F9A8D4"/>
    <rect x="138" y="172" width="44" height="16" rx="8" fill="#fff" fill-opacity="0.85"/>
  </g>'''
FONT = "Inter, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"

def waveform(x0, x1, cy, amp, seed, turns):
    """Rounded bars of a speech-like envelope, one color per turn, with short pauses between."""
    random.seed(seed)
    step, w = 7, 4
    n = int((x1 - x0) / step)
    per = n / len(turns)
    bars = []
    for i in range(n):
        turn = min(int(i / per), len(turns) - 1)
        pos = (i - turn * per) / per
        if pos < 0.06 or pos > 0.94:          # a pause between turns
            h = 3
        else:
            env = math.sin(math.pi * (pos - 0.06) / 0.88) ** 0.6
            syll = 0.55 + 0.45 * abs(math.sin(i * 0.9 + turn))
            h = max(4, amp * env * syll * random.uniform(0.55, 1.0))
        x = x0 + i * step
        bars.append(f'<rect x="{x:.1f}" y="{cy - h / 2:.1f}" width="{w}" height="{h:.1f}" rx="2" fill="{turns[turn]}"/>')
    return "\n    ".join(bars)

def transcript(x0, y0, rows):
    """Speaker dots with rounded text lines, as in the app's transcript."""
    out = []
    for i, (color, words) in enumerate(rows):
        y = y0 + i * 30
        out.append(f'<circle cx="{x0}" cy="{y}" r="5" fill="{color}"/>')
        x = x0 + 16
        for k, length in enumerate(words):
            op = 0.9 if k == 0 else 0.5
            out.append(f'<rect x="{x}" y="{y - 5}" width="{length}" height="10" rx="5" fill="{color if k == 0 else "#E5E7EB"}" fill-opacity="{op}"/>')
            x += length + 8
    return "\n    ".join(out)

def svg(width, desktop):
    title = "Transcriber · offline meeting transcripts and minutes"
    desc = ("The Transcriber icon and wordmark on deep navy. A speech waveform fades in from the left, "
            "coloured blue, amber and green by speaker, and turns into lines of transcript with a dot "
            "for each speaker on the right.")
    fade_from, fade_to = (430, 600) if desktop else (40, 300)
    parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="256" viewBox="0 0 {width} 256" role="img" aria-labelledby="title description">
  <title id="title">{title}</title>
  <desc id="description">{desc}</desc>
  <defs>
    <linearGradient id="fade-in" gradientUnits="userSpaceOnUse" x1="{fade_from}" y1="0" x2="{fade_to}" y2="0">
      <stop offset="0" stop-color="#fff" stop-opacity="0"/>
      <stop offset="0.5" stop-color="#fff" stop-opacity="0.45"/>
      <stop offset="1" stop-color="#fff"/>
    </linearGradient>
    <mask id="wave-fade" maskUnits="userSpaceOnUse" x="0" y="0" width="{width}" height="256">
      <rect width="{width}" height="256" fill="url(#fade-in)"/>
    </mask>
    <radialGradient id="glow" cx="0.72" cy="0.55" r="0.6">
      <stop offset="0" stop-color="#4F46E5" stop-opacity="0.28"/>
      <stop offset="1" stop-color="#4F46E5" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="{width}" height="256" fill="{BG}"/>
  <rect width="{width}" height="256" fill="url(#glow)"/>''']
    if desktop:
        parts.append(f'''  <!-- Speech by speaker, fading in beside the wordmark. -->
  <g mask="url(#wave-fade)">
    {waveform(430, 850, 150, 110, 7, SPEAKERS)}
  </g>
  <!-- The same speech as transcript lines. -->
  <path d="M858 150 C 880 150, 878 104, 900 104" fill="none" stroke="#A5B4FC" stroke-opacity="0.35" stroke-width="2" stroke-dasharray="3 5"/>
  <path d="M858 150 C 880 150, 878 194, 900 194" fill="none" stroke="#A5B4FC" stroke-opacity="0.35" stroke-width="2" stroke-dasharray="3 5"/>
  <g>
    {transcript(908, 104, [(BLUE, [44, 70, 52, 38]), (AMBER, [54, 36, 80]), (GREEN, [40, 62, 46, 30]), (BLUE, [48, 58])])}
  </g>
  {ICON.format(x=48, y=58, s=0.36)}
  <text x="152" y="112" font-family="{FONT}" font-size="54" font-weight="700" fill="#FFFFFF" letter-spacing="-1">Transcriber</text>
  <text x="52" y="178" font-family="{FONT}" font-size="21" font-weight="500" fill="#C7D2FE">Who said what, and the minutes.</text>
  <text x="52" y="208" font-family="{FONT}" font-size="21" font-weight="500" fill="#C7D2FE"><tspan fill="#34D399">●</tspan> Fully offline, on your own computer.</text>''')
    else:
        parts.append(f'''  <g mask="url(#wave-fade)">
    {waveform(40, 600, 214, 44, 7, SPEAKERS)}
  </g>
  {ICON.format(x=36, y=34, s=0.30)}
  <text x="124" y="80" font-family="{FONT}" font-size="44" font-weight="700" fill="#FFFFFF" letter-spacing="-1">Transcriber</text>
  <text x="38" y="140" font-family="{FONT}" font-size="19" font-weight="500" fill="#C7D2FE">Who said what, and the minutes.</text>
  <text x="38" y="168" font-family="{FONT}" font-size="19" font-weight="500" fill="#C7D2FE"><tspan fill="#34D399">●</tspan> Fully offline, on your own computer.</text>''')
    parts.append("</svg>\n")
    return "\n".join(parts)

out = os.path.dirname(os.path.abspath(__file__)) + "/"
open(out + "header.svg", "w").write(svg(1200, True))
open(out + "header-mobile.svg", "w").write(svg(640, False))
