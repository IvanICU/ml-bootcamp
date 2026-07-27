#!/usr/bin/env python3
"""Render THEORY_ATLAS_EN.md -> a structured, navigable single HTML.
Features: left sidebar TOC (Part>Chapter>Section) with scrollspy + collapsible parts,
epistemic-tag pills ([D]/[C]/[E]/[R]), anchored headings, sticky legend, back-to-top.
MathJax (CDN) renders math. Self-contained otherwise. Dense dark theme."""
import os, re, html

HERE = os.path.dirname(os.path.abspath(__file__))
md = open(os.path.join(HERE, "THEORY_ATLAS_EN.md")).read()

# ── protect math + code from the markdown converter ──
stash = []
def keep(m):
    stash.append(m.group(0)); return f"\x00{len(stash)-1}\x00"
md = re.sub(r'```.*?```', keep, md, flags=re.S)
md = re.sub(r'\\\[.*?\\\]', keep, md, flags=re.S)
md = re.sub(r'\\\(.*?\\\)', keep, md, flags=re.S)
md = re.sub(r'(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)', keep, md, flags=re.S)

import markdown
body = markdown.markdown(md, extensions=['tables', 'fenced_code', 'sane_lists'])

# restore stash (math raw so MathJax sees it; code escaped)
def restore(m): return stash[int(m.group(1))]
body = re.sub(r'\x00(\d+)\x00', restore, body)
body = re.sub(r'```[a-zA-Z]*\n?(.*?)```',
              lambda m: "<pre class='code'>" + html.escape(m.group(1)) + "</pre>", body, flags=re.S)

# ── strip LaTeX for nav labels ──
def strip_tex(s):
    s = re.sub(r'\\[\(\)\[\]]', '', s)
    s = re.sub(r'\$+', '', s)
    s = re.sub(r'\\[a-zA-Z]+\*?', '', s)      # \mathcal etc.
    s = re.sub(r'[{}^_]', '', s)
    s = re.sub(r'<[^>]+>', '', s)              # any stray tags
    return re.sub(r'\s+', ' ', s).strip()

# ── walk headings, assign ids, classify, build nav ──
PART_RE = re.compile(r'\bPart\s+(\d)\b', re.I)
CHAP_RE = re.compile(r'^(?:Chapter\s+(\d+)|(\d+)\.\s|(\d+)\s+[A-Z])', re.I)

nav_parts = []            # [{title, id, chapters:[{title,id,secs:[{title,id}]}]}]
cur_part = cur_chap = None
counter = [0]
last_chap = [-1]          # chapter numbers are monotonic 0,1,2,... — reject a lower "N." (it's a dossier heading)

def h_repl(m):
    lvl = int(m.group(1)); inner = m.group(2)
    counter[0] += 1; hid = f"sec-{counter[0]}"
    label = strip_tex(inner)
    global cur_part, cur_chap
    is_part = bool(PART_RE.search(label)) and lvl == 1
    is_master = counter[0] == 1
    cm = CHAP_RE.match(label)
    is_chap = False
    if cm and not is_part and lvl <= 2:
        num = next((int(g) for g in cm.groups() if g), None)
        if "chapter" in label.lower() or (num is not None and num > last_chap[0]):
            is_chap = True
            if num is not None: last_chap[0] = num
    if is_part or is_master:
        cur_part = {"title": label, "id": hid, "chapters": []}
        nav_parts.append(cur_part); cur_chap = None
        cls = "part"
    elif is_chap:
        if cur_part is None:
            cur_part = {"title": "—", "id": hid, "chapters": []}; nav_parts.append(cur_part)
        cur_chap = {"title": label, "id": hid, "secs": []}
        cur_part["chapters"].append(cur_chap)
        cls = "chap"
    elif lvl <= 2 and cur_chap is not None:
        cur_chap["secs"].append({"title": label, "id": hid})
        cls = "sec"
    else:
        cls = "leaf"
    return f'<h{lvl} id="{hid}" class="hd hd-{cls}">{inner}<a class="anchor" href="#{hid}">#</a></h{lvl}>'

body = re.sub(r'<h([1-4])>(.*?)</h\1>', h_repl, body, flags=re.S)

# ── epistemic-tag pills, only outside <pre> ──
def pillify(seg):
    seg = re.sub(r'<(strong|b)>\[([DCER])\]</\1>', lambda m: tag_span(m.group(2)), seg)
    seg = re.sub(r'(?<![\w/])\[([DCER])\](?![\w/])', lambda m: tag_span(m.group(1)), seg)
    return seg
def tag_span(t):
    names = {'D': 'derive', 'C': 'construct', 'E': 'empirical', 'R': 'recall'}
    return f'<span class="tag tag-{t}" title="{names[t]}">{t}</span>'
parts_pre = re.split(r'(<pre class=\'code\'>.*?</pre>)', body, flags=re.S)
body = "".join(p if p.startswith("<pre") else pillify(p) for p in parts_pre)

# ── build sidebar html ──
def navhtml():
    out = ['<ul class="nav-root">']
    for p in nav_parts:
        out.append(f'<li class="np"><details open><summary><a href="#{p["id"]}">{html.escape(p["title"])[:52]}</a></summary>')
        if p["chapters"]:
            out.append('<ul>')
            for ch in p["chapters"]:
                out.append(f'<li class="nc"><a href="#{ch["id"]}">{html.escape(ch["title"])[:52]}</a>')
                if ch["secs"]:
                    out.append('<ul class="ns">')
                    for s in ch["secs"]:
                        out.append(f'<li><a href="#{s["id"]}">{html.escape(s["title"])[:56]}</a></li>')
                    out.append('</ul>')
                out.append('</li>')
            out.append('</ul>')
        out.append('</details></li>')
    out.append('</ul>')
    return "\n".join(out)

nav = navhtml()
n_ch = sum(len(p["chapters"]) for p in nav_parts)

DOC = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ML Theory Atlas</title>
<script>window.MathJax={{tex:{{inlineMath:[['$','$'],['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]'],['$$','$$']]}},svg:{{fontCache:'global'}},options:{{skipHtmlTags:['script','noscript','style','textarea','pre']}}}};</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>
:root{{--bg:#0d1117;--panel:#0f141b;--fg:#c9d1d9;--ac:#58a6ff;--ac2:#79c0ff;--dim:#8b949e;--line:#21262d;--code:#161b22;--sb:320px}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.68 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}}
/* sidebar */
#sb{{position:fixed;top:0;left:0;width:var(--sb);height:100vh;overflow-y:auto;background:var(--panel);border-right:1px solid var(--line);padding:.6rem .5rem 3rem;font-size:12.5px}}
#sb h2{{font-size:13px;color:var(--dim);text-transform:uppercase;letter-spacing:.08em;margin:.4rem .4rem .2rem;border:0}}
.nav-root,.nav-root ul{{list-style:none;margin:0;padding:0}}
.nav-root ul{{padding-left:.7rem}}
.nav-root a{{color:var(--fg);text-decoration:none;display:block;padding:2px 6px;border-radius:5px;border-left:2px solid transparent}}
.nav-root a:hover{{background:#161b22}}
.np>details>summary{{list-style:none;cursor:pointer;padding:4px 6px;color:var(--ac);font-weight:600;border-top:1px solid var(--line)}}
.np>details>summary::-webkit-details-marker{{display:none}}
.np>details>summary a{{display:inline;color:var(--ac);padding:0}}
.nc>a{{color:var(--ac2);font-weight:600}}
.ns a{{color:var(--dim);font-size:12px}}
.nav-root a.active{{background:#1f2937;border-left-color:var(--ac);color:#fff}}
/* main */
#main{{margin-left:var(--sb);max-width:900px;padding:2rem 2.4rem 8rem}}
@media(max-width:1100px){{#sb{{transform:translateX(-100%);transition:.2s;z-index:20;box-shadow:2px 0 20px #000}}#sb.open{{transform:none}}#main{{margin-left:0}}#menu{{display:block!important}}}}
h1,h2,h3,h4{{position:relative;scroll-margin-top:1rem}}
h1{{font-size:1.85rem;border-bottom:2px solid var(--line);padding-bottom:.3em;margin:2.4em 0 .8em}}
.hd-part{{color:#fff;background:linear-gradient(90deg,#1f6feb22,transparent);padding:.5em .6em!important;border-radius:8px;border-left:4px solid var(--ac)}}
.hd-chap{{color:var(--ac);font-size:1.5rem;margin-top:2em}}
h2{{font-size:1.32rem;color:var(--ac2);border-bottom:1px solid var(--line);padding-bottom:.2em;margin-top:1.8em}}
h3{{font-size:1.12rem;color:#a5d6ff;margin-top:1.4em}} h4{{color:var(--dim);margin-top:1.1em}}
.anchor{{position:absolute;left:-1.1em;opacity:0;color:var(--dim);text-decoration:none;font-weight:400}}
h1:hover .anchor,h2:hover .anchor,h3:hover .anchor,h4:hover .anchor{{opacity:.6}}
a{{color:var(--ac)}} b,strong{{color:#e6edf3}}
table{{border-collapse:collapse;margin:1em 0;width:100%;font-size:.9em;display:block;overflow-x:auto}}
th,td{{border:1px solid var(--line);padding:.4em .6em;text-align:left}} th{{background:var(--code)}}
pre.code{{background:var(--code);border:1px solid var(--line);border-radius:6px;padding:.8em 1em;overflow-x:auto;font:12.5px/1.5 "SF Mono",Menlo,monospace}}
code{{background:var(--code);padding:.1em .35em;border-radius:4px;font:12.5px "SF Mono",Menlo,monospace}}
hr{{border:0;border-top:1px solid var(--line);margin:3em 0}}
mjx-container{{overflow-x:auto;overflow-y:hidden;max-width:100%}}
blockquote{{border-left:3px solid var(--ac);background:#131a24;margin:1em 0;padding:.5em 1em;border-radius:0 6px 6px 0;color:#b9c4d0}}
/* epistemic tag pills */
.tag{{display:inline-block;min-width:1.5em;text-align:center;font:700 11px/1.5 "SF Mono",monospace;border-radius:4px;padding:0 5px;vertical-align:baseline}}
.tag-D{{background:#1f6feb33;color:#79c0ff;border:1px solid #1f6feb}}
.tag-C{{background:#23863633;color:#7ee787;border:1px solid #238636}}
.tag-E{{background:#9e6a0333;color:#e3b341;border:1px solid #9e6a03}}
.tag-R{{background:#8b949e33;color:#b1bac4;border:1px solid #6e7681}}
/* legend + controls */
#bar{{position:fixed;top:0;right:0;left:var(--sb);height:0;z-index:10}}
#legend{{position:fixed;bottom:1rem;right:1rem;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:.7rem .9rem;font-size:12px;max-width:300px;box-shadow:0 6px 24px #000a;z-index:15}}
#legend.hide{{display:none}}
#legend b{{color:var(--ac2)}} #legend .row{{margin:.25em 0}}
#toggles{{position:fixed;bottom:1rem;left:calc(var(--sb) + 1rem);z-index:15;display:flex;gap:.4rem}}
.btn{{background:var(--panel);border:1px solid var(--line);color:var(--fg);border-radius:8px;padding:.4em .7em;cursor:pointer;font-size:12px}}
.btn:hover{{border-color:var(--ac)}}
#menu{{display:none;position:fixed;top:.6rem;left:.6rem;z-index:25}}
#top{{position:fixed;bottom:1rem;left:calc(var(--sb) + 7rem);z-index:15}}
@media(max-width:1100px){{#toggles,#top{{left:1rem}}#top{{left:6rem}}}}
</style></head><body>
<button id="menu" class="btn" onclick="document.getElementById('sb').classList.toggle('open')">☰ TOC</button>
<nav id="sb"><h2>{n_ch} chapters · {len(nav_parts)-1} parts</h2>{nav}</nav>
<div id="toggles">
  <button class="btn" onclick="document.querySelectorAll('#sb details').forEach(d=>d.open=false)">collapse all</button>
  <button class="btn" onclick="document.querySelectorAll('#sb details').forEach(d=>d.open=true)">expand all</button>
  <button class="btn" onclick="document.getElementById('legend').classList.toggle('hide')">legend</button>
</div>
<button id="top" class="btn" onclick="scrollTo(0,0)">↑ top</button>
<div id="legend">
  <div class="row"><b>Two axioms.</b> A: fixed source q⟂θ ⇒ MLE/backprop. B: endogenous q_θ ⇒ score-function/RL.</div>
  <div class="row"><b>8 slots.</b> S source · R represent · Q score · C credit · U update · G regulate · A act · E evaluate</div>
  <div class="row"><b>Tags.</b> <span class="tag tag-D">D</span> derivable <span class="tag tag-C">C</span> construct <span class="tag tag-E">E</span> empirical(skeptical) <span class="tag tag-R">R</span> recall</div>
</div>
<main id="main">
{body}
</main>
<script>
// scrollspy: highlight the nav link nearest the top
const links=[...document.querySelectorAll('#sb a')];
const map=new Map(links.map(a=>[a.getAttribute('href').slice(1),a]));
const heads=[...document.querySelectorAll('.hd')];
let active=null;
function spy(){{
  let cur=heads[0];
  for(const h of heads){{ if(h.getBoundingClientRect().top<120) cur=h; else break; }}
  if(!cur) return;
  const a=map.get(cur.id); if(a&&a!==active){{ if(active)active.classList.remove('active'); a.classList.add('active'); active=a;
    a.scrollIntoView({{block:'nearest'}}); }}
}}
document.addEventListener('scroll',()=>requestAnimationFrame(spy),{{passive:true}}); spy();
</script>
</body></html>"""
dest = os.path.join(HERE, "THEORY_ATLAS_EN.html")
open(dest, "w").write(DOC)
print("wrote", dest, len(DOC), "bytes |", n_ch, "chapters,", len(nav_parts), "parts |",
      body.count('class="tag'), "epistemic pills")
