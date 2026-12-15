"""Build the narrated research-story video deck (docs/video/govgridmarl_research_story.html).

Each scene carries its narration in ``data-say``; sentence N starting is beat N, and elements with
class ``bN`` appear on that beat. Render with the visual-explainer video renderer:

    python docs/video/build_deck.py
    visual-explainer-video docs/video/govgridmarl_research_story.html --stills
    python docs/video/make_voice.py            # offline Piper voice, one clip per sentence
    visual-explainer-video docs/video/govgridmarl_research_story.html out.mp4 --voice clips --captions

All numbers come from results/tables (Months 3-8) as reported in CURRENT_STAGE.md.
"""

from __future__ import annotations

import html
from pathlib import Path

OUT = Path(__file__).with_name("govgridmarl_research_story.html")
SCENES: list[dict] = []
PARTS = [
    "Start",
    "1 · Foundation",
    "2 · Fairness",
    "3 · Safety",
    "4 · Stress, real data, scale",
    "5 · Privacy",
    "6 · Explainability",
    "7 · Where it stands",
]


def scene(part: int, title: str, say: list[str], vis: str, hold: float = 0.4, cls: str = "") -> None:
    SCENES.append({"part": part, "title": title, "say": say, "vis": vis, "hold": hold, "cls": cls})


# ------------------------------------------------------------------ visual helpers
def bars(rows, vmax, unit="%", target=None, wlabel=330, wval=134):
    """rows: (label, value, shown text, kind, beat). kind: '', 'key', 'ok', 'risk', 'dim'."""
    out = [f'<div class="bars" style="--wl:{wlabel}px;--wv:{wval}px">']
    if target:
        tv, tl = target
        out.append(
            f'<div class="tgt" style="left:calc(var(--wl) + 16px + (100% - var(--wl) - var(--wv) - 32px) * {tv / vmax:.4f})"><span>{tl}</span></div>'
        )
    for label, v, txt, kind, beat in rows:
        out.append(
            f'<div class="row r b{beat} {kind}"><div class="lab">{label}</div>'
            f'<div class="track"><i class="fill" style="width:{100 * v / vmax:.2f}%"></i></div>'
            f'<div class="val">{txt}</div></div>'
        )
    out.append("</div>")
    return "".join(out)


def cards(items, cols=3):
    """items: (title, text, beat[, kind])."""
    out = [f'<div class="cards" style="grid-template-columns:repeat({cols},1fr)">']
    for it in items:
        t, x, beat = it[:3]
        kind = it[3] if len(it) > 3 else ""
        out.append(f'<div class="card r b{beat} {kind}"><h3>{t}</h3><p>{x}</p></div>')
    out.append("</div>")
    return "".join(out)


def big(value, label, beat=1, kind="key"):
    return f'<div class="big r b{beat} {kind}"><div class="n">{value}</div><div class="l">{label}</div></div>'


def flow(nodes):
    """nodes: list of ('node', title, sub, beat, kind) or ('arrow', verb, beat)."""
    out = ['<div class="flow">']
    for n in nodes:
        if n[0] == "node":
            _, t, s, beat, kind = n
            out.append(f'<div class="node r b{beat} {kind}"><b>{t}</b><span>{s}</span></div>')
        else:
            _, verb, beat = n
            out.append(f'<div class="arrow r b{beat}"><span>{verb}</span><i></i></div>')
    out.append("</div>")
    return "".join(out)


def split(left, right, ratio="1.25fr 1fr"):
    return f'<div class="split" style="grid-template-columns:{ratio}">{left}{right}</div>'


def note(text, beat, kind=""):
    return f'<p class="note r b{beat} {kind}">{text}</p>'


def stack(*parts):
    return '<div class="stack">' + "".join(parts) + "</div>"


# ------------------------------------------------------------------ custom drawings
def svg_load_curve():
    return """
<svg viewBox="0 0 1152 400" class="fig">
  <line x1="70" y1="340" x2="1100" y2="340" class="ax"/><line x1="70" y1="40" x2="70" y2="340" class="ax"/>
  <g class="tick"><text x="70" y="368">midnight</text><text x="327" y="368">6 am</text><text x="585" y="368">noon</text><text x="842" y="368">6 pm</text><text x="1060" y="368">midnight</text></g>
  <text x="80" y="34" class="lbl">electricity used by homes</text>
  <path pathLength="1" class="d b1 line" d="M70,300 C150,310 230,315 300,290 C360,265 400,215 450,225 C520,240 600,250 680,235 C760,215 800,120 860,82 C905,58 940,90 980,150 C1020,215 1060,270 1100,292"/>
  <g class="r b2"><line x1="760" y1="82" x2="960" y2="82" class="dim"/><text x="700" y="64" class="hot">evening peak</text>
     <rect x="790" y="82" width="150" height="258" class="band"/></g>
  <g class="r b3"><line x1="70" y1="82" x2="1100" y2="82" class="cap"/><text x="90" y="74" class="lbl">the network must be built for this one hour</text></g>
  <g class="r b4"><path class="shaved" d="M70,300 C150,310 230,315 300,290 C360,265 400,215 450,225 C520,240 600,250 680,235 C760,215 800,150 860,126 C905,112 940,128 985,165 C1025,222 1060,272 1100,292"/>
     <text x="985" y="112" class="ok">15 % lower</text></g>
</svg>"""


def svg_grid():
    pts = [(120, 90), (300, 60), (500, 80), (700, 60), (900, 90), (1040, 180), (960, 300), (780, 330), (590, 300), (400, 330), (220, 300), (110, 200), (400, 190), (720, 190)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 0), (1, 12), (12, 9), (12, 13), (13, 3), (13, 7), (2, 13), (10, 12), (5, 13)]
    s = ['<svg viewBox="0 0 1152 400" class="fig">']
    for a, b in edges:
        s.append(f'<line class="d b1 wire" pathLength="1" x1="{pts[a][0]}" y1="{pts[a][1]}" x2="{pts[b][0]}" y2="{pts[b][1]}"/>')
    for i, (x, y) in enumerate(pts):
        s.append(f'<g class="r b1"><circle cx="{x}" cy="{y}" r="15" class="bus"/><text x="{x}" y="{y + 5}" class="busn">{i + 1}</text></g>')
    for x, y in pts:
        s.append(f'<g class="r b2"><path class="house" d="M{x + 20},{y - 12} l14,-12 l14,12 v16 h-28 z"/></g>')
    s.append('<g class="r b3"><text x="1000" y="52" class="hot">20 lines</text><text x="1000" y="78" class="lbl">each with a limit</text></g>')
    s.append('<g class="r b4"><text x="470" y="255" class="ok">power-flow check, every hour</text></g>')
    s.append("</svg>")
    return "".join(s)


def svg_jain():
    def col(x0, hs, cls):
        return "".join(f'<rect x="{x0 + i * 46}" y="{300 - h}" width="34" height="{h}" class="{cls}"/>' for i, h in enumerate(hs))

    return f"""
<svg viewBox="0 0 1152 400" class="fig">
  <g class="r b1"><text x="90" y="50" class="lbl">everyone gives up the same share</text>{col(90, [150] * 8, "eq")}
     <line x1="80" y1="300" x2="470" y2="300" class="ax"/><text x="90" y="350" class="ok big2">Jain index 1.00</text></g>
  <g class="r b2"><text x="640" y="50" class="lbl">a few homes carry most of it</text>{col(640, [215, 192, 46, 31, 23, 19, 15, 12], "uneq")}
     <line x1="630" y1="300" x2="1020" y2="300" class="ax"/><text x="640" y="350" class="risk big2">Jain index 0.44</text></g>
  <g class="r b3"><text x="430" y="392" class="hot">target: 0.85 or higher</text></g>
</svg>"""


def svg_mask():
    xs = [150, 330, 510, 690, 870]
    s = ['<svg viewBox="0 0 1152 400" class="fig">', '<text x="150" y="70" class="lbl">five curtailment levels the controller can choose</text>']
    for i, x in enumerate(xs):
        s.append(f'<g class="r b1"><rect x="{x}" y="110" width="150" height="120" rx="6" class="lvl"/><text x="{x + 75}" y="165" class="lvn">{i}</text><text x="{x + 75}" y="205" class="lbl mid">{i * 15} %</text></g>')
    for x in xs[3:]:
        s.append(f'<g class="r b3"><rect x="{x}" y="110" width="150" height="120" rx="6" class="blocked"/><line x1="{x + 20}" y1="125" x2="{x + 130}" y2="215" class="cross"/><line x1="{x + 130}" y1="125" x2="{x + 20}" y2="215" class="cross"/></g>')
    s.append('<g class="r b2"><text x="150" y="290" class="lbl">comfort budget of this home, today</text><rect x="150" y="305" width="870" height="22" rx="4" class="lvl"/><rect x="150" y="305" width="690" height="22" rx="4" class="used"/><text x="850" y="322" class="lbl">little left</text></g>')
    s.append('<g class="r b3"><text x="690" y="92" class="risk">blocked by the shield</text></g>')
    s.append("</svg>")
    return "".join(s)


def svg_fed():
    hx = [120, 300, 480, 660, 840, 1020]
    s = ['<svg viewBox="0 0 1152 400" class="fig">']
    s.append('<g class="r b3"><rect x="446" y="20" width="260" height="78" rx="6" class="srv"/><text x="576" y="54" class="nodeT">aggregator</text><text x="576" y="80" class="lbl mid">averages the updates</text></g>')
    for i, x in enumerate(hx):
        s.append(f'<g class="r b1"><path class="house2" d="M{x - 44},300 l44,-38 l44,38 v62 h-88 z"/><text x="{x}" y="342" class="lbl mid">home {i + 1}</text></g>')
        s.append(f'<g class="r b1"><rect x="{x - 30}" y="372" width="60" height="20" rx="3" class="data"/></g>')
        s.append(f'<line class="d b2 upd" pathLength="1" x1="{x}" y1="258" x2="{576 + (x - 576) * 0.25}" y2="102"/>')
    s.append('<g class="r b1"><text x="40" y="50" class="ok">raw data stays inside each home</text></g>')
    s.append('<g class="r b2"><text x="40" y="88" class="hot">only model updates travel</text></g>')
    s.append('<g class="r b4"><text x="730" y="62" class="lbl">sends back one shared model</text></g>')
    s.append("</svg>")
    return "".join(s)


def svg_timeline(done=7, part=8):
    names = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"]
    themes = ["setup", "model", "baseline", "fairness", "safety", "scale", "privacy", "explain", "audit", "integrate", "evaluate", "submit"]
    s = ['<svg viewBox="0 0 1152 400" class="fig">']
    for i, (n, t) in enumerate(zip(names, themes)):
        x = 40 + i * 90
        cls = "mdone" if i < done else ("mpart" if i == part - 1 else "mnext")
        beat = 1 if i < done else (2 if i == part - 1 else 3)
        s.append(f'<g class="r b{beat}"><rect x="{x}" y="130" width="80" height="110" rx="6" class="{cls}"/><text x="{x + 40}" y="172" class="mn">{n}</text><text x="{x + 40}" y="212" class="mt">{t}</text></g>')
    for x0, x1, lab in ((40, 300, "Phase 1 · foundation"), (310, 570, "Phase 2 · fairness and safety"), (580, 840, "Phase 3 · privacy, audit"), (850, 1110, "Phases 4–5 · finish")):
        s.append(f'<g class="r b0"><line x1="{x0}" y1="100" x2="{x1}" y2="100" class="ph"/><text x="{x0}" y="86" class="lbl">{lab}</text></g>')
    s.append('<g class="r b2"><text x="640" y="290" class="hot">we are here</text><line x1="710" y1="270" x2="710" y2="246" class="ptr"/></g>')
    s.append('<g class="r b4"><text x="40" y="350" class="big2 ok">107 of 180 planned tasks done</text></g>')
    s.append("</svg>")
    return "".join(s)


def svg_dp():
    return """
<svg viewBox="0 0 1152 400" class="fig">
  <g class="r b1"><text x="60" y="50" class="lbl">what one home learned from one day</text>
    <line x1="100" y1="280" x2="320" y2="92" class="vec"/><circle cx="100" cy="280" r="6" class="dot"/></g>
  <g class="r b2"><circle cx="100" cy="280" r="105" class="clipc"/><line x1="100" y1="280" x2="180" y2="212" class="vecok"/>
    <text x="40" y="150" class="lbl" style="display:none"></text><text x="230" y="300" class="hot">1 · limit each day</text></g>
  <g class="r b3"><text x="520" y="50" class="lbl">then add random noise</text>
    <g class="noise"><circle cx="600" cy="190" r="5"/><circle cx="640" cy="150" r="5"/><circle cx="560" cy="230" r="5"/><circle cx="660" cy="240" r="5"/><circle cx="610" cy="260" r="5"/><circle cx="700" cy="180" r="5"/><circle cx="540" cy="160" r="5"/><circle cx="680" cy="120" r="5"/><circle cx="590" cy="120" r="5"/><circle cx="720" cy="250" r="5"/></g>
    <text x="520" y="320" class="hot">2 · add noise</text></g>
  <g class="r b4"><rect x="860" y="110" width="240" height="170" rx="6" class="srv"/><text x="980" y="170" class="nodeT">epsilon</text>
    <text x="980" y="206" class="lbl mid">the privacy meter</text><text x="980" y="244" class="ok mid2">smaller = more private</text></g>
</svg>"""


def svg_shap():
    names = ["price now", "own inflexible load", "own flexible load", "solar", "area load", "income group", "household id", "time of day", "voltage", "price next", "forecast", "previous action", "burden", "line loading", "burden vs mean"]
    s = ['<svg viewBox="0 0 1152 400" class="fig">']
    for i, n in enumerate(names):
        c, r = i % 5, i // 5
        x, y = 40 + c * 222, 40 + r * 84
        top = i < 5
        s.append(f'<g class="r b1"><rect x="{x}" y="{y}" width="206" height="64" rx="6" class="{"chipk" if top else "chip"} {"" if top else "fade b3"}"/><text x="{x + 103}" y="{y + 39}" class="chipt {"" if top else "fade b3"}">{n}</text></g>')
    s.append('<g class="r b2"><text x="40" y="320" class="lbl">each input gets a fair share of the credit for the decision</text></g>')
    s.append('<g class="r b3"><text x="40" y="364" class="hot">keep only the top five: does the controller still choose the same action?</text></g>')
    s.append("</svg>")
    return "".join(s)


def chips(fade_beat=None, note_beat=2):
    names = ["price now", "own inflexible load", "own flexible load", "solar", "area load", "income group", "household id", "time of day", "voltage", "price next", "forecast", "previous action", "burden", "line loading", "burden vs mean"]
    out = ['<div class="chips">']
    for i, n in enumerate(names):
        cls = "k" if i < 5 else (f"fade b{fade_beat}" if fade_beat else "")
        out.append(f'<div class="chipx r b1 {cls}">{n}</div>')
    out.append("</div>")
    return "".join(out)


# ------------------------------------------------------------------ the story
# ---- Part 0: start
scene(0, "Every evening, electricity has a rush hour", [
    "Every evening, millions of homes switch things on at the same time.",
    "That creates a sharp peak in electricity demand.",
    "The whole network has to be built for that one busy hour.",
    "This research asks a simple question: can homes work together to lower that peak by fifteen percent?",
], svg_load_curve(), cls="title")

scene(0, "Demand response: homes shift a little, the peak drops a lot", [
    "The idea is called demand response.",
    "A home has two kinds of electricity use.",
    "Some of it cannot wait, like lights and cooking.",
    "Some of it is flexible, like water heating, laundry or car charging.",
    "If many homes delay a small part of their flexible use, the peak becomes lower.",
], split(
    cards([("Cannot wait", "lights, cooking, fridge", 3), ("Flexible", "water heating, laundry, car charging", 4, "key")], cols=1),
    stack(big("−15 %", "the peak reduction the proposal asks for", 5), note("Half of the delayed energy comes back in the next hours. It is shifted, not lost.", 5)),
    ratio="1fr 1fr"))

scene(0, "Saving energy is not enough. The controller must earn trust.", [
    "An automatic controller that only chases a lower peak is not good enough.",
    "It must be safe, so the network and the comfort of each home are protected.",
    "It must be fair, so poorer households do not carry the load for richer ones.",
    "It must be private, because electricity data reveals how people live.",
    "And it must be explainable and auditable, so every decision can be questioned.",
], cards([
    ("Efficient", "peak at least 15 % lower", 1),
    ("Safe", "zero violations of network and comfort limits", 2, "key"),
    ("Fair", "Jain index 0.85 or higher", 3, "key"),
    ("Private", "privacy budget epsilon at most 1", 4, "key"),
    ("Explainable", "explanations right at least 90 % of the time", 5, "key"),
    ("Auditable", "every decision logged", 5),
], cols=3))

scene(0, "Twelve months, five phases. This video covers the first seven and a half.", [
    "The work follows a twelve month plan with one hundred and eighty tasks.",
    "Months one to seven are complete, and month eight has started.",
    "The audit layer, the integration and the final thesis are still ahead.",
    "So far, one hundred and seven tasks are done.",
    "I will now go through the work one step at a time.",
], svg_timeline())

# ---- Part 1: foundation
scene(1, "The work began with reading", [
    "Before any code, the first months went into reading.",
    "A library of one hundred and five research papers was collected and compared.",
    "The review found a clear gap.",
    "Many papers make demand response efficient, and some make it safe, or fair, or private.",
    "Almost none combine all of these in one system that can also explain itself.",
], split(
    stack(big("105", "papers in the reference library", 2, ""), note("Topics: learning for demand response, safe learning, fairness and energy justice, privacy, explainable AI, regulation.", 2)),
    cards([("Found in the literature", "efficient, or safe, or fair, or private: one or two at a time", 4), ("The gap", "all of them together, with explanations and an audit trail", 5, "key")], cols=1),
    ratio="1fr 1.1fr"))

scene(1, "First, a realistic electricity network inside the computer", [
    "The first step was to build a test world.",
    "It uses a standard network that engineers know well, with fourteen connection points called buses.",
    "Each bus serves a neighbourhood of homes.",
    "The wires between them have limits on how much power they can carry.",
    "Every simulated hour, the program solves the real physics of the network, called a power flow.",
], svg_grid())

scene(1, "Twenty-eight thousand homes, in three income groups", [
    "Each of the fourteen neighbourhoods contains two thousand homes.",
    "That is twenty-eight thousand homes in total.",
    "The homes belong to three income groups, low, middle and high.",
    "Richer homes use more electricity, and they also have more flexible use.",
    "This difference matters a lot later, when we talk about fairness.",
], split(
    stack(big("14 × 2,000", "neighbourhoods × homes", 1, ""), big("28,000", "homes in the simulation", 2)),
    bars([("Low income", 4.9, "4.9 kWh/day", "", 3), ("Middle income", 7.4, "7.4 kWh/day", "", 3), ("High income", 11.2, "11.2 kWh/day", "key", 4)], 12, wlabel=190),
    ratio="1fr 1.3fr"))

scene(1, "Each neighbourhood gets its own decision maker, called an agent", [
    "Each neighbourhood is controlled by its own software agent.",
    "Every hour, the agent looks at seventeen facts, such as the time, the price, its own load and the state of the network.",
    "Then it chooses one of five levels, from no reduction up to sixty percent of the flexible load.",
    "The network responds, and the agent sees the result.",
], flow([
    ("node", "Agent", "one per neighbourhood", 1, "key"),
    ("arrow", "chooses 1 of 5 levels", 3),
    ("node", "Network", "14 buses, real physics", 3, ""),
    ("arrow", "returns 17 facts + a score", 4),
    ("node", "Agent", "tries to do better", 4, ""),
]) + note("17 facts: time of day, price now and next, solar, own loads, forecast, voltage, line loading, area load, own burden, previous action, income group.", 2))

scene(1, "The agents learn by trial and error", [
    "Nobody writes rules for the agents.",
    "They learn by reinforcement learning, which is learning from trial and error.",
    "After each action, the agent receives a score.",
    "A lower peak gives a better score, and discomfort gives a worse one.",
    "Over hundreds of thousands of simulated hours, good habits are reinforced.",
], split(
    cards([("Try", "pick a curtailment level", 2), ("Score", "peak lower: plus. Discomfort: minus.", 4), ("Improve", "repeat what scored well", 5, "key")], cols=1),
    stack(big("500,000", "simulated hours in each main training run", 5, ""), note("No hand-written rules. The behaviour is learned.", 1)),
    ratio="1fr 1fr"))

scene(1, "Three learning methods were compared, five times each", [
    "Fourteen agents learning together is called multi agent reinforcement learning.",
    "Three well known methods were tested.",
    "In the first, one central brain controls everybody.",
    "In the second, every agent learns alone.",
    "In the third, agents act alone, but a shared coach sees the whole network during training.",
], cards([
    ("PPO", "one central brain decides for all 14 neighbourhoods", 3),
    ("IPPO", "every agent learns on its own, from its own view", 4),
    ("MAPPO", "agents act alone; a shared coach sees everything during training", 5, "key"),
], cols=3) + note("Each method was trained five times with different random starts, so luck cannot explain the result.", 2))

scene(1, "How every result in this research is checked", [
    "A word about how results are measured, because the same method is used everywhere.",
    "Every controller is tested on twenty days it has never seen during training.",
    "Every training is repeated with different random starts.",
    "Results are reported as an average with an uncertainty range.",
    "And each result is compared with two simple references, no control at all and a hand written rule.",
], cards([
    ("20 unseen days", "the test days are never used for training", 2, "key"),
    ("3 to 5 repetitions", "different random starts, so luck is visible", 3),
    ("Average ± range", "every number comes with its uncertainty", 4),
    ("Two references", "no control, and a simple hand-written rule", 5),
], cols=4))

scene(1, "Result of phase one: the peak target is met, but comfort is broken", [
    "All three learners cut the evening peak by a little more than fifteen and a half percent.",
    "A simple hand written rule reaches fifteen percent.",
    "So the first target was met.",
    "But there was a problem.",
    "In twenty-nine percent of the hours, some home was pushed past its comfort limit.",
], split(
    bars([("Central brain (PPO)", 15.83, "15.8 %", "", 1), ("Independent (IPPO)", 15.80, "15.8 %", "", 1), ("Shared coach (MAPPO)", 15.60, "15.6 %", "", 1), ("Hand-written rule", 15.0, "15.0 %", "dim", 2)], 18, target=(15, "target 15 %"), wlabel=280),
    stack(big("29 %", "of hours broke a comfort limit", 5, "risk"), note("Efficiency alone is not acceptable.", 4, "risk")),
    ratio="1.5fr 1fr"))

# ---- Part 2: fairness
scene(2, "Fairness needs a number: the Jain index", [
    "Phase two starts with fairness.",
    "To measure it, the research uses the Jain index.",
    "If every home carries the same burden, the index is one.",
    "If a few homes carry almost everything, it falls toward zero.",
    "The target for this thesis is zero point eight five or higher.",
], svg_jain())

scene(2, "Finding: equal kilowatt hours for everyone is impossible here", [
    "The first idea was to make every home give up the same number of kilowatt hours.",
    "That turned out to be impossible.",
    "Flexible energy differs about seven times between homes.",
    "A small home simply does not have enough flexible load to match a large one.",
    "Under that definition, no controller could cut the peak by more than nine percent.",
], split(
    stack(big("7×", "difference in flexible energy between homes", 3, "risk"), big("9 %", "best possible peak cut under equal-kWh fairness", 5, "risk")),
    cards([("Old definition", "same kWh from every home. Not reachable.", 2, "risk"), ("New definition", "same share of each home's own flexible energy.", 5, "key")], cols=1),
    ratio="1fr 1fr"))

scene(2, "Fairness is measured as an equal share of what each home can give", [
    "So the fairness measure was changed, and the reason was written down with evidence.",
    "Fair now means that each home gives up a similar share of its own flexible energy.",
    "A fairness term was added to the score that the agents learn from.",
    "With it, the Jain index reaches about zero point nine seven, well above the target.",
], bars([
    ("Target", 0.85, "0.85", "dim", 2),
    ("Joint fair and safe agent", 0.969, "0.969", "key", 4),
    ("Fairness shaping only", 0.987, "0.987", "", 4),
], 1.0, unit="", target=(0.85, "target 0.85"), wlabel=330) + note("Both views are reported in the thesis: relative burden as the measure, equal kWh as the counter-view.", 1))

scene(2, "Two ways to teach fairness were tried", [
    "Two training approaches were compared.",
    "In the first, the weight of fairness in the score is fixed, and six different weights were trained separately.",
    "In the second, one single controller receives a dial that says how much fairness is wanted.",
    "The first approach worked well.",
    "The dial version mostly ignored its dial, and that is recorded as a limitation.",
], cards([
    ("Fixed weights", "six separate trainings, from no fairness weight to a strong one. Works.", 2, "ok"),
    ("One model with a dial", "a single controller that should follow a fairness setting. It barely reacts to the dial.", 5, "risk"),
], cols=2) + note("Trying both shows the trade-off between a lower peak and a fairer split.", 4))

# ---- Part 3: safety
scene(3, "Safety means four hard limits", [
    "Next comes safety.",
    "The voltage at every bus must stay inside a narrow band.",
    "No wire may carry more power than its rating.",
    "No home may lose more comfort than it agreed to.",
    "And the controller must never cause a blackout.",
], cards([
    ("Voltage", "stay inside the allowed band at every bus", 2),
    ("Line loading", "no wire above its rating", 3),
    ("Comfort", "no home pushed past its agreed limit", 4, "key"),
    ("No blackout", "the power flow must always solve", 5),
], cols=4))

scene(3, "A penalty that grows until the rule is respected", [
    "How do you teach a learner to respect a limit?",
    "The method is called a Lagrangian, and the idea is simple.",
    "Each rule gets a penalty price.",
    "Whenever the rule is broken, the price goes up.",
    "The price keeps rising until breaking the rule is no longer worth it.",
], flow([
    ("node", "Rule broken?", "checked every hour", 3, ""),
    ("arrow", "yes: raise the price", 4),
    ("node", "Penalty price", "one per rule", 4, "key"),
    ("arrow", "lowers the score", 5),
    ("node", "Agent", "learns to stay inside", 5, ""),
]) + note("The agent also gets a second coach per rule, which predicts how often that rule will be broken.", 2))

scene(3, "Finding: the penalty only works if you count the right thing", [
    "At first this did not work at all.",
    "The penalty measured how large each violation was, and those numbers were tiny.",
    "So the price hardly moved, and violations stayed.",
    "The fix was to count the number of violating hours instead.",
    "With that single change, the penalty started to bite.",
], split(
    cards([("Before", "measure the size of each violation: tiny numbers, price never rises", 2, "risk"), ("After", "count the hours with a violation: clear signal, price rises", 4, "key")], cols=1),
    stack(big("hours, not size", "the unit that made safety learnable", 5)),
    ratio="1.2fr 1fr"))

scene(3, "Result: violations fall to zero, and the peak cut stays above target", [
    "Here is the result on twenty test days the agents had never seen.",
    "Without constraints, twenty-nine percent of hours had a violation.",
    "With the constraints, that number is zero.",
    "The peak reduction went from fifteen point six to fifteen point two percent.",
    "So safety cost less than half a percentage point, and this held in five out of five training runs.",
], split(
    bars([("Hand-written rule", 0.290, "0.290", "risk", 2), ("Learner, no constraints", 0.296, "0.296", "risk", 2), ("Learner, with constraints", 0.0005, "0.000", "ok", 3)], 0.32, unit="", wlabel=300),
    stack(big("15.24 %", "peak cut, fair and safe together", 4), big("5 of 5", "runs meet all three targets", 5, "ok")),
    ratio="1.4fr 1fr"))

# ---- Part 4: consolidation
scene(4, "A second line of defence: the comfort shield", [
    "Month six added a simpler safety tool.",
    "Each home knows how much of its comfort budget is left today.",
    "If a strong reduction would break the budget, that choice is simply blocked.",
    "This shield needs no learning, and it shares no data with anyone.",
], svg_mask() + note("With the shield, violations are zero from the very first training step: 15.47 % peak cut.", 4, "ok"))

scene(4, "Finding: learned safety does not travel. The shield does.", [
    "Then came an important test.",
    "The trained controller was moved to households it had never seen.",
    "The learned safety rule started to fail, in about twenty percent of hours.",
    "The shield stayed at zero.",
    "So the final governed controller uses both, the learned rule for the network and the shield for each home.",
], split(
    bars([("Learned rule, new homes", 0.203, "0.203", "risk", 3), ("Learned rule, tighter limit", 0.216, "0.216", "risk", 3), ("Shield, new homes", 0.0005, "0.000", "ok", 4)], 0.25, unit="", wlabel=320),
    cards([("Governed controller", "learned constraints for the network + comfort shield for each home", 5, "key")], cols=1),
    ratio="1.5fr 1fr"))

scene(4, "Real data: 5,402 London households", [
    "So far the homes were simulated.",
    "In month six, real smart meter data from five thousand four hundred and two London homes was added.",
    "Real homes turned out to be more alike than the model assumed.",
    "And the real evening peak is a long flat plateau, not a sharp spike.",
    "On real homes, violations are still zero, but the peak cut is eleven and a half percent, below the target.",
], split(
    bars([("Low income, real", 9.6, "9.6 kWh/day", "", 3), ("Middle income, real", 11.7, "11.7", "", 3), ("High income, real", 13.8, "13.8", "", 3)], 15, wlabel=250),
    stack(big("11.5 %", "peak cut on real London homes", 5, "risk"), note("Zero violations. The 15 % target is not reached on real data. This is reported as a finding.", 5)),
    ratio="1.3fr 1fr"))

scene(4, "Stress tests: heat wave, lost signals, broken lines", [
    "The controller was also pushed hard.",
    "In a heat wave, demand rises by thirty percent.",
    "In another test, the price and network signals are lost in sixty percent of hours.",
    "Even then, the peak cut stays near fifteen percent, and comfort violations stay close to zero.",
    "Overloaded wires appear in extreme cases for every controller, even with no control, so that is a planning issue.",
], cards([
    ("Heat wave", "demand × 1.3. Comfort stays protected.", 2),
    ("Signals lost", "60 % of broadcasts missing: 14.7 % peak cut, 0.006 comfort violations", 4, "key"),
    ("Line outage", "one wire removed at a time. Overloads are the same with or without control.", 5),
], cols=3))

scene(4, "Scale test: a network of 118 buses and 60 agents", [
    "Does this work on a bigger network?",
    "The system was moved to a standard network with one hundred and eighteen buses and sixty agents.",
    "The shielded learner again cut the peak by fifteen percent with zero violations.",
    "This is one training run only, so it is shown as a demonstration, not as proof.",
    "A solver error that first gave wrong overload numbers was found, corrected and documented.",
], split(
    stack(big("118 · 60", "buses · agents: more than four times larger", 2, ""), big("15.3 %", "peak cut, zero violations, one run", 3)),
    cards([("Honest correction", "A fast solver disagreed with the reference on this network. All 118-bus results were recomputed with a validated solver.", 5, "key")], cols=1),
    ratio="1.1fr 1fr"))

# ---- Part 5: privacy
scene(5, "Electricity data is personal", [
    "Phase three begins with privacy.",
    "A record of electricity use, hour by hour, shows when people wake up, cook, leave and sleep.",
    "Until now, training happened in one central place that saw every home.",
    "The proposal demands that raw data stays in the home.",
], cards([
    ("What a load curve reveals", "when you are home, when you sleep, what appliances you own", 2, "risk"),
    ("Before", "one central trainer sees every home's data", 3),
    ("Required", "raw data never leaves the home", 4, "key"),
], cols=3))

scene(5, "Federated learning: the data stays, only lessons travel", [
    "The answer is federated learning.",
    "Each home trains a copy of the controller on its own data.",
    "It then sends only the small changes to the model, never the data itself.",
    "A central aggregator averages these changes.",
    "The improved model is sent back to everyone, and the round repeats.",
], svg_fed())

scene(5, "Federation costs about one point of peak reduction", [
    "What does this cost?",
    "Central training of the same model reaches sixteen percent.",
    "Federated training reaches fifteen percent.",
    "So keeping data at home costs about one percentage point.",
    "Fairness and safety do not change at all.",
], bars([
    ("Central training", 15.97, "15.97 %", "", 2),
    ("Federated training", 15.04, "15.04 %", "key", 3),
], 18, target=(15, "target 15 %"), wlabel=300) + split(
    big("−0.93", "points of peak reduction", 4, "risk"), big("0.000", "violating hours, unchanged", 5, "ok"), ratio="1fr 1fr"))

scene(5, "But model updates can still leak. Differential privacy adds a guarantee.", [
    "There is a catch, because even model updates can leak information.",
    "Differential privacy closes that gap in two steps.",
    "First, the influence of any single day of data is limited.",
    "Second, random noise is added before anything leaves the home.",
    "The strength of the protection is a number called epsilon, and smaller means more private.",
], svg_dp())

scene(5, "Getting private training to learn at all took twelve trial runs", [
    "Adding noise almost stopped the learning at first.",
    "Twelve short trial runs were needed to find a setting that works.",
    "Small learning steps were drowned by the noise, and very large steps made the controller unstable.",
    "A medium step, a smaller model and more days of data per round finally learned.",
], cards([
    ("Step too small", "the noise drowns the signal: no learning", 3, "risk"),
    ("Step too large", "the controller becomes unstable", 3, "risk"),
    ("What worked", "medium step, smaller model, 128 household-days per round", 4, "ok"),
], cols=3) + note("12 pilot runs are listed in the month-seven log, including the ones that failed.", 2))

scene(5, "More privacy, less performance: the trade-off curve", [
    "Privacy is not free, and the research measured the price.",
    "With weak privacy, at epsilon eight, the peak cut is almost unchanged.",
    "At epsilon three it is still close.",
    "At the target of epsilon one, it drops to about thirteen and a half percent.",
    "So at the required privacy level, the fifteen percent target was missed.",
], bars([
    ("No noise", 15.04, "15.0 %", "dim", 1),
    ("epsilon 8", 14.94, "14.9 %", "", 2),
    ("epsilon 3", 14.73, "14.7 %", "", 3),
    ("epsilon 1 (target)", 13.36, "13.4 %", "risk", 4),
    ("epsilon 0.5", 13.90, "13.9 %", "", 4),
], 18, target=(15, "target 15 %"), wlabel=280) + note("Fairness stays at 0.95 or higher and violations stay at zero at every privacy level.", 5, "ok"))

scene(5, "Three attempts to close the gap. One worked.", [
    "Three remedies were tried, and none of them weakens privacy.",
    "Shrinking the learning step over time made it worse.",
    "Using twice as much data per round helped a little.",
    "The third idea was to first train on public, artificial households, and only then fine tune on the private ones.",
    "That reached fifteen point one percent, so every target was met together.",
], bars([
    ("epsilon 1, first attempt", 13.36, "13.4 %", "dim", 1),
    ("+ shrinking step", 12.40, "12.4 %", "risk", 2),
    ("+ more data per round", 14.19, "14.2 %", "", 3),
    ("Public pre-training, then private", 15.07, "15.07 %", "key", 5),
], 18, target=(15, "target 15 %"), wlabel=400))

scene(5, "The surprise: the public model alone is just as good", [
    "A careful experiment needs a control.",
    "So the public model was tested on the private homes without any private training at all.",
    "It reached fifteen and a quarter percent.",
    "The same happened on real London homes.",
    "The private data added nothing measurable, which means the strongest privacy option may be to never use private data for training.",
], bars([
    ("Public model only, no private data", 15.25, "15.25 %", "key", 3),
    ("Public, then private at epsilon 1", 15.07, "15.07 %", "", 3),
    ("London: public model only", 11.10, "11.10 %", "key", 4),
    ("London: public, then private", 11.07, "11.07 %", "", 4),
    ("London: federated on real data", 10.69, "10.69 %", "dim", 4),
], 18, wlabel=420) + note("A model trained only on artificial households transfers to homes it has never seen.", 5, "ok"))

scene(5, "Attacks: what a curious aggregator could learn", [
    "A privacy claim should be attacked, so three attacks were run.",
    "Without noise, the aggregator can tell which home sent an update, every single time.",
    "It can also read the income group of that home with certainty.",
    "At epsilon one, both attacks fall to the level of guessing.",
    "The strongest attack, which tries to detect one specific day of data, drops from certain to barely better than a coin flip.",
], bars([
    ("Identify the home, no noise", 100, "100 %", "risk", 2),
    ("Identify the home, epsilon 1", 9.5, "10 %  (chance 7 %)", "ok", 4),
    ("Read income group, no noise", 100, "100 %", "risk", 3),
    ("Read income group, epsilon 1", 37.5, "38 %  (chance 36 %)", "ok", 4),
    ("Detect one day, no noise", 100, "certain", "risk", 5),
    ("Detect one day, epsilon 1", 54, "0.54  (0.50 = coin flip)", "ok", 5),
], 100, wlabel=350, wval=300))

scene(5, "Honest limits of the privacy result", [
    "Three limits are stated openly.",
    "The guarantee covers one home for one day.",
    "A home that takes part in every round uses up a much larger total budget, about twenty-one.",
    "The simulator has no information about who is at home, so an occupancy attack could not be run.",
    "And each setting was trained only three times.",
], cards([
    ("One day at a time", "epsilon 1 protects one household-day. Over all 195 rounds the total is about 21.", 3, "risk"),
    ("No occupancy data", "the planned occupancy attack was replaced by the three attacks shown.", 4),
    ("Three runs each", "more repetitions would narrow the uncertainty.", 5),
], cols=3))

# ---- Part 6: explainability
scene(6, "Every decision should come with a reason", [
    "The last finished part is explainability.",
    "When the controller reduces the load of a home, that household deserves a reason.",
    "The method is based on Shapley values.",
    "It treats the fifteen inputs like players in a team, and gives each a fair share of the credit for the decision.",
], chips() + note("Each input gets a fair share of the credit for the decision. The top five are marked.", 4) + note("One explanation takes about one second. A faster version takes two hundredths of a second.", 4))

scene(6, "Five checks before any explanation is trusted", [
    "Explanation methods can be wrong, so five checks were run first.",
    "The shares must add up exactly to the decision.",
    "Actions blocked by the shield must get no credit.",
    "The results must agree with a well known software library.",
    "And an untrained controller must give different explanations than the trained one, and all five checks passed.",
], cards([
    ("Adds up", "shares sum to the decision", 2, "ok"),
    ("Shield", "blocked actions get zero", 3, "ok"),
    ("Library", "matches the SHAP library, 0.98", 4, "ok"),
    ("Scrambled model", "gives different reasons", 5, "ok"),
    ("Direction", "price up means more reduction", 5, "ok"),
], cols=5))

scene(6, "What drives the controller: price, own load and sunshine", [
    "So what does the governed controller actually listen to?",
    "The current price matters most.",
    "Next come the home's own load, and how much solar power is available.",
    "The directions make sense: a high price pushes toward more reduction, and plenty of sunshine pushes toward less.",
    "The controller learned sensible behaviour, and now that can be shown.",
], bars([
    ("Price now", 7.5, "7.5 points", "key", 2),
    ("Own inflexible load", 5.5, "5.5", "", 3),
    ("Own flexible load", 5.4, "5.4", "", 3),
    ("Solar availability", 5.4, "5.4", "", 3),
    ("Area load", 3.9, "3.9", "dim", 4),
    ("Income group", 3.0, "3.0", "dim", 4),
], 9, wlabel=300))

scene(6, "Are the explanations true? Five reasons reproduce 94 % of decisions", [
    "An explanation is only useful if it is faithful.",
    "The test is strict.",
    "Keep only the five most important inputs, hide the other ten, and see whether the controller makes the same choice.",
    "It does, in ninety-four percent of decisions, which is above the ninety percent target.",
    "For unusual decisions the figure is eighty-seven percent, so those need a longer explanation.",
], split(
    chips(fade_beat=3),
    stack(big("94.3 %", "same decision from the top 5 inputs", 4), big("87.1 %", "on unusual decisions: below target", 5, "risk")),
    ratio="1.7fr 1fr"))

scene(6, "Two faster explainers were compared with the exact one", [
    "Exact explanations take about a second each.",
    "For live use, two faster methods were compared.",
    "The first, called Kernel Shap, is fifty times faster and almost as faithful.",
    "The second, called Lime, is fast too, but it often names different reasons.",
    "So Kernel Shap is the candidate for real time explanations.",
], cards([
    ("Exact Shapley", "the reference. About 1 second. Always the same answer.", 1),
    ("KernelSHAP", "0.02 seconds. Within 2 points of the exact fidelity. Top three agree 86 %.", 3, "key"),
    ("LIME", "0.01 seconds. Top three agree with the exact method only 53–62 % of the time.", 4, "risk"),
], cols=3))

scene(6, "The explanations exposed how fairness really works", [
    "The explanations also revealed something unexpected.",
    "The controller uses the income group of a home directly.",
    "It hardly looks at the signal that tracks how much burden a home has carried so far.",
    "So fairness comes from treating groups differently by design, not from reacting to burden.",
    "That is exactly what an audit should surface, and it is now a question for the supervisors.",
], bars([
    ("Income group", 3.0, "3.0 points", "key", 2),
    ("Household identity", 2.8, "2.8", "key", 2),
    ("Own burden so far", 0.7, "0.7", "dim", 3),
    ("Burden vs average", 0.2, "0.2", "dim", 3),
], 4, wlabel=300) + note("Audit finding: fairness is reached through group-based behaviour.", 4, "risk"))

scene(6, "What a household would read", [
    "Here is a real explanation produced by the system.",
    "It states the action, compares it with a typical hour, and names the main reasons.",
    "It also says when the comfort shield limited the choice.",
    "Plain wording for households is the next task in this part.",
], '<blockquote class="quote r b1">“Curtailment level 3 of 4, which is 45 % of flexible load. Main drivers: area load is high <b>+14 points</b>, this household <b>+9</b>, little solar available <b>+8</b>.”</blockquote>'
   + cards([("Action", "what was done, in numbers", 2), ("Reasons", "the top drivers, with their weight", 2, "key"), ("Shield", "named when it limited the choice", 3)], cols=3))

# ---- Part 7: wrap
scene(7, "Scoreboard against the proposal", [
    "Let us compare the results with the promises of the proposal.",
    "Peak reduction, fairness and safety are met together on the reference population.",
    "Privacy is met with public pre training, with the limits I described.",
    "Explanation quality is met overall.",
    "Renewable energy use and the audit log are still to come, and frequency control is outside the scope.",
], '<div class="score">'
   + "".join(f'<div class="srow r b{b} {k}"><span class="st">{st}</span><span class="tg">{tg}</span><span class="vl">{vl}</span></div>' for tg, vl, st, k, b in [
       ("Peak at least 15 % lower", "15.24 %", "met", "ok", 2),
       ("Fairness, Jain 0.85 or higher", "0.969", "met", "ok", 2),
       ("Zero safety violations", "0.000", "met", "ok", 2),
       ("Privacy, epsilon at most 1", "15.07 % at epsilon 1", "met, with limits", "warn", 3),
       ("Explanations right 90 % or more", "94.3 %", "met overall", "warn", 4),
       ("Renewable use + 10 %", "not yet", "open", "dim", 5),
       ("Every decision logged", "month 9", "open", "dim", 5),
   ]) + "</div>")

scene(7, "The evidence behind the numbers", [
    "Every number in this video can be reproduced.",
    "There are one hundred and fifty-two logged training runs.",
    "Seventy-eight automatic tests check the code.",
    "One command re runs the whole study.",
    "And five thesis chapters are already in draft.",
], split(
    stack(big("152", "training runs, logged with settings and seeds", 2, ""), big("78", "automated tests, all passing", 3, "")),
    stack(big("1", "command reproduces every stage", 4, ""), big("5", "thesis chapters in draft", 5, "")),
    ratio="1fr 1fr"))

scene(7, "What is not finished, stated plainly", [
    "Some things are not done, and it is better to say so.",
    "On real London homes the peak cut is eleven percent, not fifteen.",
    "The larger network was tested only once.",
    "Privacy and explanation results rest on a small number of training runs.",
    "And several decisions are waiting for the supervisors, including the sign off for phase two.",
], cards([
    ("Real data", "11.5 % peak cut on London homes, below target", 2, "risk"),
    ("Scale", "118-bus result is one run", 3),
    ("Repetitions", "three runs per privacy setting, one per explanation study", 4),
    ("Decisions", "fairness definition, privacy wording, group-based control, phase-two sign-off", 5, "key"),
], cols=4))

scene(7, "The next four months", [
    "What comes next?",
    "January completes the explanations, with plain wording and a live version.",
    "February builds the audit log and a runtime guardrail with a human override.",
    "March and April join everything into one pipeline and map it to the European A I Act.",
    "May is for the final thesis and the defence.",
], svg_timeline().replace("107 of 180 planned tasks done", "next: explanations, audit log, integration, thesis"))

scene(7, "One sentence to remember", [
    "If you remember one thing, let it be this.",
    "A learning controller can lower the evening peak by fifteen percent while staying safe, fair, private and explainable.",
    "And the hardest lessons were not about clever algorithms.",
    "They were about measuring the right thing, testing on homes the system had never seen, and reporting what did not work.",
    "Thank you for watching.",
], '<div class="final"><p class="r b2">Lower the peak by <b>15 %</b></p><p class="r b2">with <b>zero</b> violations, fairness <b>0.97</b>,</p><p class="r b2">privacy at <b>epsilon 1</b>, and reasons that hold <b>94 %</b> of the time.</p>'
   '<p class="small r b4">Measure the right thing · test on unseen homes · report what failed</p></div>', hold=2.5)

# ------------------------------------------------------------------ page
CSS = """
:root{--bg:#0f1620;--sf:#17212e;--tx:#e9eef3;--dim:#9db0c2;--bd:#2c3c4e;--bdb:#4a6078;--ac:#f2b33d;--ok:#5fd0a0;--risk:#ff8170;--bar:#5d7c98}
*{box-sizing:border-box}
body{position:relative;width:1280px;height:720px;overflow:hidden;margin:0;background:var(--bg);color:var(--tx);font-family:'IBM Plex Sans',sans-serif;font-size:24px;line-height:1.35}
body::before{content:"";position:absolute;inset:-48px;background-image:linear-gradient(var(--bd) 1px,transparent 1px),linear-gradient(90deg,var(--bd) 1px,transparent 1px);background-size:48px 48px;opacity:.28;animation:pan 40s linear infinite}
@keyframes pan{to{transform:translate(48px,48px)}}
section[data-say]{position:absolute;inset:0;display:none;padding:44px 64px 118px;grid-template-rows:auto auto 1fr;gap:6px}
section[data-beat],section[data-was]{display:grid}
section[data-was]{z-index:2;animation:leave .5s forwards;background:var(--bg)}
@keyframes leave{to{opacity:0}}
.kick{font-family:'IBM Plex Mono',monospace;font-size:16px;letter-spacing:.08em;text-transform:uppercase;color:var(--ac);display:flex;justify-content:space-between}
.kick span:last-child{color:var(--dim)}
h2{font-family:'Fraunces',serif;font-weight:600;font-size:44px;line-height:1.12;margin:4px 0 14px;max-width:1120px;letter-spacing:-.01em}
.vis{min-height:0;display:flex;flex-direction:column;justify-content:center;gap:18px}
.prog{position:absolute;left:0;top:0;height:5px;background:var(--ac);z-index:3}
.r{opacity:0;transform:translateY(14px);transition:opacity .7s ease,transform .7s ease}
.b0{opacity:1;transform:none}
.d{stroke-dasharray:1;stroke-dashoffset:1;transition:stroke-dashoffset 1.5s ease}
.fill{display:block;height:100%;transform:scaleX(0);transform-origin:left;transition:transform 1.2s ease .2s;background:var(--bar);border-radius:3px}
BEATS
.bars{position:relative;display:grid;gap:13px;width:100%}
.row{display:grid;grid-template-columns:var(--wl) 1fr var(--wv);gap:16px;align-items:center}
.row .lab{font-size:22px;color:var(--tx)}
.row .track{height:34px;background:rgba(255,255,255,.04);border-radius:3px}
.row .val{font-size:22px;font-variant-numeric:tabular-nums;font-weight:600;white-space:nowrap}
.row.key .fill{background:var(--ac)}.row.key .val{color:var(--ac)}
.row.ok .fill{background:var(--ok)}.row.ok .val{color:var(--ok)}
.row.risk .fill{background:var(--risk)}.row.risk .val{color:var(--risk)}
.row.dim .fill{background:#3d5066}.row.dim .lab{color:var(--dim)}
.tgt{position:absolute;top:-6px;bottom:-6px;width:0;border-left:2px dashed var(--bdb);z-index:1}
.tgt span{position:absolute;top:-24px;left:6px;font:15px 'IBM Plex Mono',monospace;color:var(--dim);white-space:nowrap}
.cards{display:grid;gap:0;border-top:1px solid var(--bdb);border-left:1px solid var(--bd)}
.card{padding:18px 22px;border-right:1px solid var(--bd);border-bottom:1px solid var(--bd);background:rgba(23,33,46,.72)}
.card h3{margin:0 0 6px;font:600 26px 'IBM Plex Sans',sans-serif}
.card p{margin:0;font-size:24px;color:var(--dim)}
.card.key h3{color:var(--ac)}.card.risk h3{color:var(--risk)}.card.ok h3{color:var(--ok)}
.big .n{font:600 72px/1 'Fraunces',serif;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.big .l{font-size:24px;color:var(--dim);margin-top:6px;max-width:460px}
.big.key .n{color:var(--ac)}.big.risk .n{color:var(--risk)}.big.ok .n{color:var(--ok)}
.split{display:grid;gap:44px;align-items:center}
.stack{display:grid;gap:26px}
.note{margin:0;font-size:24px;color:var(--dim);max-width:1000px}
.note.ok{color:var(--ok)}.note.risk{color:var(--risk)}
.flow{display:flex;align-items:center;gap:10px}
.node{flex:1;border:1.5px solid var(--bdb);background:var(--sf);border-radius:6px;padding:18px 16px;text-align:left}
.node b{display:block;font-size:26px}.node span{font-size:20px;color:var(--dim)}
.node.key{border-color:var(--ac);box-shadow:0 0 0 4px rgba(242,179,61,.14)}
.arrow{flex:0 0 190px;text-align:center}
.arrow span{display:block;font:17px 'IBM Plex Mono',monospace;color:var(--dim);margin-bottom:6px}
.arrow i{display:block;height:2px;background:var(--bdb);position:relative}
.arrow i::after{content:"";position:absolute;right:-1px;top:-6px;border:7px solid transparent;border-left-color:var(--bdb)}
.fig{width:100%;height:auto;max-height:350px}
.fig text{font-family:'IBM Plex Sans',sans-serif;fill:var(--dim);font-size:20px}
.fig .lbl{font-size:20px}.fig .mid{text-anchor:middle}.fig .mid2{text-anchor:middle;font-size:20px}
.fig .hot{fill:var(--ac);font-size:24px;font-weight:600}.fig .ok{fill:var(--ok);font-size:22px;font-weight:600}.fig .risk{fill:var(--risk);font-size:22px;font-weight:600}
.fig .big2{font-size:34px;font-family:'Fraunces',serif}
.ax{stroke:var(--bdb);stroke-width:1.5}.tick text{text-anchor:middle;font-size:17px}
.line{fill:none;stroke:var(--tx);stroke-width:3}.shaved{fill:none;stroke:var(--ok);stroke-width:3.5}
.dim{stroke:var(--ac);stroke-width:2}.band{fill:rgba(242,179,61,.10)}.cap{stroke:var(--risk);stroke-width:1.5;stroke-dasharray:8 6}
.wire{stroke:var(--bdb);stroke-width:2}.bus{fill:var(--sf);stroke:var(--tx);stroke-width:1.75}.busn{text-anchor:middle;font-size:15px !important;fill:var(--tx) !important}
.house{fill:none;stroke:var(--ac);stroke-width:1.75}.house2{fill:var(--sf);stroke:var(--bdb);stroke-width:1.75}
.eq{fill:var(--ok)}.uneq{fill:var(--risk)}
.lvl{fill:var(--sf);stroke:var(--bdb);stroke-width:1.5}.lvn{text-anchor:middle;font-size:40px !important;fill:var(--tx) !important;font-family:'Fraunces',serif !important}
.blocked{fill:rgba(255,129,112,.12);stroke:var(--risk);stroke-width:2}.cross{stroke:var(--risk);stroke-width:3}.used{fill:var(--ac)}
.srv{fill:var(--sf);stroke:var(--ac);stroke-width:2}.nodeT{text-anchor:middle;font-size:26px !important;fill:var(--tx) !important;font-weight:600}
.data{fill:var(--ok)}.upd{stroke:var(--ac);stroke-width:2.5}
.mdone{fill:rgba(95,208,160,.16);stroke:var(--ok);stroke-width:1.75}.mpart{fill:rgba(242,179,61,.18);stroke:var(--ac);stroke-width:2.5}.mnext{fill:none;stroke:var(--bdb);stroke-width:1.5;stroke-dasharray:6 5}
.mn{text-anchor:middle;font-size:24px !important;fill:var(--tx) !important;font-weight:600}.mt{text-anchor:middle;font-size:15px !important}
.ph{stroke:var(--bdb);stroke-width:2}.ptr{stroke:var(--ac);stroke-width:2.5}
.vec{stroke:var(--risk);stroke-width:3}.vecok{stroke:var(--ok);stroke-width:4}.dot{fill:var(--tx)}.clipc{fill:none;stroke:var(--ac);stroke-width:2;stroke-dasharray:7 6}
.noise circle{fill:var(--dim);animation:jit 2.4s ease-in-out infinite alternate}.noise circle:nth-child(odd){animation-duration:3.1s}
@keyframes jit{to{transform:translate(9px,-7px)}}
.chip{fill:var(--sf);stroke:var(--bd);stroke-width:1.5}.chipk{fill:rgba(242,179,61,.16);stroke:var(--ac);stroke-width:2}
.chipt{text-anchor:middle;font-size:19px !important;fill:var(--tx) !important}
.fade{transition:opacity .9s}
.chips{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.chipx{border:1.5px solid var(--bd);background:var(--sf);border-radius:6px;padding:12px 8px;font-size:19px;text-align:center;min-height:70px;display:flex;align-items:center;justify-content:center;line-height:1.15}
.chipx.k{border-color:var(--ac);background:rgba(242,179,61,.16)}
.quote{margin:0;padding:22px 28px;border:1.5px solid var(--bdb);border-radius:6px;background:var(--sf);font:400 30px/1.35 'Fraunces',serif}
.quote b{color:var(--ac)}
.score{display:grid;gap:0;border-top:1px solid var(--bdb)}
.srow{display:grid;grid-template-columns:230px 1fr 330px;gap:18px;padding:9px 6px;border-bottom:1px solid var(--bd);align-items:center;font-size:24px}
.srow .st{font:600 17px 'IBM Plex Mono',monospace;text-transform:uppercase;letter-spacing:.05em}
.srow .vl{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
.srow.ok .st{color:var(--ok)}.srow.ok .st::before{content:"● "}
.srow.warn .st{color:var(--ac)}.srow.warn .st::before{content:"◐ "}
.srow.dim .st,.srow.dim .vl{color:var(--dim)}.srow.dim .st::before{content:"○ "}
.final p{font:600 50px/1.2 'Fraunces',serif;margin:0 0 6px}.final b{color:var(--ac)}
.final .small{font:400 24px 'IBM Plex Mono',monospace;color:var(--dim);margin-top:30px}
.title h2{font-size:56px}
.tight .fig{max-height:300px}
p.ve-caption{position:absolute;left:64px !important;right:64px !important;bottom:26px;margin:0;transform:none !important;width:auto !important;max-width:none !important;z-index:5;font:500 26px/1.3 'IBM Plex Sans',sans-serif;color:var(--tx);text-align:center;text-shadow:0 2px 6px #000;background:rgba(10,15,22,.72);padding:10px 18px;border-radius:6px}
"""


def build() -> str:
    beats = []
    for n in range(1, 7):
        beats.append(f'[data-beat~="{n}"] .r.b{n}{{opacity:1;transform:none}}')
        beats.append(f'[data-beat~="{n}"] .d.b{n}{{stroke-dashoffset:0}}')
        beats.append(f'[data-beat~="{n}"] .b{n} .fill{{transform:scaleX(1)}}')
        beats.append(f'[data-beat~="{n}"] .r.fade.b{n}{{opacity:.22}}')
    css = CSS.replace("BEATS", "\n".join(beats))
    total = len(SCENES)
    out = [
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>GovGridMARL research story</title>',
        '<link rel="preconnect" href="https://fonts.googleapis.com">',
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">',
        f"<style>{css}</style></head><body>",
    ]
    for i, s in enumerate(SCENES):
        say = html.escape(" ".join(s["say"]), quote=True)
        out.append(
            f'<section data-say="{say}" data-hold="{s["hold"]}" class="{s["cls"]}">'
            f'<div class="prog" style="width:{100 * (i + 1) / total:.2f}%"></div>'
            f'<div class="kick"><span>{PARTS[s["part"]]}</span><span>{i + 1} / {total}</span></div>'
            f'<h2>{s["title"]}</h2><div class="vis">{s["vis"]}</div></section>'
        )
    out.append("</body></html>")
    return "\n".join(out)


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
    words = sum(len(" ".join(s["say"]).split()) for s in SCENES)
    sents = sum(len(s["say"]) for s in SCENES)
    print(f"wrote {OUT.name}: {len(SCENES)} scenes, {sents} sentences, {words} words")
