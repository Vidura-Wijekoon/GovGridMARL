"""Second narrated video: datasets, power-system equations, ML/AI methods used and planned.

Reuses the helpers and the look of build_deck.py. Output: govgridmarl_methods.html

    python docs/video/build_methods_deck.py
"""

from __future__ import annotations

from pathlib import Path

import build_deck as B
from build_deck import bars, big, cards, flow, note, split, stack

B.SCENES.clear()
B.PARTS[:] = [
    "Start",
    "1 · Data",
    "2 · Power system",
    "3 · Learning",
    "4 · Fairness and safety",
    "5 · Privacy",
    "6 · Explanations and evidence",
    "7 · Methods still to come",
]
OUT = Path(__file__).with_name("govgridmarl_methods.html")
scene = B.scene

B.CSS += """
.eq{font:400 34px/1.5 'Fraunces',serif;padding:18px 26px;border:1.5px solid var(--bdb);border-radius:6px;background:var(--sf);letter-spacing:.01em}
.eq i{font-style:italic}.eq b{color:var(--ac);font-weight:600}.eq sub,.eq sup{font-size:.6em}
.eq.sm{font-size:28px}
.legend{display:grid;grid-template-columns:repeat(var(--c,3),1fr);gap:10px 26px;font-size:22px;color:var(--dim)}
.legend b{color:var(--tx);font-family:'Fraunces',serif;font-weight:600;font-size:26px;margin-right:8px}
.layers{display:grid;gap:8px}
.layer{display:grid;grid-template-columns:250px 1fr;gap:18px;align-items:center;padding:12px 18px;border:1.5px solid var(--bd);border-radius:6px;background:rgba(23,33,46,.72)}
.layer b{font-size:25px}.layer span{font-size:22px;color:var(--dim)}
.layer.key{border-color:var(--ac)}.layer.key b{color:var(--ac)}
.chain{display:flex;gap:0;align-items:stretch}
.blk{flex:1;border:1.5px solid var(--bdb);background:var(--sf);border-radius:6px;padding:14px 14px;font-size:19px;color:var(--dim)}
.blk b{display:block;color:var(--tx);font-size:23px;margin-bottom:4px}.blk code{font:17px 'IBM Plex Mono',monospace;color:var(--ac)}
.lnk{flex:0 0 46px;position:relative}.lnk::before{content:"";position:absolute;left:4px;right:4px;top:50%;height:2px;background:var(--ac)}
"""


def eq(html, beat=1, cls=""):
    return f'<div class="eq r b{beat} {cls}">{html}</div>'


def legend(items, beat=2, cols=3):
    return f'<div class="legend r b{beat}" style="--c:{cols}">' + "".join(f"<div><b>{k}</b>{v}</div>" for k, v in items) + "</div>"


def layers(items):
    return '<div class="layers">' + "".join(f'<div class="layer r b{b} {k}"><b>{t}</b><span>{x}</span></div>' for t, x, b, k in items) + "</div>"


def chain(blocks, beat0=1):
    out = ['<div class="chain">']
    for i, (t, x, h) in enumerate(blocks):
        if i:
            out.append(f'<div class="lnk r b{beat0 + i}"></div>')
        out.append(f'<div class="blk r b{beat0 + i}"><b>{t}</b>{x}<br><code>{h}</code></div>')
    out.append("</div>")
    return "".join(out)


def svg_nr():
    return """
<svg viewBox="0 0 1152 330" class="fig">
  <g class="r b1"><rect x="30" y="110" width="230" height="110" rx="6" class="lvl"/><text x="145" y="155" class="nodeT">Guess</text><text x="145" y="190" class="lbl mid">all voltages = 1</text></g>
  <g class="r b2"><line x1="260" y1="165" x2="330" y2="165" class="upd"/><rect x="330" y="110" width="230" height="110" rx="6" class="lvl"/><text x="445" y="155" class="nodeT">Mismatch</text><text x="445" y="190" class="lbl mid">power in − power out</text></g>
  <g class="r b3"><line x1="560" y1="165" x2="630" y2="165" class="upd"/><rect x="630" y="110" width="230" height="110" rx="6" class="srv"/><text x="745" y="155" class="nodeT">Jacobian</text><text x="745" y="190" class="lbl mid">slopes of all equations</text></g>
  <g class="r b4"><line x1="860" y1="165" x2="930" y2="165" class="upd"/><rect x="930" y="110" width="200" height="110" rx="6" class="lvl"/><text x="1030" y="155" class="nodeT">Correct</text><text x="1030" y="190" class="lbl mid">voltages, angles</text>
     <path d="M1030,220 C1030,300 445,300 445,224" fill="none" class="upd"/><text x="640" y="322" class="hot">repeat: 3 rounds are enough</text></g>
  <g class="r b5"><text x="30" y="60" class="ok">final mismatch below 0.00000002 MW</text></g>
</svg>"""


def svg_split():
    return """
<svg viewBox="0 0 1152 300" class="fig">
  <g class="r b1"><rect x="30" y="60" width="520" height="70" rx="6" class="mdone"/><text x="290" y="104" class="nodeT">training: new random days each round</text></g>
  <g class="r b2"><rect x="580" y="60" width="300" height="70" rx="6" class="mpart"/><text x="730" y="104" class="nodeT">20 test days, fixed</text></g>
  <g class="r b3"><rect x="910" y="60" width="212" height="70" rx="6" class="mnext"/><text x="1016" y="104" class="nodeT">stress days</text></g>
  <g class="r b4"><rect x="30" y="180" width="520" height="70" rx="6" class="lvl"/><text x="290" y="224" class="nodeT">public: synthetic population 0</text>
     <rect x="580" y="180" width="542" height="70" rx="6" class="srv"/><text x="851" y="224" class="nodeT">private: population 42, London</text></g>
</svg>"""


T = B.svg_timeline

# =============================================================== Start
scene(0, "The methods behind the project, layer by layer", [
    "This video explains how the project works on the inside.",
    "Think of it as five layers stacked on top of each other.",
    "At the bottom is the data about homes and about the network.",
    "Above that sit the physics equations of the power system.",
    "Then come the learning agents, the governance methods around them, and finally the way results are tested.",
], layers([
    ("5 · Evidence", "test days, repetitions, statistics, reproducible runs", 5, ""),
    ("4 · Governance", "fairness, safety, privacy, explanations, audit", 5, ""),
    ("3 · Learning agents", "neural networks trained by reinforcement learning", 5, "key"),
    ("2 · Power system", "AC power-flow equations, solved every hour", 4, ""),
    ("1 · Data", "household load, real smart meters, network models, tariff, solar", 3, ""),
]), cls="title")

scene(0, "What you will see: data, equations, methods used, methods planned", [
    "The video has four goals.",
    "First, which datasets are used and why.",
    "Second, how the power system equations are solved.",
    "Third, every machine learning and artificial intelligence method used so far.",
    "And fourth, the methods planned from now until the end of the project.",
], cards([
    ("Datasets", "five sources: synthetic homes, London smart meters, a French house, two network models, tariff and solar", 2),
    ("Power system", "bus types, admittance matrix, power balance, Newton–Raphson", 3),
    ("Methods used", "PPO family, multi-objective and constrained learning, federated learning, differential privacy, Shapley values", 4, "key"),
    ("Methods planned", "audit log, guardrail, human override, integration, ablation", 5),
], cols=4))

# =============================================================== 1 Data
scene(1, "Five sources of data feed the simulation", [
    "Let us start with the data.",
    "The main training data is a synthetic population of households.",
    "Real smart meter data from London is used to check the results on real people.",
    "A detailed recording of one French house shows which part of the load is flexible.",
    "And two standard network models describe the wires, together with a price tariff and a solar curve.",
], cards([
    ("Synthetic households", "generated, calibrated to UK statistics. Main training data.", 2, "key"),
    ("Low Carbon London", "5,402 real homes, half-hourly smart meters", 3),
    ("UCI household", "one house in France, minute by minute, three sub-meters", 4),
    ("IEEE 14 and 118", "standard test networks used worldwide", 5),
    ("Tariff and solar", "three-level time-of-use price; clear-sky solar curve", 5),
    ("Ready, not yet used", "loaders for UK-DALE and REDD appliance data", 5),
], cols=3))

scene(1, "Synthetic households: generated, but tied to official statistics", [
    "Why generate households instead of only using real ones?",
    "Because generated data has no licence limits and no privacy risk, and experiments can be repeated exactly.",
    "The generator is tied to the official typical consumption values of the British energy regulator.",
    "Each home gets a daily curve with a morning and an evening peak, plus random variation between homes.",
    "Each home also gets a flexible share and a comfort limit that depend on its income group.",
], split(
    bars([("Low income", 1800, "1,800 kWh/year", "", 3), ("Middle income", 2700, "2,700 kWh/year", "", 3), ("High income", 4100, "4,100 kWh/year", "key", 3)], 4500, wlabel=190, wval=200),
    cards([("Daily shape", "two peaks: 7–9 am and 5–9 pm", 4), ("Comfort limit", "at most 30 %, 40 % or 50 % of flexible energy per day, by group", 5, "key")], cols=1),
    ratio="1.2fr 1fr"))

scene(1, "Low Carbon London: 5,402 real households", [
    "The real data comes from the Low Carbon London trial.",
    "It contains half hourly smart meter readings from five thousand four hundred and two homes.",
    "Each home carries a socio economic label, which is mapped to the three income groups.",
    "Winter weekdays are used, because that is when the evening peak is highest.",
    "Real groups differ less than the synthetic ones, and that is reported as a finding.",
], split(
    stack(big("5,402", "real homes, half-hourly readings", 2, ""), note("Groups from the ACORN classification: Adversity, Comfortable, Affluent.", 3)),
    bars([("Low income, real", 9.6, "9.6 kWh/day", "", 5), ("Middle income, real", 11.7, "11.7", "", 5), ("High income, real", 13.8, "13.8", "key", 5)], 15, wlabel=240),
    ratio="1fr 1.2fr"))

scene(1, "One French house shows which load is flexible", [
    "Smart meters give only the total use of a home.",
    "To know how much of that is flexible, a third dataset is used.",
    "It records one house in France for almost four years, minute by minute.",
    "Three sub meters separate the kitchen, the laundry, and the water heater with air conditioning.",
    "From these shares, the flexible part of each London home is estimated.",
], cards([
    ("Kitchen", "sub-meter 1: mostly cannot wait", 4),
    ("Laundry", "sub-meter 2: washing machine, dryer. Flexible.", 4, "key"),
    ("Water heater, air conditioning", "sub-meter 3: flexible", 4, "key"),
], cols=3) + note("UCI “Individual household electric power consumption”: about 2 million one-minute readings, 2006 to 2010.", 3))

scene(1, "From single homes to megawatts on the network", [
    "A single home is tiny compared with a power network.",
    "An average home uses about a third of a kilowatt, and almost one kilowatt at the evening peak.",
    "So each agent represents two thousand homes, which is about one point seven megawatts at the peak.",
    "All fourteen agents together reach twenty-three megawatts.",
    "That is about eight percent of the total load on the network, the rest is a fixed background.",
], bars([
    ("One home, evening peak", 0.00083, "0.83 kW", "dim", 2),
    ("One agent: 2,000 homes", 1.66, "1.66 MW", "", 3),
    ("All 14 agents", 23.2, "23.2 MW", "key", 4),
    ("Whole network at peak", 284, "284 MW", "dim", 5),
], 300, wlabel=330, wval=140) + note("Residential demand is about 8 % of the system peak, so results show what homes alone can do.", 5))

scene(1, "Training data and test data are kept apart", [
    "The data is split with care.",
    "Training uses new random days in every round.",
    "Testing always uses the same twenty days, which are never used for training.",
    "Stress tests add heat wave days and days with a broken line.",
    "And for privacy, one population is treated as public and another as private.",
], svg_split())

# =============================================================== 2 Power system
scene(2, "The network in numbers", [
    "Now the power system.",
    "The main test network has fourteen buses, which are the connection points.",
    "They are joined by fifteen lines and five transformers.",
    "At a normal moment the network carries two hundred and fifty-nine megawatts of load.",
    "It is a standard model that power engineers have used for decades, so results can be compared.",
], split(
    stack(big("14", "buses", 2, ""), big("20", "branches: 15 lines + 5 transformers", 3, "")),
    stack(big("259 MW", "normal load", 4), note("IEEE 14-bus test case. Base power 100 MVA, so 1 per unit = 100 MW.", 5)),
    ratio="1fr 1fr"))

scene(2, "Three kinds of bus, three kinds of known quantity", [
    "Every bus has four quantities: real power, reactive power, voltage size and voltage angle.",
    "At each bus, two are known and two must be calculated.",
    "One reference bus fixes the voltage and the angle, and supplies whatever power is missing.",
    "Four generator buses fix their real power and their voltage.",
    "The nine load buses fix the real and reactive power that the customers draw.",
], cards([
    ("1 slack bus", "known: voltage and angle. It balances the system.", 3, "key"),
    ("4 generator buses", "known: real power and voltage", 4),
    ("9 load buses", "known: real and reactive power drawn", 5),
], cols=3) + note("Unknowns: 13 angles + 11 voltage sizes = 24 numbers to find every hour.", 2))

scene(2, "The wires become one table: the admittance matrix", [
    "How are the wires described in mathematics?",
    "Every line and transformer has an admittance, which says how easily current flows through it.",
    "All of them are collected in one table, called the admittance matrix.",
    "The current flowing into each bus is this table multiplied by the voltages.",
    "The table has a real part called G and an imaginary part called B.",
], eq("<b>I</b> = <b>Y</b> · <b>V</b> &nbsp;&nbsp;&nbsp; with &nbsp;&nbsp; <b>Y</b> = <i>G</i> + j<i>B</i>", 4)
   + legend([("I", "current injected at each bus"), ("V", "voltage at each bus"), ("Y", "14 × 14 admittance matrix"), ("G", "conductance: causes losses"), ("B", "susceptance: stores and returns energy"), ("j", "the imaginary unit")], 5, 3))

scene(2, "The power balance equations", [
    "The heart of the method is one rule.",
    "At every bus, the power that flows in must equal the power that flows out.",
    "The real power at a bus depends on its own voltage, on the voltages of its neighbours, and on the angles between them.",
    "A second equation of the same shape gives the reactive power.",
    "These equations contain sines and cosines, so they cannot be solved in one step.",
], eq("<i>P</i><sub>i</sub> = |<i>V</i><sub>i</sub>| Σ<sub>k</sub> |<i>V</i><sub>k</sub>| ( <i>G</i><sub>ik</sub> cos θ<sub>ik</sub> + <i>B</i><sub>ik</sub> sin θ<sub>ik</sub> )", 3, "sm")
   + eq("<i>Q</i><sub>i</sub> = |<i>V</i><sub>i</sub>| Σ<sub>k</sub> |<i>V</i><sub>k</sub>| ( <i>G</i><sub>ik</sub> sin θ<sub>ik</sub> − <i>B</i><sub>ik</sub> cos θ<sub>ik</sub> )", 4, "sm")
   + legend([("P, Q", "real and reactive power at bus i"), ("|V|", "voltage size"), ("θ<sub>ik</sub>", "angle difference between bus i and k")], 3, 3))

scene(2, "Newton–Raphson: guess, check, correct, repeat", [
    "The solution method is called Newton Raphson.",
    "It starts with a simple guess, where every voltage equals one.",
    "It checks how far the power balance is off, which is called the mismatch.",
    "It then uses the slopes of all equations, collected in the Jacobian matrix, to correct the guess.",
    "After only three rounds, the mismatch is practically zero.",
], svg_nr())

scene(2, "A check that the physics is right: the energy balance", [
    "How do we know the solution is correct?",
    "Generation must equal load plus losses.",
    "The generators supply two hundred and seventy-two megawatts.",
    "The load takes two hundred and fifty-nine, and thirteen are lost as heat in the wires.",
    "The two sides agree to eight decimal places.",
], bars([
    ("Generation", 272.39, "272.39 MW", "key", 3),
    ("Load", 259.00, "259.00 MW", "", 4),
    ("Losses in the wires", 13.39, "13.39 MW  (4.9 %)", "risk", 4),
], 300, wlabel=260, wval=230) + note("Generation − load − losses = 0.000000006 MW.", 5, "ok"))

scene(2, "Where the agents enter the equations", [
    "So where do the learning agents appear in this physics?",
    "They change the load at their bus.",
    "The load is the fixed background, plus the homes, minus what the agent curtails, plus what comes back later.",
    "Half of the curtailed energy returns over the next two hours.",
    "Reactive power follows the real power with a fixed power factor of zero point nine five.",
], eq("<i>P</i><sub>bus</sub> = background + homes − <b>curtailed</b> + rebound", 3, "sm")
   + eq("<i>Q</i><sub>bus</sub> = 0.329 · <i>P</i><sub>bus</sub> &nbsp;&nbsp; (power factor 0.95)", 5, "sm")
   + note("Curtailment levels 0 to 4 remove 0, 15, 30, 45 or 60 % of the flexible load in that hour.", 2))

scene(2, "The solution is checked against three limits", [
    "After each solution, three limits are checked.",
    "Every bus voltage must stay between ninety-five and one hundred and ten percent of its nominal value.",
    "Every line must stay below its rating, which is set at one and a half times its normal flow.",
    "And every home must stay inside its comfort budget.",
    "An hour in which any limit is broken counts as a violating hour.",
], cards([
    ("Voltage", "0.95 ≤ |V| ≤ 1.10 per unit", 2),
    ("Line loading", "flow ÷ rating ≤ 1, rating = 1.5 × normal flow", 3),
    ("Comfort", "curtailed ÷ flexible energy ≤ 30, 40 or 50 %", 4, "key"),
], cols=3) + note("Violating hours ÷ all hours = the safety number reported everywhere. Target: zero.", 5))

scene(2, "Three solvers, cross-checked", [
    "The same equations are solved by three different programs.",
    "A well known open source package is the reference.",
    "A fast program written in C plus plus is used for training, and solves the network in a tenth of a millisecond.",
    "A third solver was written for this project, and it matches the reference to seven decimal places.",
    "On the large network the fast solver disagreed, so only the validated one is used there.",
], cards([
    ("pandapower", "the reference. Used for analysis.", 2),
    ("LightSim2Grid", "fast C++ solver. 0.1 ms per solution on 14 buses.", 3),
    ("Own NumPy solver", "matches the reference to 0.0000001. Used on 118 buses.", 4, "key"),
], cols=3))

# =============================================================== 3 Learning
scene(3, "The decision problem as a game with rules", [
    "Now the learning side.",
    "The situation is described as a game played hour by hour.",
    "Each agent observes seventeen numbers and chooses one of five actions.",
    "All agents share a score for the peak and the cost, and each has its own comfort score.",
    "On top of the score, there are limits that must hold, which makes it a constrained game.",
], cards([
    ("Observation", "17 numbers per agent: time, price, solar, own load, network state, burden, income group", 3),
    ("Action", "5 curtailment levels", 3, "key"),
    ("Reward", "shared: peak and cost. Own: comfort.", 4),
    ("Constraints", "voltage, line loading, comfort, fairness", 5),
], cols=4) + note("Formal name: constrained multi-objective Markov game, with PettingZoo as the software interface.", 2))

scene(3, "The reward: how the score is calculated", [
    "The score an agent receives has four parts.",
    "The peak part rewards lowering the total load, and squares it, so busy hours count much more.",
    "The cost part follows the electricity bill.",
    "The comfort part punishes deep curtailment, and the fairness part punishes an uneven split.",
    "Doing nothing scores exactly zero, so any positive score means an improvement.",
], eq("<i>r</i> = <b>peak</b> − 0.5 · cost − 0.1 · discomfort − <i>w</i> · unfairness", 1, "sm")
   + eq("peak = ( <i>P</i><sub>no control</sub> / <i>P</i><sub>ref</sub> )<sup>2</sup> − ( <i>P</i><sub>with control</sub> / <i>P</i><sub>ref</sub> )<sup>2</sup>", 2, "sm")
   + note("This “difference reward” compares each hour with what would have happened without control.", 5))

scene(3, "The brain of an agent: two small neural networks", [
    "Each agent uses two small neural networks.",
    "The first is the actor, which turns the observation into probabilities for the five actions.",
    "The second is the critic, which estimates how good the current situation is.",
    "Both have two hidden layers with one hundred and twenty-eight units each.",
    "All agents share the same networks, and an identity input tells the network which agent is asking.",
], flow([
    ("node", "Input", "17 facts + agent identity", 1, ""),
    ("arrow", "2 layers × 128, tanh", 4),
    ("node", "Actor", "5 action probabilities", 2, "key"),
    ("arrow", "judged by", 3),
    ("node", "Critic", "1 number: expected score", 3, ""),
]) + note("Shared parameters: one network pair serves all 14 agents. The federated version uses 64 units.", 5))

scene(3, "PPO: improve the policy in small, safe steps", [
    "The learning algorithm is called proximal policy optimisation, or P P O.",
    "After collecting experience, it asks which actions turned out better than expected.",
    "It makes those actions more likely, and the worse ones less likely.",
    "The key idea is a limit on how much the behaviour may change in one update, here twenty percent.",
    "That limit keeps the learning stable.",
], eq("<i>L</i> = E [ min( <i>ρ</i> · <i>A</i> , clip( <i>ρ</i>, 0.8, 1.2 ) · <i>A</i> ) ]", 4, "sm")
   + legend([("ρ", "new probability ÷ old probability of the action"), ("A", "advantage: better or worse than expected"), ("clip", "keeps ρ between 0.8 and 1.2")], 4, 3))

scene(3, "The advantage: was this action better than expected?", [
    "The quantity called advantage deserves a closer look.",
    "The critic predicts the score before the action.",
    "After the action, the real score is compared with that prediction.",
    "Future scores count a little less than immediate ones, by a discount of zero point nine nine.",
    "A smoothing factor of zero point nine five balances between trusting the critic and trusting the data.",
], eq("<i>δ</i><sub>t</sub> = <i>r</i><sub>t</sub> + γ · <i>V</i>(next) − <i>V</i>(now)", 3, "sm")
   + eq("<i>A</i><sub>t</sub> = <i>δ</i><sub>t</sub> + (γλ) <i>δ</i><sub>t+1</sub> + (γλ)<sup>2</sup> <i>δ</i><sub>t+2</sub> + …", 5, "sm")
   + legend([("γ = 0.99", "discount of future scores"), ("λ = 0.95", "smoothing"), ("V", "the critic's estimate")], 4, 3))

scene(3, "Three versions of the same idea", [
    "Three versions of this algorithm were compared.",
    "In the centralised version, one network sees everything and decides for all.",
    "In the independent version, each agent's actor and critic see only its own data.",
    "In the third version, the actor sees only local data, but the critic sees the whole network during training.",
    "This third design is called centralised training with decentralised execution, and it became the main learner.",
], cards([
    ("PPO", "actor: global view. critic: global view.", 2),
    ("IPPO", "actor: local view. critic: local view. Needed later for privacy.", 3),
    ("MAPPO", "actor: local view. critic: global view, training only.", 4, "key"),
], cols=3))

scene(3, "The training loop in numbers", [
    "Here is what one training run looks like.",
    "Eight copies of the environment run side by side.",
    "Each collects four simulated days, and then the networks are updated ten times on that experience.",
    "A run lasts between one hundred and twenty thousand and six hundred thousand simulated hours.",
    "Every setting is stored in a configuration file, so each run can be repeated exactly.",
], split(
    stack(big("8 × 96", "parallel environments × hours per update", 3, ""), big("10", "passes over each batch, in 4 mini-batches", 3, "")),
    cards([("Learning rate", "0.0003, Adam optimiser", 3), ("Run length", "120,000 to 600,000 simulated hours", 4, "key"), ("Configuration", "Hydra files; every run logs its settings and seed", 5)], cols=1),
    ratio="1fr 1.1fr"))

scene(3, "Two simple references every learner must beat", [
    "A learner is only interesting if it beats simple alternatives.",
    "The first reference is no control at all.",
    "The second is a hand written rule of the kind used by utilities today.",
    "It curtails strongly when the price or the total load is high, moderately at medium prices, and otherwise not at all.",
    "It reaches a fifteen percent peak cut, but breaks comfort limits in twenty-nine percent of hours.",
], cards([
    ("No control", "0 % peak cut. The zero line.", 2),
    ("Rule-based control", "price and load thresholds, with a daily budget. 15.0 % peak cut, 0.290 violating hours.", 4, "key"),
], cols=2))

# =============================================================== 4 Fairness and safety
scene(4, "Fairness metrics: Jain index and three more", [
    "Fairness is measured with four numbers.",
    "The main one is the Jain index, computed from each home's share of burden.",
    "It equals one when all shares are equal.",
    "The Gini coefficient, the gap between income groups, and the burden of vulnerable homes are reported next to it.",
    "The burden is measured relative to what each home is able to give.",
], eq("<i>J</i> = ( Σ <i>x</i><sub>i</sub> )<sup>2</sup> / ( <i>n</i> · Σ <i>x</i><sub>i</sub><sup>2</sup> ) &nbsp;&nbsp;&nbsp; <i>x</i><sub>i</sub> = <b>curtailed</b><sub>i</sub> / <b>flexible</b><sub>i</sub>", 2, "sm")
   + cards([("Gini", "0 = equal, 1 = one home carries all", 4), ("Group gap", "highest ÷ lowest group burden", 4), ("Vulnerable ratio", "burden of vulnerable homes ÷ average", 4)], cols=3))

scene(4, "Two goals at once: multi-objective learning", [
    "A lower peak and a fairer split pull in different directions.",
    "The method to study this is called multi objective learning.",
    "Six controllers were trained, each with a different weight on fairness.",
    "Plotting them gives a curve of best possible trade offs, called the Pareto front.",
    "A second method, with one controller and a preference dial, was also built, but it did not follow its dial well.",
], split(
    bars([("run 1", 0.1, "weight 0", "dim", 3), ("run 2", 0.5, "weight 0.5", "", 3), ("run 3", 1, "weight 1", "", 3), ("run 4", 2, "weight 2", "", 3), ("run 5", 4, "weight 4", "", 3), ("run 6", 8, "weight 8", "key", 3)], 8, wlabel=90, wval=130),
    cards([("Pareto front", "the set of results where one goal cannot improve without hurting the other", 4, "key"), ("Hypervolume", "one number for the quality of the whole front", 4), ("MOPPO", "one model, preference as input. Limitation recorded.", 5, "risk")], cols=1),
    ratio="1fr 1.2fr"))

scene(4, "Safety as a constraint, not as a wish", [
    "For safety, a reward is not enough, because a reward can be traded away.",
    "So the problem is written as a constrained one.",
    "Maximise the score, subject to each kind of violation staying below its limit.",
    "The Lagrangian method turns this into one formula with a price for each constraint.",
    "The agent maximises the formula, while the prices are raised whenever a limit is exceeded.",
], eq("maximise &nbsp; <i>J</i><sub>reward</sub> &nbsp;&nbsp; subject to &nbsp;&nbsp; <i>J</i><sub>cost k</sub> ≤ <i>d</i><sub>k</sub>", 3, "sm")
   + eq("<i>L</i> = <i>J</i><sub>reward</sub> − Σ<sub>k</sub> <b>λ</b><sub>k</sub> ( <i>J</i><sub>cost k</sub> − <i>d</i><sub>k</sub> )", 4, "sm")
   + legend([("λ<sub>k</sub>", "price of constraint k"), ("d<sub>k</sub>", "allowed level, here zero"), ("J<sub>cost</sub>", "violating hours per day")], 4, 3))

scene(4, "How the prices move: dual ascent and a P I D controller", [
    "The prices follow a simple rule.",
    "If violations are above the limit, the price goes up, and otherwise it slowly comes down.",
    "A refined version borrows a P I D controller from control engineering.",
    "It reacts to the present error, the accumulated error and the trend, which avoids overshooting.",
    "Each constraint also has its own critic network that predicts future violations.",
], eq("<b>λ</b> ← max( 0, <b>λ</b> + η · ( violations − limit ) )", 2, "sm")
   + cards([("P · present", "gain 0.5", 4), ("I · accumulated", "gain 0.05", 4, "key"), ("D · trend", "gain 0.1", 4), ("Cost critics", "one per constraint", 5)], cols=4))

scene(4, "The shield: forbidden actions get probability zero", [
    "The comfort shield is the simplest method in the project.",
    "Before the agent chooses, the remaining comfort budget of the home is checked.",
    "Actions that would exceed it are removed, by setting their probability to zero.",
    "The agent then chooses among the allowed actions only.",
    "This is called action masking, and it gives a guarantee instead of a tendency.",
], B.svg_mask() + note("Technically: the network output for a blocked action is set to minus infinity before the probabilities are computed.", 5))

scene(4, "Stress scenarios are part of the method", [
    "Good average results are not enough for a power system.",
    "So four kinds of stress are built into the test method.",
    "A heat wave multiplies demand by one point three.",
    "Communication failures hide the price and network signals with a chosen probability.",
    "Single line outages and unseen households complete the set.",
], cards([
    ("Heat wave", "demand × 1.3, background × 1.25", 3),
    ("Lost signals", "30 % or 60 % of broadcasts missing", 4),
    ("Line outage", "N−1: one line removed, three worst cases", 5),
    ("Unseen homes", "trained on one population, tested on another", 5, "key"),
], cols=4))

# =============================================================== 5 Privacy
scene(5, "Federated averaging: learn together without sharing data", [
    "The privacy methods come next.",
    "In federated averaging, every home trains its own copy of the model on its own data.",
    "It sends back only the difference between the new and the old model.",
    "The server averages these differences over all fourteen clients and updates the shared model.",
    "Because the critic would need everyone's data, the independent version of the learner is used here.",
], eq("<i>w</i> ← <i>w</i> + (1 / 14) · Σ<sub>k</sub> <b>Δ</b><sub>k</sub>", 4)
   + legend([("w", "the shared model"), ("Δ<sub>k</sub>", "model change sent by home k"), ("local work", "4 passes over its own data")], 3, 3))

scene(5, "Differential privacy: clip, then add noise", [
    "Differential privacy changes the local training step.",
    "The home computes one gradient for each of its days, which is the direction that day wants to push the model.",
    "Each of these is clipped to a maximum length of five.",
    "Then random noise is added, about four times as strong as one clipped day.",
    "After that, no single day can be recognised in the update.",
], eq("<i>g</i><sub>day</sub> ← <i>g</i><sub>day</sub> · min( 1, <b>C</b> / ‖<i>g</i><sub>day</sub>‖ )", 3, "sm")
   + eq("update = ( Σ <i>g</i><sub>day</sub> + <b>noise</b>( σ · C ) ) / number of days", 4, "sm")
   + legend([("C = 5", "clipping length"), ("σ = 4.05", "noise level for epsilon 1"), ("128", "household-days per round")], 4, 3))

scene(5, "Epsilon and the privacy accountant", [
    "How private is that?",
    "The answer is a number called epsilon.",
    "It limits how much the output can change when one day of data is added or removed.",
    "A program called an accountant adds up the privacy cost of every step.",
    "The accountant used here was checked against an independent library, and both give the same value.",
], bars([
    ("epsilon 8", 0.64, "noise 0.64", "dim", 3),
    ("epsilon 3", 1.49, "noise 1.49", "", 3),
    ("epsilon 1 (target)", 4.05, "noise 4.05", "key", 3),
    ("epsilon 0.5", 7.67, "noise 7.67", "", 3),
], 8, wlabel=260, wval=170) + note("Rényi accountant with delta = 0.00001. Cross-checked against the Opacus library.", 5))

scene(5, "Transfer learning: train on public data first", [
    "One more method proved important, called transfer learning.",
    "The model is first trained on public synthetic households, without any noise.",
    "Only afterwards is it fine tuned on the private households with privacy noise.",
    "The private step then has much less to learn, so the noise does less harm.",
    "In the experiments, the public model alone already matched the fine tuned one.",
], flow([
    ("node", "Public data", "synthetic population 0", 2, ""),
    ("arrow", "train, no noise", 2),
    ("node", "Public model", "15.25 % on private homes", 5, "key"),
    ("arrow", "fine-tune, epsilon 1", 3),
    ("node", "Private model", "15.07 %", 3, ""),
]))

scene(5, "Attack methods: testing the privacy claim", [
    "To test privacy, the project uses attack methods from the security literature.",
    "A membership attack tries to tell whether one specific day was used in training.",
    "A linkage attack tries to match updates from different rounds to the same home.",
    "An attribute attack tries to read the income group from an update.",
    "The measured success of the strongest attack stays below the limit that the theory predicts.",
], cards([
    ("Membership inference", "score: how well a day's gradient matches the update. Measured by AUC.", 2),
    ("Linkage", "cosine similarity between updates of two rounds", 3),
    ("Attribute inference", "nearest group centre, tested on a left-out home", 4),
    ("Theory bound", "AUC ≤ Φ( 1 / (σ·√2) ): 0.57 at epsilon 1. Measured: 0.54.", 5, "key"),
], cols=4))

# =============================================================== 6 Explanations and evidence
scene(6, "Shapley values: a fair share of credit for each input", [
    "The explanation method comes from game theory.",
    "A Shapley value is the average contribution of one input, taken over every possible combination of the other inputs.",
    "With fifteen input groups there are thirty-two thousand seven hundred and sixty-eight combinations.",
    "The project evaluates all of them, so the values are exact and not estimated.",
    "A hidden input is replaced by values from thirty-two typical situations.",
], eq("φ<sub>i</sub> = Σ<sub>S</sub> <i>w</i>(S) · [ <i>f</i>( S with i ) − <i>f</i>( S without i ) ]", 2, "sm")
   + legend([("φ<sub>i</sub>", "credit of input i"), ("S", "a set of the other inputs"), ("f", "the controller's output"), ("2<sup>15</sup>", "= 32,768 sets"), ("w(S)", "weight of that set"), ("32", "background situations")], 3, 3))

scene(6, "Faster explainers, and how truthfulness is measured", [
    "Two approximate methods are used for comparison.",
    "Kernel Shap samples a few hundred combinations instead of all of them.",
    "Lime fits a simple straight line model around one decision.",
    "Truthfulness is measured by keeping only the top inputs and checking whether the decision stays the same.",
    "A second test removes the top inputs, and checks that the decision changes strongly.",
], cards([
    ("KernelSHAP", "300 sampled combinations, weighted regression", 2),
    ("LIME", "1,000 nearby points, local linear model", 3),
    ("Fidelity at k", "keep the top k inputs: same action? Target 90 % at k = 5.", 4, "key"),
    ("Deletion", "remove the top k inputs: how far does the output move?", 5),
], cols=4))

scene(6, "Statistics: how a difference is judged", [
    "Every comparison in the project follows the same statistical method.",
    "Results are averaged over three to five independent training runs.",
    "Each average comes with a ninety-five percent confidence interval.",
    "Two settings are compared with Welch's test, which does not assume equal spread.",
    "And an effect size called Cliff's delta shows how consistently one setting beats the other.",
], cards([
    ("Mean ± 95 % interval", "Student t interval over runs", 3),
    ("Welch's t-test", "p-value for a difference between two settings", 4, "key"),
    ("Cliff's delta", "from −1 to +1: how often one side wins", 5),
], cols=3) + note("Example: federated versus centralised training, −0.93 points, p = 0.006, delta = −1.", 5))

scene(6, "Engineering methods that keep the results trustworthy", [
    "Good science also needs good engineering.",
    "Seventy-eight automatic tests check the physics, the learners and the privacy mathematics.",
    "Every training run records its settings, its random seed and its results.",
    "One script reproduces every stage from the raw data to the figures.",
    "And each release of the code is tagged, so a result can be traced to an exact version.",
], split(
    stack(big("78", "automated tests", 2, ""), big("152", "logged training runs", 3, "")),
    cards([("Tracking", "MLflow records settings and metrics of every run", 3), ("Reproduction", "one script, stage by stage", 4, "key"), ("Versions", "tagged releases with a backup bundle", 5)], cols=1),
    ratio="1fr 1.2fr"))

# =============================================================== 7 To come
scene(7, "What comes next: five months, five method groups", [
    "The rest of the video looks ahead.",
    "Seven months are complete, and the eighth has started.",
    "February adds the audit and governance layer.",
    "March and April join all parts and evaluate them together, and May is for the thesis.",
], T().replace("107 of 180 planned tasks done", "January to May: explain, audit, integrate, evaluate, submit"))

scene(7, "January: explanations people can read, in real time", [
    "January finishes the explanation work.",
    "Templates will turn the numbers into plain sentences for households, operators and auditors.",
    "A real time explainer based on Kernel Shap will be built, and its delay will be measured.",
    "The explanations will be repeated on all training runs.",
    "And for unusual decisions, the method will be tuned until it also reaches ninety percent.",
], cards([
    ("Language templates", "three readers: household, operator, auditor", 2),
    ("Real-time explainer", "KernelSHAP, 0.02 s today. Latency test.", 3, "key"),
    ("All runs", "repeat on every seed, not one", 4),
    ("Fidelity tuning", "unusual decisions: 87 % now, 90 % wanted", 5),
], cols=4))

scene(7, "February: a tamper-evident audit log", [
    "February builds the audit log.",
    "Every decision will be written as a record with the time, the agent, the action, the safety checks and the explanation.",
    "Each record also stores a digital fingerprint of the record before it.",
    "If anyone changes an old record, every later fingerprint stops matching.",
    "The target is that one hundred percent of decisions are logged.",
], chain([
    ("Record 1", "time · agent · action · checks · explanation", "hash: 9f3a…"),
    ("Record 2", "… + fingerprint of record 1", "hash: c71e…"),
    ("Record 3", "… + fingerprint of record 2", "hash: 04bd…"),
], beat0=2) + note("Method: hash chain with SHA-256. A reference implementation already exists and is tested.", 4))

scene(7, "February: a guardrail, a human override and regulation mapping", [
    "Three more governance methods follow in February.",
    "A runtime guardrail is a fixed rule that can block an action before it reaches the network.",
    "A human override lets an operator stop or replace the controller's decision.",
    "The logged fields will be mapped to the technical documentation required by the European A I Act.",
    "A model card and checkpoints from the management standard I S O forty-two thousand and one complete the layer.",
], cards([
    ("Runtime guardrail", "deterministic allow or deny, independent of the learner", 2, "key"),
    ("Human override", "operator can veto; the veto is logged", 3),
    ("EU AI Act, Annex IV", "each log field mapped to a documentation item", 4),
    ("Model card, ISO 42001", "standard description and management checkpoints", 5),
], cols=4))

scene(7, "March: one pipeline from training to audit", [
    "March joins everything into one pipeline.",
    "A single command will train the controller, evaluate it, explain its decisions and write the audit log.",
    "Automatic end to end tests will run on every change to the code.",
    "All targets will then be verified together, in one experiment.",
    "The open renewable energy target is planned here too, with a reward for using local solar power.",
], flow([
    ("node", "Train", "fair, safe, private", 2, ""),
    ("arrow", "then", 2),
    ("node", "Evaluate", "all targets at once", 4, "key"),
    ("arrow", "then", 2),
    ("node", "Explain + log", "every decision", 2, ""),
]) + note("Planned for the renewable target: a net-load observation and a self-consumption reward.", 5))

scene(7, "April: the final evaluation and the ablation study", [
    "April is for the final evaluation.",
    "The main method is an ablation study.",
    "Each component is switched off in turn, to measure what it really contributes.",
    "Sensitivity tests will vary choices such as the number of homes per agent.",
    "The whole system will be assessed as a designed artefact, following design science research.",
], cards([
    ("Ablation", "remove fairness, safety, shield, privacy, one at a time", 3, "key"),
    ("Sensitivity", "homes per agent, comfort limits, line ratings", 4),
    ("Design science", "is the artefact useful, valid and general?", 5),
    ("More repetitions", "more seeds for privacy and explanation results", 5),
], cols=4))

scene(7, "Method questions still open", [
    "A few method choices are not final.",
    "Should the shared network keep the identity and income group inputs, which leak without protection?",
    "Should explanations use a conditional method, which respects how inputs depend on each other?",
    "Should the privacy result be stated as epsilon one, or as no private data needed?",
    "These questions go to the supervisors before the final experiments are frozen.",
], cards([
    ("Model inputs", "ablation without household-id and income-group inputs", 2),
    ("Conditional Shapley", "respect dependence between price, solar and time", 3),
    ("Privacy statement", "epsilon 1, or public-only training", 4, "key"),
    ("Secure aggregation", "would cut the needed noise by a factor of 3.7", 5),
], cols=4))

scene(7, "The whole method stack in one sentence", [
    "Let me close with the whole stack in one sentence.",
    "Real and synthetic household data drive a physically correct network model.",
    "Neural network agents learn on it with proximal policy optimisation.",
    "Constraints, a shield, federated learning with privacy noise, and Shapley explanations make the controller trustworthy.",
    "And an audit log, a guardrail and a full evaluation will complete it by May.",
], layers([
    ("Data", "synthetic + 5,402 London homes + sub-meter data + IEEE networks", 2, ""),
    ("Physics", "AC power flow, Newton–Raphson, three cross-checked solvers", 2, ""),
    ("Learning", "PPO, IPPO, MAPPO with shared neural networks", 3, "key"),
    ("Governance", "Lagrangian constraints, action mask, FedAvg + differential privacy, Shapley values", 4, ""),
    ("To come", "hash-chained audit log, guardrail, override, ablation, thesis", 5, ""),
]), hold=2.5)

if __name__ == "__main__":
    OUT.write_text(B.build().replace("GovGridMARL research story", "GovGridMARL methods"), encoding="utf-8")
    words = sum(len(" ".join(s["say"]).split()) for s in B.SCENES)
    print(f"wrote {OUT.name}: {len(B.SCENES)} scenes, {sum(len(s['say']) for s in B.SCENES)} sentences, {words} words")
