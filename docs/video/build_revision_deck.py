"""Fourth narrated video: what was changed after the examiner's review, and the new results.

Reuses the helpers and the look of build_deck.py. Output: govgridmarl_revision.html

    python docs/video/build_revision_deck.py

Numbers come from data/processed/real_flexibility.json, ausgrid_summary.json and the tables
results/tables/revision_*.csv and feeder_benchmark_val_*.csv (9 December 2026).
"""

from __future__ import annotations

from pathlib import Path

import build_deck as B
from build_deck import bars, big, cards, flow, note, split, stack

B.SCENES.clear()
B.PARTS[:] = [
    "Start",
    "1 · What the audit found",
    "2 · Real days",
    "3 · Measured flexibility",
    "4 · A real feeder",
    "5 · The best possible answer",
    "6 · New results",
    "7 · What remains",
]
OUT = Path(__file__).with_name("govgridmarl_revision.html")
scene = B.scene

B.CSS += """
.tbl{display:grid;gap:0;font-size:23px}
.trow{display:grid;grid-template-columns:var(--cols);gap:18px;align-items:center;padding:11px 14px;border-bottom:1.5px solid var(--bd)}
.trow.head{color:var(--dim);font-size:19px;letter-spacing:.06em;text-transform:uppercase;border-bottom-color:var(--bdb)}
.trow b{font-weight:600}.trow .y{color:var(--ok)}.trow .n{color:var(--risk)}.trow .m{color:var(--dim)}
.trow.key{background:rgba(23,33,46,.8);border:1.5px solid var(--ac);border-radius:6px}.trow.key b{color:var(--ac)}
.tbl.sm{font-size:21px}.tbl.sm .trow{padding:7px 14px}.tbl.sm .trow.head{font-size:17px}
.shot{width:100%;max-height:430px;object-fit:cover;object-position:top left;border-radius:8px;border:1.5px solid var(--bdb)}
"""


def table(cols, head, rows, cls=""):
    def cell(c, first):
        if isinstance(c, tuple):
            return f'<span class="{c[1]}">{c[0]}</span>'
        return f"<b>{c}</b>" if first else f"<span>{c}</span>"

    out = [
        f'<div class="tbl {cls}" style="--cols:{cols}">',
        '<div class="trow head r b0">' + "".join(f"<span>{h}</span>" for h in head) + "</div>",
    ]
    for cells, beat, kind in rows:
        out.append(
            f'<div class="trow r b{beat} {kind}">'
            + "".join(cell(c, i == 0) for i, c in enumerate(cells))
            + "</div>"
        )
    out.append("</div>")
    return "".join(out)


def svg_splits():
    return """
<svg viewBox="0 0 1152 330" class="fig">
  <text x="30" y="40" class="lbl">households (each one is in exactly one group)</text>
  <g class="r b2"><rect x="30" y="56" width="590" height="64" rx="6" class="mdone"/><text x="325" y="97" class="nodeT">train: 60 % of homes</text></g>
  <g class="r b3"><rect x="634" y="56" width="224" height="64" rx="6" class="mpart"/><text x="746" y="97" class="nodeT">validation: 20 %</text></g>
  <g class="r b4"><rect x="872" y="56" width="250" height="64" rx="6" class="mnext"/><text x="997" y="97" class="nodeT">test: 20 %</text></g>
  <text x="30" y="180" class="lbl">real winter weekdays</text>
  <g class="r b2"><rect x="30" y="196" width="590" height="64" rx="6" class="mdone"/><text x="325" y="237" class="nodeT">Nov 2012 to Feb 2013</text></g>
  <g class="r b3"><rect x="634" y="196" width="224" height="64" rx="6" class="mpart"/><text x="746" y="237" class="nodeT">Nov to Dec 2013</text></g>
  <g class="r b4"><rect x="872" y="196" width="250" height="64" rx="6" class="mnext"/><text x="997" y="237" class="nodeT">Jan to Feb 2014</text></g>
  <g class="r b5"><text x="872" y="300" class="hot">locked: opened once</text></g>
</svg>"""


def svg_feeder():
    main = [(60 + i * 62, 120) for i in range(18)]
    s = ['<svg viewBox="0 0 1152 330" class="fig">']
    for a, b in zip(main[:-1], main[1:]):
        s.append(f'<line class="d b1 wire" pathLength="1" x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}"/>')
    branches = [(1, 4, 60), (2, 3, 190), (5, 8, 250)]
    for start, n, y in branches:
        x0 = main[start][0]
        pts = [(x0 + (k + 1) * 62, y) for k in range(n)]
        s.append(f'<line class="d b1 wire" pathLength="1" x1="{x0}" y1="120" x2="{pts[0][0]}" y2="{y}"/>')
        for a, b in zip(pts[:-1], pts[1:]):
            s.append(f'<line class="d b1 wire" pathLength="1" x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}"/>')
        for x, yy in pts:
            s.append(f'<g class="r b1"><circle cx="{x}" cy="{yy}" r="9" class="bus"/></g>')
    for i, (x, y) in enumerate(main):
        s.append(f'<g class="r b1"><circle cx="{x}" cy="{y}" r="{13 if i == 0 else 9}" class="bus"/></g>')
    s.append('<g class="r b2"><text x="40" y="160" class="ok">substation</text></g>')
    s.append('<g class="r b4"><rect x="930" y="92" width="200" height="56" rx="6" class="blocked"/><text x="870" y="80" class="risk">far end: voltage too low</text></g>')
    s.append('<g class="r b3"><text x="40" y="310" class="lbl">33 connection points, 32 with homes, 12.66 kilovolt, one line in, no loops</text></g>')
    s.append("</svg>")
    return "".join(s)


Y, N, M = ("fixed", "y"), ("open", "n"), ("partly", "m")

# =============================================================== Start
scene(0, "What changed after the examiner's review", [
    "This video explains what was changed in the project after the critical review.",
    "The review said that the test setting was not realistic enough, and that the comparisons were too weak.",
    "So the real data and the software were examined, piece by piece.",
    "Some parts were changed, and new experiments were run on real days.",
    "Here is what was found, what was changed, and what the new numbers say.",
], cards([
    ("Examined", "every real dataset on disk, and every part of the software stack", 3),
    ("Changed", "real days, a second dataset, a distribution feeder, an upper bound, a locked test set", 4, "key"),
    ("Measured", "new results on homes and days the controllers have never seen", 5),
], cols=3) + note("All changes are additions. No earlier result was altered. Status: 9 December 2026.", 5), cls="title")

scene(0, "Four core problems the review named", [
    "The review named four core problems that data and software can fix.",
    "First, the network was the wrong kind, and the agents could not influence it.",
    "Second, the real data showed a weaker result, and it was used only lightly.",
    "Third, nobody knew the best possible result, so fifteen percent had no reference.",
    "And fourth, the same test days had been looked at after every experiment.",
], cards([
    ("1 · Network", "a transmission grid where homes are 8 % of the load", 2, "risk"),
    ("2 · Real data", "London homes reach 11.5 %, below the target", 3, "risk"),
    ("3 · No upper bound", "is 15 % close to the optimum, or far from it?", 4, "risk"),
    ("4 · Test days", "20 days, judged 152 times, on the training homes", 5, "risk"),
], cols=4))

# =============================================================== 1 audit
scene(1, "The audit: what is really on disk", [
    "The audit started with a simple question: what real data do we actually have?",
    "The main source is the Low Carbon London trial, a file of almost eight hundred megabytes.",
    "It holds one hundred and sixty-eight million half hourly readings from five thousand five hundred homes.",
    "The second source is one house in France with three sub meters.",
    "Two more datasets are named in the documents, but they were never downloaded.",
], cards([
    ("Low Carbon London", "5,566 homes · 168 million readings · Nov 2011 to Feb 2014 · income group and tariff arm per home", 2, "key"),
    ("One French house", "one-minute readings, three sub-meters, 2006 to 2010", 4),
    ("REDD and UK-DALE", "loaders exist, files were never downloaded, 5 to 6 houses each: not needed", 5, "risk"),
], cols=3))

scene(1, "Finding 1: the London data was used as one average day", [
    "The first finding is uncomfortable.",
    "All those readings were reduced to one average winter weekday per household.",
    "The real days themselves were thrown away.",
    "Day to day variation was then added back with random numbers.",
    "So the experiments on real data used real average shapes, but not real days.",
], flow([
    ("node", "168 million readings", "every home, every half-hour", 1, ""),
    ("arrow", "averaged", 2),
    ("node", "One mean day per home", "5,402 × 48 numbers", 2, "risk"),
    ("arrow", "plus random variation", 4),
    ("node", "“Real data” experiments", "Months 6 and 7", 5, ""),
]) + note("A cold Tuesday and a mild Friday looked the same to the controller.", 3, "risk"))

scene(1, "Finding 2: the flexible share was an assumption", [
    "The second finding concerns flexibility.",
    "How much of a home's load can be moved is the most important input of all.",
    "It was set to fifteen, twenty-five and thirty-five percent for the three income groups.",
    "These values came from the literature and from the one French house.",
    "No measurement from the households in the study supported them.",
], bars([
    ("Low income, assumed", 15, "15 %", "", 3),
    ("Middle income, assumed", 25, "25 %", "", 3),
    ("High income, assumed", 35, "35 %", "key", 3),
], 40, wlabel=330) + note("The steep rise with income is what creates the fairness problem in the simulation.", 5, "risk"))

scene(1, "Finding 3: the software stack is sound", [
    "The third finding is good news.",
    "The software stack does not need to be replaced.",
    "The power system library already contains distribution feeders.",
    "The scientific library already contains an optimisation solver.",
    "Only one part was made optional: a fast solver that is blocked on this computer, and that gave wrong results on the large network.",
], cards([
    ("Keep", "PyTorch, PettingZoo, pandapower, Hydra, MLflow, the own power-flow solver", 2, "ok"),
    ("Use more of", "pandapower's feeder models · SciPy's HiGHS solver for optimisation", 4, "key"),
    ("Make optional", "LightSim2Grid: blocked by a security policy, disagrees with the reference on 118 buses", 5, "risk"),
], cols=3) + note("No new package was installed for any change in this video.", 4))

# =============================================================== 2 real days
scene(2, "Change 1: every real day of every household", [
    "Now the changes.",
    "The first change keeps the measurements themselves.",
    "A new dataset stores every household on every day, in forty-eight half hours.",
    "That is five thousand five hundred homes, over four hundred and eighty-five days.",
    "The controller now sees real cold days and real mild days, at the resolution of the smart meter.",
], split(
    stack(big("5,566 × 485 × 48", "homes × days × half-hours", 3, ""), note("1 November 2012 to 28 February 2014. Built from the raw archive in 14 minutes.", 4)),
    cards([("Before", "one mean day per home, hourly steps, random variation", 2, "risk"), ("Now", "real calendar days, half-hourly steps, no random variation", 5, "key")], cols=1),
    ratio="1.2fr 1fr"))

scene(2, "Homes and days are split, and the test set is locked", [
    "The second part of this change is a strict split.",
    "Sixty percent of the homes, and the first winter, are for training.",
    "Twenty percent of the homes, and the start of the second winter, are for validation.",
    "The last twenty percent, and the last two months, are the test set.",
    "The test set is locked, and it will be opened once, for the final table.",
], svg_splits())

scene(2, "Change 2: a second real dataset, from Australia", [
    "The second change adds another country.",
    "The Ausgrid dataset holds three hundred homes near Sydney, over three years.",
    "Each home has three meters.",
    "One measures general use, one measures the solar panels, and one measures a hot water circuit that the utility already switches.",
    "That third meter is a direct measurement of flexible load.",
], cards([
    ("General use", "300 homes, half-hourly, July 2010 to June 2013", 4),
    ("Controlled load", "hot water on a separately switched circuit: 139 homes", 4, "key"),
    ("Solar", "gross generation of the rooftop system, 1.7 kW on average", 4),
], cols=3) + note("Licence: Creative Commons Attribution. The utility no longer hosts the files; an archive copy by a researcher is used and cited.", 2))

# =============================================================== 3 flexibility
scene(3, "A real experiment was hidden in the London data", [
    "The London data hides something valuable.",
    "In twenty thirteen, about eleven hundred of the homes received a price that changed from one half hour to the next.",
    "The price was high, normal or low, and it was announced one day ahead.",
    "The other homes paid a flat price.",
    "Comparing the two groups in the same half hours shows how much real households actually shift.",
], split(
    stack(big("1,030", "homes with the changing price", 2, ""), big("4,036", "homes with a flat price", 4, "")),
    cards([("High-price half-hours", "788 in the year", 3, "key"), ("Low-price half-hours", "1,660 in the year", 3), ("Method", "same income group, same half-hour: weather and time of day cancel", 5)], cols=1),
    ratio="1fr 1.2fr"))

scene(3, "Measured: about five percent, and nearly the same in every income group", [
    "Here is the result.",
    "When the price was high, households used about five percent less.",
    "Low income homes cut four point seven percent.",
    "Middle income homes cut six point one percent, and high income homes five point three percent.",
    "So the three groups respond almost equally, and not in the steep pattern that was assumed.",
], bars([
    ("Low income", 4.7, "−4.7 %", "", 3),
    ("Middle income", 6.1, "−6.1 %", "", 4),
    ("High income", 5.3, "−5.3 %", "", 4),
    ("All homes", 5.4, "−5.4 %", "key", 2),
], 8, wlabel=260, wval=150) + note("Change of load in high-price half-hours. 95 % interval for all homes: −6.1 to −4.5 %. When the price was low, use rose by 5.1 %.", 5))

scene(3, "Measured: hot water is a quarter of the energy, at every size of home", [
    "The Australian homes give a second measurement.",
    "The switched hot water circuit carries about a quarter of a home's energy.",
    "In small homes it is twenty-two percent.",
    "In medium homes it is twenty-four, and in large homes twenty-seven.",
    "Again, the difference between groups is small.",
], split(
    bars([("Small homes", 22, "22 %", "", 3), ("Medium homes", 24, "24 %", "", 4), ("Large homes", 27, "27 %", "key", 4)], 40, wlabel=200),
    bars([("Low, assumed", 15, "15 %", "dim", 5), ("Middle, assumed", 25, "25 %", "dim", 5), ("High, assumed", 35, "35 %", "dim", 5)], 40, wlabel=220),
    ratio="1fr 1fr") + note("Left: measured share of the controlled-load circuit, 139 homes, by size of consumption. Right: the assumption used so far.", 2))

scene(3, "What the two measurements mean", [
    "These two measurements describe two different things.",
    "The hot water share is what a machine could switch: about a quarter of the energy.",
    "The price response is what people actually did by themselves: about five percent.",
    "Both say that flexibility hardly depends on income.",
    "So the experiments now run with three scenarios, and the result is reported for each.",
], cards([
    ("Assumed", "15 / 25 / 35 %. Used so far. Kept for comparison.", 5),
    ("Appliance-measured", "22 / 24 / 27 %. What automatic control could reach.", 2, "key"),
    ("Behavioural", "sized to the 5 % that households delivered under a price.", 3, "risk"),
], cols=3))

# =============================================================== 4 feeder
scene(4, "Change 3: a distribution feeder instead of a transmission grid", [
    "The third change is the network.",
    "The new test network is the thirty-three bus feeder, a standard model of a local distribution line.",
    "Power enters at one substation and flows outward, with no loops.",
    "At the far end, the voltage drops when the load is high.",
    "And here the homes are about seventy percent of the load, not eight percent.",
], svg_feeder())

scene(4, "Now the agents can move the network", [
    "This changes the role of the agents completely.",
    "Without control, the voltage falls below its limit on thirty-five of thirty-six validation days.",
    "On average, that is six and a half half hours per day.",
    "A controller that knows the future, and puts voltage first, reduces this to a third of one half hour.",
    "So for the first time, a good action prevents a network violation, and a bad one causes it.",
], bars([
    ("No control", 6.58, "6.6 per day", "risk", 2),
    ("Best plan, voltage first", 0.28, "0.3 per day", "ok", 4),
], 7, unit="", wlabel=330, wval=170) + note("Half-hours per day with a voltage below 0.95. Validation: real London days, homes never used for training.", 3))

scene(4, "The feeder was checked like the first network", [
    "The new network was validated like the old one.",
    "The project's own solver was compared with the reference library on random load cases.",
    "The two agree to nine decimal places.",
    "One solution takes less than half a millisecond.",
    "Thirty-two agents sit on the feeder, one at each load point, and larger points host more homes.",
], split(
    stack(big("0.000000003", "largest voltage difference to the reference", 3, "ok"), big("0.4 ms", "per power-flow solution", 4, "")),
    cards([("32 agents", "one per load bus", 5), ("About 2,500 homes", "26 to 290 per agent, following the bus size", 5, "key"), ("1.9 MW", "residential peak on the average winter weekday", 5)], cols=1),
    ratio="1.1fr 1fr"))

# =============================================================== 5 bound
scene(5, "Change 4: compute the best possible answer", [
    "The fourth change answers the question: how good can any controller be?",
    "An optimisation program receives the whole day in advance.",
    "It then finds the plan with the lowest possible peak, without breaking any comfort limit.",
    "The solver also proves that no better plan exists.",
    "No learning method can beat this number, so it is the reference for everything else.",
], flow([
    ("node", "The whole day, known", "all loads of all homes", 2, ""),
    ("arrow", "mixed-integer optimisation", 3),
    ("node", "Best plan", "lowest peak, comfort kept", 3, "key"),
    ("arrow", "with a proof", 4),
    ("node", "Upper bound", "nobody can do better", 4, "ok"),
]) + note("Solved with the HiGHS solver inside SciPy. About one second per day on the first network.", 5))

scene(5, "The old results, read against the optimum", [
    "First, the old results can now be read correctly.",
    "On the synthetic homes, the best possible peak cut is twenty-one point eight percent.",
    "The learners reached fifteen and a half, which is about seventy percent of the optimum.",
    "On the London homes, the best possible value is fifteen point eight percent.",
    "So the target of fifteen percent was almost the physical limit there, and the learners reached eleven and a half.",
], split(
    bars([("Best possible", 21.8, "21.8 %", "ok", 2), ("Learners", 15.5, "15.5 %", "key", 3)], 24, target=(15, "target"), wlabel=200),
    bars([("Best possible", 15.8, "15.8 %", "ok", 4), ("Learners", 11.5, "11.5 %", "key", 5)], 24, target=(15, "target"), wlabel=200),
    ratio="1fr 1fr") + note("Left: synthetic homes. Right: London homes (average-day version). First network, 20 protocol days.", 1))

scene(5, "Change 5: the best fixed timetable", [
    "The fifth change tests a suspicion from the review.",
    "Is the learned behaviour more than a daily timetable?",
    "To find out, the optimiser builds the best single timetable for the training homes and days.",
    "The same timetable is then applied, unchanged, to new homes on new days.",
    "A learner that cannot beat it has not learned to react to the day.",
], cards([
    ("Built on", "12 training days, training homes", 3),
    ("Applied to", "validation homes and days, behind the comfort shield", 4, "key"),
    ("Meaning", "the bar that any adaptive controller must clear", 5),
], cols=3))

# =============================================================== 6 results
scene(6, "The new benchmark: unseen homes, unseen days", [
    "Now the new results.",
    "Every number in this part comes from thirty-six real London days, with homes that were never used for training.",
    "Nine policies were trained: three learning methods, with three random seeds each.",
    "They are compared with no control, a hand written rule, the fixed timetable and the best possible plan.",
    "All of them act on the same homes, on the same days.",
], cards([
    ("Where", "33-bus feeder · about 2,700 validation homes · 36 winter weekdays of late 2013", 2, "key"),
    ("Learners", "independent learners · shared critic · shared critic with a voltage constraint · 3 seeds each, 200,000 steps", 3),
    ("References", "no control · rule · fixed timetable · best possible plan", 4),
], cols=3) + note("The test set stays locked. Nothing in this video comes from it.", 5, "ok"))

scene(6, "Peak reduction on the validation days", [
    "Here is the peak reduction.",
    "The best possible plan cuts the peak by fourteen point seven percent.",
    "The fixed timetable reaches twelve point four percent.",
    "The three learning methods reach about nine percent.",
    "And the hand written rule, behind the comfort shield, reaches seven percent.",
], bars([
    ("Best possible plan", 14.69, "14.7 %", "ok", 2),
    ("Fixed timetable", 12.36, "12.4 %", "key", 3),
    ("Learner, with voltage constraint", 9.25, "9.3 %", "", 4),
    ("Learner, independent", 9.09, "9.1 %", "", 4),
    ("Learner, shared critic", 9.07, "9.1 %", "", 4),
    ("Rule with shield", 7.06, "7.1 %", "dim", 5),
], 18, target=(15, "old target 15 %"), wlabel=400) + note("Mean of 36 days. Learners: mean of 3 seeds. 95 % intervals are about ± 0.4 points for all but the rule (± 1.5).", 1))

scene(6, "The fifteen percent target sits at the physical ceiling", [
    "Look at the first bar again.",
    "On these real days, the solver proves that no controller can cut the peak by more than fourteen point nine percent.",
    "So the project's target of fifteen percent cannot be reached here, by any method.",
    "On single days, the best possible value lies between twelve and seventeen and a half percent.",
    "A result should therefore be stated as a share of the optimum, and not against a fixed number.",
], split(
    stack(big("14.9 %", "proven upper bound, mean of 36 days", 2, "ok"), note("Best plan actually found: 14.7 %. Day by day: 12.1 to 17.5 %.", 4)),
    cards([("Old reading", "“the controller met the 15 % target”", 3, "risk"), ("New reading", "“the controller reaches X % of what is possible”", 5, "key")], cols=1),
    ratio="1.1fr 1fr"))

scene(6, "The learners lose to the fixed timetable", [
    "Now the uncomfortable result.",
    "The learners reach sixty-two percent of the optimum, and the fixed timetable reaches eighty-four percent.",
    "The timetable is better on thirty-five or more of the thirty-six days, for every learning method.",
    "The learners also switch off about twice as much energy to get there.",
    "So on this setting, the suspicion of the review is confirmed: the learned behaviour is not yet better than a timetable.",
], split(
    bars([("Fixed timetable", 84.2, "84 %", "key", 2), ("Learners", 62.2, "62 %", "risk", 2)], 100, wlabel=210, wval=110),
    bars([("Best plan", 2.1, "2.1 %", "ok", 4), ("Fixed timetable", 2.8, "2.8 %", "key", 4), ("Learners", 5.3, "5.3 %", "risk", 4)], 7, wlabel=210, wval=110),
    ratio="1fr 1fr") + note("Left: share of the best possible peak cut. Right: share of the day's energy that is switched off. Paired test over days: p below 0.001.", 3))

scene(6, "What the learners do better than the rule", [
    "There is also good news about the learners.",
    "The hand written rule made the peak higher on five of the thirty-six days.",
    "The learners never did that, in three hundred and twenty-four evaluated days.",
    "Their worst day is still a cut of six percent, and the three seeds agree closely.",
    "And they learned this on other homes and other days, so the behaviour carries over.",
], table("1.5fr 1fr 1fr 1fr", ["", "Worst day", "Days with a higher peak", "Mean"], [
    (["Rule with shield", ("−4.9 %", "n"), ("5 of 36", "n"), "7.1 %"], 2, ""),
    (["Learners (9 policies)", ("+6.3 %", "y"), ("0 of 324", "y"), "9.1 %"], 3, "key"),
    (["Fixed timetable", ("+9.4 %", "y"), ("0 of 36", "y"), "12.4 %"], 4, ""),
]) + note("Seed means: 8.8 to 10.1 %. The two-point lead of the learners over the rule in the mean is not statistically significant (p = 0.13); the worst case is the reliable difference.", 4))

scene(6, "Voltage: better than no control, worse than the timetable", [
    "Now the network.",
    "Without control, the voltage is too low during six and a half half hours per day.",
    "The learners bring this down to about one and a half.",
    "The fixed timetable reaches zero point nine, and the plan that puts voltage first reaches zero point three.",
    "So every controller helps the network, but the learners are again behind the timetable.",
], bars([
    ("No control", 6.58, "6.6", "risk", 2),
    ("Learner, independent", 1.81, "1.8", "", 3),
    ("Learner, shared critic", 1.62, "1.6", "", 3),
    ("Learner, with voltage constraint", 1.47, "1.5", "", 3),
    ("Fixed timetable", 0.92, "0.9", "key", 4),
    ("Best plan, voltage first", 0.28, "0.3", "ok", 4),
], 7, unit="", wlabel=400, wval=110) + note("Half-hours per day with a voltage below 0.95, mean of 36 validation days.", 1))

scene(6, "Two additions that were expected to help", [
    "Two design choices of the thesis can now be judged on a network where they matter.",
    "The shared critic was meant to help the agents coordinate.",
    "It does not change the peak reduction, and it changes the voltage only a little.",
    "The safety constraint was meant to keep the voltage inside its limits.",
    "It lowers the violations slightly, but the difference is not statistically significant.",
], table("1.25fr 1fr 1.15fr 0.95fr", ["Comparison", "Peak cut", "Low-voltage half-hours", "Reading"], [
    (["Shared critic vs independent", "−0.02 points, p = 0.53", "−0.19 per day, p = 0.008", ("no gain on the peak", "n")], 3, ""),
    (["Voltage constraint vs none", "+0.18 points, p = 0.03", "−0.15 per day, p = 0.16", ("not shown on voltage", "n")], 5, ""),
]) + note("Paired over the 36 validation days, 3 seeds per method, p-values not corrected for multiple tests.", 5))

scene(6, "The best plan is the least fair", [
    "One more finding concerns fairness.",
    "The best possible plan does not care who is curtailed.",
    "Its fairness index is zero point seven two.",
    "The fixed timetable and the learners spread the burden far more evenly, at zero point nine six and above.",
    "So the lowest peak and an even burden pull in different directions, and that conflict can now be measured against a true optimum.",
], bars([
    ("Best possible plan", 0.72, "0.72", "risk", 3),
    ("Best plan, voltage first", 0.76, "0.76", "risk", 3),
    ("Learners", 0.955, "0.96", "", 4),
    ("Fixed timetable", 0.976, "0.98", "key", 4),
], 1.0, unit="", wlabel=330, wval=110) + note("Jain index of the curtailed fraction per agent. 1 means every agent gives up the same share.", 2))

scene(6, "Flexibility decides the ceiling", [
    "The next result uses the three flexibility scenarios.",
    "With the assumed shares, the best possible peak cut is fifteen point three percent.",
    "With the measured hot water shares it is almost the same: fourteen point nine percent.",
    "But with the flexibility that households really delivered under a price, the ceiling falls to six point nine percent.",
    "And the voltage problem can then no longer be solved: four of six bad half hours remain.",
], split(
    bars([("Assumed", 15.3, "15.3 %", "", 2), ("Appliance-measured", 14.9, "14.9 %", "key", 3), ("Behavioural", 6.9, "6.9 %", "risk", 4)], 18, wlabel=250, wval=120),
    bars([("Assumed", 0.25, "0.3", "", 2), ("Appliance-measured", 0.5, "0.5", "key", 3), ("Behavioural", 4.08, "4.1", "risk", 5)], 7, unit="", wlabel=250, wval=90),
    ratio="1fr 1fr") + note("Left: proven upper bound of the peak cut. Right: low-voltage half-hours per day that remain under the voltage-first plan (no control: 6.3). 12 validation days.", 2))

scene(6, "Australian homes: the same policies, without retraining", [
    "The last result is a transfer test.",
    "The policies trained on London homes were applied, unchanged, to Australian homes in the Australian winter.",
    "They cut the peak by about eleven percent, which is again sixty-two percent of the optimum.",
    "So the learned behaviour carries over to another country, with another climate and other appliances.",
    "And again, no learner made the peak higher on any day.",
], bars([
    ("Best possible plan", 17.68, "17.7 %", "ok", 3),
    ("Learner, with voltage constraint", 11.11, "11.1 %", "", 3),
    ("Learner, shared critic", 10.86, "10.9 %", "", 3),
    ("Learner, independent", 10.73, "10.7 %", "", 3),
    ("Rule with shield", 8.85, "8.8 %", "dim", 4),
    ("Fixed timetable", 8.51, "8.5 %", "key", 4),
], 21, wlabel=400) + note("22 validation days, June to August 2012, 62 Australian households used for nothing else. Proven upper bound 17.9 %. The learners never saw Australian data.", 2))

scene(6, "Here the timetable fails, and the learners are ahead", [
    "On these homes, the order of the methods changes.",
    "The fixed timetable reaches only eight and a half percent, and on seven of the twenty-two days it stays below three percent.",
    "The learners are ahead of it on fifteen to seventeen of the twenty-two days.",
    "A probable reason is that these days are less regular, because the Australian sample is small.",
    "So a timetable wins when the days repeat, and an adaptive controller wins when they do not.",
], table("1.5fr 1fr 1fr", ["Share of the optimum", "London", "Australia"], [
    (["Fixed timetable", ("84 %", "y"), ("48 %", "n")], 2, ""),
    (["Learners", "62 %", "62 %"], 3, "key"),
    (["Worst day of the timetable", "+9.4 %", ("+0.5 %", "n")], 2, ""),
    (["Worst day of the learners", "+6.3 %", "+6.1 %"], 3, ""),
]) + note("Caution: the Australian validation pool is 62 households, repeated to fill the feeder, so its days are lumpier than on a real feeder. The timetable was built on Australian training days, where it reached 16 %. Learners against timetable: p = 0.014 to 0.038 after correction. The reason given is not tested.", 4, "risk"))

scene(6, "What the new numbers say", [
    "Let me put the new results together.",
    "First, the old target was at the ceiling, so results must be reported as a share of the optimum.",
    "Second, a fixed timetable beats the learners where the days are regular, and loses where they are not.",
    "Third, the shared critic and the safety constraint show no clear benefit, on a network where they could.",
    "And fourth, the size of the flexible load matters more than the choice of the learning method.",
], cards([
    ("1 · The target", "15 % is the physical limit on real days. Report the share of the optimum.", 2),
    ("2 · The timetable", "84 % of the optimum in London, 48 % in Australia. Learners: 62 % in both.", 3, "risk"),
    ("3 · Critic and constraint", "no clear benefit over independent learners with a shield", 4, "risk"),
    ("4 · Flexibility", "ceiling 15 % or 7 %, depending on the scenario", 5, "key"),
], cols=4))

# =============================================================== 7 remains
scene(7, "The review's problems: fixed, partly fixed, open", [
    "What does this mean for the list of problems from the review?",
    "Four of them are fixed: the network, the real days, the upper bound and the locked test set.",
    "Two are partly fixed: the baselines are stronger, and the flexibility is measured, but only as scenarios.",
    "And some remain open: more seeds, a learner from another family, and the privacy and explanation chapters on the new setting.",
    "The new results also add one open question, and it is more important than all of these.",
], table("1.35fr 0.45fr 2.2fr", ["Problem named by the review", "Status", "What was done"], [
    (["Wrong kind of network", Y, "33-bus feeder, checked against the reference solver"], 2, ""),
    (["Real data as one average day", Y, "every real day, and a second country"], 2, ""),
    (["No upper bound", Y, "optimisation with a proof of the limit"], 2, ""),
    (["Test days reused 152 times", Y, "homes and days split, test set locked"], 2, ""),
    (["Weak baselines", M, "timetable and optimum added, no other learner family yet"], 3, ""),
    (["Flexible share assumed", M, "measured two ways, three scenarios, no device model"], 3, ""),
    (["Three seeds", N, "still three"], 4, ""),
    (["Privacy and explanations", N, "still on the old setting"], 4, ""),
], cls="sm"), cls="tight")

scene(7, "The new central question: why does the timetable win in London?", [
    "That question is: why does a fixed timetable beat the learners on regular days?",
    "There are three possible explanations, and none of them is tested yet.",
    "The training may simply be too short for thirty-two agents.",
    "All agents use one shared policy, so they may act at the same moment, when they should take turns.",
    "Or the reward asks for low cost and comfort as well, while the timetable was built for the peak alone.",
], cards([
    ("Too little training?", "200,000 steps so far. Run two million and watch the curve.", 3),
    ("No taking of turns?", "one policy for 32 agents. Test agent-specific inputs or policies.", 4, "key"),
    ("A different goal?", "learners: peak, cost and comfort. Timetable: peak only. Compare on the same objective.", 5),
], cols=3) + note("These are hypotheses, not findings. Each needs one experiment.", 2, "risk"))

scene(7, "The work that remains, in order", [
    "Here is the remaining work, in order.",
    "First, the three experiments that explain the gap to the timetable.",
    "Second, a learner from a different family, and ten seeds instead of three.",
    "Third, a physical model of the flexible devices, and then the privacy and explanation chapters on the feeder.",
    "Only at the very end is the test set opened, once, for the final table.",
], table("0.3fr 2fr 2fr", ["", "Step", "Why"], [
    (["1", "Explain the gap to the timetable", "the result that decides the paper"], 2, "key"),
    (["2", "A value-based learner; ten seeds", "the comparison the review asked for"], 3, ""),
    (["3", "Device model for hot water and heating", "replaces the flexibility scenario"], 4, ""),
    (["4", "Privacy and explanations on the feeder", "the chapters must use the new setting"], 4, ""),
    (["5", "Open the test set once", "the final table of the thesis and the paper"], 5, ""),
]))

scene(7, "A dashboard shows the current state", [
    "A dashboard shows the state of all of this at any time.",
    "It lists every training run with its progress, its speed and its expected end.",
    "It draws the learning curves, and the validation results next to the reference methods.",
    "It also lists the work and the tests that remain, and it marks what is done.",
    "It runs on your own computer with one command, and nothing is sent anywhere.",
], split(
    '<img class="shot r b1" src="assets/revision_dashboard.png" alt="dashboard">',
    cards([("Start", "python scripts/revision_dashboard.py", 5, "key"), ("Open", "http://127.0.0.1:8765 · refreshes every 30 seconds", 5), ("Record the tests", "add --tests to run the test suite and show the result", 4)], cols=1),
    ratio="1.5fr 1fr"))

scene(7, "Limits of this revision", [
    "Finally, the limits of this revision.",
    "All automatic tests pass, and ten of them are new.",
    "But the learners were trained with only three seeds, and for two hundred thousand steps.",
    "The flexible share is still a scenario, and the income groups of the Australian homes are an estimate from their consumption.",
    "And the supervisor has not yet seen these changes, so the decisions in them are proposals.",
], cards([
    ("Checked", "88 automatic tests pass · feeder solver agrees with the reference", 2, "ok"),
    ("Thin", "3 seeds · 200,000 steps · one feeder · validation days only · 62 Australian validation homes", 3, "risk"),
    ("Assumed", "flexible share by scenario · Australian income groups from consumption · half-hour labels of the London meters", 4, "risk"),
    ("Not decided", "no supervisor review yet · nothing committed to the repository", 5),
], cols=4))

scene(7, "A harder setting, and a more useful result", [
    "To close.",
    "Before the revision, the project met its targets on a setting that could not show much.",
    "Now the setting is realistic, the best possible answer is known, and the test set is protected.",
    "On that setting, the learners reach sixty-two percent of the optimum, and on regular days a simple timetable still beats them.",
    "That is a less comfortable result, but a far more useful one, because every improvement can now be measured against the truth.",
], split(
    stack(big("62 %", "of the optimum: the learners, in London and in Australia", 4, "risk"), big("84 % · 48 %", "of the optimum: a fixed timetable, London · Australia", 4, "")),
    cards([("Realistic", "real feeder, real days, two countries", 3, "ok"), ("Measurable", "a proven upper bound for every day", 3, "ok"), ("Protected", "a test set that nobody has looked at", 3, "ok")], cols=1),
    ratio="1fr 1.1fr"), hold=2.5)

if __name__ == "__main__":
    OUT.write_text(B.build().replace("GovGridMARL research story", "GovGridMARL revision"), encoding="utf-8")
    words = sum(len(" ".join(s["say"]).split()) for s in B.SCENES)
    print(f"wrote {OUT.name}: {len(B.SCENES)} scenes, {sum(len(s['say']) for s in B.SCENES)} sentences, {words} words")
