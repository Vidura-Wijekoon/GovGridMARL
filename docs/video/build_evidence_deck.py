"""Sixth narrated video: the evidence batch of 10 December 2026, explained.

64 training runs on the corrected (daily-peak) reward and four sets of evaluation days: what was
confirmed, what did not carry over to the new setting, and what is still open. Reuses the
helpers and the look of build_deck.py. Output: govgridmarl_evidence.html

    python docs/video/build_evidence_deck.py

Every number comes from docs/reports/december_evidence.md, which is built from
results/tables/dec_stats_{val,weekend,trainwin,ausgrid66}.csv. Validation homes only; the locked
test split was not used.
"""

from __future__ import annotations

from pathlib import Path

import build_deck as B
from build_deck import bars, big, cards, flow, note, split, stack

B.SCENES.clear()
B.PARTS[:] = [
    "Start",
    "1 · What was asked",
    "2 · The main result",
    "3 · Learners compared",
    "4 · What did not carry over",
    "5 · What held",
    "6 · What remains",
]
OUT = Path(__file__).with_name("govgridmarl_evidence.html")
scene = B.scene

B.CSS += """
.layers{display:grid;gap:8px}
.layer{display:grid;grid-template-columns:250px 1fr;gap:18px;align-items:center;padding:12px 18px;border:1.5px solid var(--bd);border-radius:6px;background:rgba(23,33,46,.72)}
.layer b{font-size:25px}.layer span{font-size:22px;color:var(--dim)}
.layer.key{border-color:var(--ac)}.layer.key b{color:var(--ac)}
.tbl{display:grid;gap:0;font-size:22px}
.trow{display:grid;grid-template-columns:var(--cols);gap:18px;align-items:center;padding:9px 14px;border-bottom:1.5px solid var(--bd)}
.trow.head{color:var(--dim);font-size:18px;letter-spacing:.06em;text-transform:uppercase;border-bottom-color:var(--bdb)}
.trow b{font-weight:600}.trow .y{color:var(--ok)}.trow .n{color:var(--risk)}.trow .m{color:var(--dim)}
.trow.key{background:rgba(23,33,46,.8);border:1.5px solid var(--ac);border-radius:6px}.trow.key b{color:var(--ac)}
.shot{width:100%;max-height:520px;object-fit:cover;object-position:top left;border-radius:8px;border:1.5px solid var(--bdb)}
"""


def layers(items):
    return '<div class="layers">' + "".join(f'<div class="layer r b{b} {k}"><b>{t}</b><span>{x}</span></div>' for t, x, b, k in items) + "</div>"


def table(cols, head, rows):
    """rows: (cells, beat, kind). A cell is plain text, or (text, class) with class y / n / m."""

    def cell(c, first):
        if isinstance(c, tuple):
            return f'<span class="{c[1]}">{c[0]}</span>'
        return f"<b>{c}</b>" if first else f"<span>{c}</span>"

    out = [f'<div class="tbl" style="--cols:{cols}">', '<div class="trow head r b0">' + "".join(f"<span>{h}</span>" for h in head) + "</div>"]
    for cells, beat, kind in rows:
        out.append(f'<div class="trow r b{beat} {kind}">' + "".join(cell(c, i == 0) for i, c in enumerate(cells)) + "</div>")
    out.append("</div>")
    return "".join(out)


# =============================================================== Start
scene(0, "New results: the evidence batch of 10 December", [
    "This video explains the new results of the tenth of December.",
    "The last review said that the new evidence was thin.",
    "So sixty-four new training runs were made, and every controller was tested on four sets of days.",
    "I will show what was confirmed, what was not confirmed, and what is still open.",
    "Every number comes from homes that were never used in training.",
], cards([
    ("64 training runs", "all finished, none failed · ten seeds for the four main learners", 3, "key"),
    ("4 sets of days", "London weekdays, London weekends, another London winter, Australia", 3),
    ("9,920 policy-days", "every policy on every day, with real power flow", 5),
], cols=3) + note("Source: docs/reports/december_evidence.md. Validation homes only. The locked test split was not used.", 5), cls="title")

scene(0, "The answer first", [
    "The answer first.",
    "The main result holds: with ten seeds, the best learner reaches eighty-six to eighty-seven percent of the best possible result in London.",
    "It holds on days that were never used for any choice.",
    "But three earlier claims do not hold on the new setting: the voltage constraint, the privacy result, and the target for explanations.",
    "I report those as they are.",
], split(
    stack(big("86 to 87 %", "of the proven optimum, on three sets of London days", 2, "ok"), note("Ten seeds. Two of the three sets were never used for any choice.", 3)),
    cards([
        ("Voltage constraint", "lowers the peak cut and raises the low-voltage count", 4, "risk"),
        ("Privacy", "federated learning costs 2.3 points; privacy another 1.3", 4, "risk"),
        ("Explanations", "74 to 78 % fidelity; the target is 90 %", 4, "risk"),
    ], cols=1),
    ratio="1.1fr 1fr"))

# =============================================================== 1 what was asked
scene(1, "What the review asked for", [
    "First, what the review asked for.",
    "It said that every new number rested on three random seeds.",
    "It said that the reward had been chosen after looking at the validation days, so those days were no longer a clean test.",
    "It said that the Australian result used only every third day.",
    "And it said that fairness, safety, privacy and explanations had never been measured on the new setting.",
], table("1.5fr 1.6fr", ["Criticism of 10 December", "What was done"], [
    (["Three seeds", "ten seeds for the four main learners"], 2, ""),
    (["Validation days were used to choose the reward", "two fresh sets of London days"], 3, ""),
    (["Australia on every third day", "all 66 validation days"], 4, ""),
    (["Fairness, safety, privacy, explanations not shown", "all four measured again on the new setting"], 5, "key"),
]))

scene(1, "The setting, in one picture", [
    "Let me recall the setting.",
    "Thirty-two agents sit on a feeder with thirty-three buses, and each agent controls the flexible load of a group of homes.",
    "The days are real days from London smart meters, in steps of half an hour.",
    "A shield keeps every action inside the comfort limits, and the reward is the reduction of the peak of the day.",
    "The result is compared with the best possible plan, which is proven by a solver for every single day.",
], flow([
    ("node", "Real days", "London smart meters, half-hourly", 3, ""),
    ("arrow", "on", 2),
    ("node", "33-bus feeder", "32 agents, AC power flow", 2, ""),
    ("arrow", "with", 4),
    ("node", "Shield and reward", "comfort limits · peak of the day", 4, "key"),
    ("arrow", "against", 5),
    ("node", "Proven optimum", "best possible plan per day", 5, "ok"),
]) + note("Measure: peak cut in percent, and its share of the optimum.", 5))

scene(1, "The 64 training runs", [
    "Here are the sixty-four runs.",
    "Forty runs compare the four main learners, with ten seeds each.",
    "Fifteen runs test a fairness term and a cost on curtailment, with five seeds each.",
    "Nine runs test privacy: a central learner, a federated learner, and a federated learner with a privacy guarantee.",
    "All sixty-four runs finished, and none failed.",
], table("1.7fr 1.5fr 0.6fr", ["Question", "Runs", "Total"], [
    (["Which learner is best?", "4 learners × 10 seeds", "40"], 2, "key"),
    (["Fairness term, cost on curtailment", "3 settings × 5 seeds", "15"], 3, ""),
    (["Privacy", "3 settings × 3 seeds, 600,000 steps", "9"], 4, ""),
    (["All runs", ("finished, none failed", "y"), "64"], 5, ""),
]) + note("Main runs: 200,000 training steps each, daily-peak reward, comfort shield.", 2))

scene(1, "Four sets of days, all on unseen homes", [
    "Every controller was then tested on four sets of days.",
    "The first set is the thirty-six London weekdays on which the reward was chosen.",
    "The second set is fourteen London weekend days, and the third is thirty-nine days from another winter.",
    "These two sets were never used for any choice.",
    "The fourth set is all sixty-six days of Australian homes, where nothing was retrained.",
], cards([
    ("London weekdays", "36 days · the reward was chosen here", 2),
    ("London weekends", "14 days · never used for any choice", 3, "ok"),
    ("London, other winter", "39 days · never used for any choice · the homes are unseen, the calendar days were in training", 3, "ok"),
    ("Australia", "66 days · 62 households · no retraining", 5, "key"),
], cols=4) + note("The locked test split stays closed. It is for the one final table.", 4))

# =============================================================== 2 main result
scene(2, "London weekdays, ten seeds", [
    "Now the main result, on the London weekdays.",
    "The best possible plan cuts the peak by fourteen point seven percent.",
    "Independent learners reach twelve point eight percent, which is eighty-seven percent of the optimum.",
    "The fixed timetable reaches twelve point four, and the learners with a shared critic are at or below it.",
    "The learner with the voltage constraint reaches ten point three, and the hand written rule reaches seven.",
], bars([
    ("Best possible plan", 14.69, "14.7 %", "ok", 2),
    ("Independent learners (IPPO)", 12.81, "12.8 %", "key", 3),
    ("Shared critic, one network per agent", 12.36, "12.4 %", "", 4),
    ("Fixed timetable", 12.36, "12.4 %", "", 4),
    ("Shared critic, shared network (MAPPO)", 11.88, "11.9 %", "", 4),
    ("Shared critic with voltage constraint", 10.31, "10.3 %", "dim", 5),
    ("Rule with shield", 7.06, "7.1 %", "dim", 5),
], 17, wlabel=520) + note("36 days, 10 seeds per learner. 95 % intervals over days are about ± 0.5 to 0.7 points.", 1))

scene(2, "The ten seeds agree", [
    "The first criticism was three seeds, so look at the seeds.",
    "For the independent learners, the weakest of ten seeds reaches twelve point seven percent, and the strongest twelve point nine.",
    "The learners with a shared critic vary a little more, and the constrained learner varies most.",
    "So the differences between seeds are far smaller than the differences between methods.",
    "And on all nine thousand nine hundred and twenty policy-days, no learned policy made the peak higher than without control.",
], table("1.7fr 0.9fr 0.9fr 1.1fr", ["Controller", "Lowest seed", "Highest seed", "Uncertainty of the mean"], [
    (["Independent learners", "12.71 %", "12.93 %", ("± 0.06", "y")], 2, "key"),
    (["Shared critic, shared network", "11.75 %", "12.10 %", "± 0.08"], 3, ""),
    (["Shared critic, one network per agent", "11.80 %", "12.68 %", "± 0.19"], 3, ""),
    (["Shared critic with voltage constraint", "9.67 %", "11.30 %", ("± 0.44", "n")], 3, ""),
]) + note("Seed means on the 36 London weekdays. No learned policy raised the peak on any of 9,920 policy-days.", 5))

scene(2, "The fresh days confirm the numbers", [
    "The second criticism was harder.",
    "The reward had been chosen on the validation days, so the result there could be too good.",
    "On the two fresh sets, the independent learners reach eighty-six percent of the optimum, against eighty-seven on the validation days.",
    "The other learners show the same picture.",
    "So choosing the reward on the validation days did not inflate the numbers.",
], table("1.7fr 1fr 1fr 1fr", ["Share of the optimum", "Validation days", "Weekends (fresh)", "Other winter (fresh)"], [
    (["Independent learners", "87 %", ("86 %", "y"), ("86 %", "y")], 3, "key"),
    (["Shared critic, one network per agent", "84 %", "83 %", "84 %"], 4, ""),
    (["Shared critic, shared network", "81 %", "83 %", "80 %"], 4, ""),
]) + note("Caution: the other-winter set shares its calendar days with training. Its homes are unseen.", 5))

scene(2, "Australia, all 66 days, without retraining", [
    "Now Australia, with all sixty-six days.",
    "The policies were trained on London homes only, and nothing was retrained.",
    "The independent learners cut the peak by twelve point four percent, which is seventy-three percent of the optimum.",
    "The fixed timetable reaches seven point four percent, although it was built on Australian training days.",
    "The learner is better than the timetable on sixty-one of the sixty-six days.",
], bars([
    ("Best possible plan", 16.89, "16.9 %", "ok", 1),
    ("Independent learners (IPPO)", 12.36, "12.4 %", "key", 3),
    ("Shared critic, shared network (MAPPO)", 12.20, "12.2 %", "", 3),
    ("Shared critic, one network per agent", 11.69, "11.7 %", "", 3),
    ("Shared critic with voltage constraint", 11.51, "11.5 %", "dim", 3),
    ("Rule with shield", 7.53, "7.5 %", "dim", 4),
    ("Fixed timetable", 7.40, "7.4 %", "risk", 4),
], 20, wlabel=520) + note("62 Australian households. This number of households is still small.", 5))

# =============================================================== 3 learners compared
scene(3, "Independent learners beat the shared critic", [
    "Now the comparison of the learners.",
    "In the first method every agent learns alone, from what it sees itself.",
    "In the second method the agents learn with a shared critic that sees the whole feeder.",
    "The independent learners are better on every set: by about one point on the London weekdays, and by less on weekends and in Australia.",
    "So here the shared critic is not only unnecessary: it costs performance.",
], table("1.5fr 1fr 1fr 1fr 1fr", ["Difference in peak cut", "London weekdays", "Weekends", "Other winter", "Australia"], [
    (["Independent minus shared critic", ("+0.94", "y"), "+0.54", ("+1.08", "y"), "+0.16"], 4, "key"),
    (["Days on which it is better", "34 of 36", "11 of 14", "39 of 39", "44 of 66"], 4, ""),
    (["Chance result?", "p < 0.001", ("p = 0.14", "m"), "p < 0.001", "p = 0.04"], 4, ""),
]) + note("Paired over days, averages of ten seeds. On weekends the difference is not significant.", 5))

scene(3, "One network per agent: better at home, worse abroad", [
    "A second design choice is the network.",
    "The agents can share one network, or each agent can have its own.",
    "With one network per agent, the learner with a shared critic gains about half a point in London.",
    "In Australia it loses half a point.",
    "So a network of its own fits an agent to its own homes, and that does not travel as well.",
], split(
    stack(big("+0.5 to +0.6", "points in London, on weekdays of both winters", 3, "ok"), note("On weekends: +0.08, not significant.", 3)),
    stack(big("−0.5", "points in Australia, without retraining", 4, "risk"), note("p = 0.10: a tendency, not a proven loss.", 5)),
    ratio="1fr 1fr"))

scene(3, "Against the fixed timetable", [
    "And the comparison that started all of this: the fixed timetable.",
    "In London the independent learners are ahead by less than half a point on all three sets.",
    "None of these differences is significant, so the honest word is level.",
    "In Australia the learner is ahead by five points.",
    "So the learner is never worse than a timetable, and it is far better when the place changes.",
], table("1.5fr 1fr 1fr 1fr 1fr", ["Independent learners minus timetable", "London weekdays", "Weekends", "Other winter", "Australia"], [
    (["Difference in peak cut", "+0.45", "+0.07", "+0.42", ("+4.96", "y")], 2, "key"),
    (["Chance result?", ("p = 0.08", "m"), ("p = 0.63", "m"), ("p = 0.06", "m"), "p < 0.001"], 3, ""),
    (["Days on which the learner is better", "18 of 36", "9 of 14", "23 of 39", "61 of 66"], 4, ""),
]) + note("Level in London is not a victory. The clear advantage is transfer.", 5))

scene(3, "Voltage: low-voltage half-hours per day", [
    "The feeder also has a voltage limit.",
    "Without control, the voltage at the far end is too low in six and a half half-hours per day.",
    "The independent learners bring this down to about half of one half-hour per day.",
    "That is fewer than the fixed timetable, and fewer than the learner with the voltage constraint.",
    "Only the plan with perfect foresight that puts the voltage first is lower.",
], bars([
    ("No control", 6.58, "6.58", "risk", 2),
    ("Shared critic with voltage constraint", 1.04, "1.04", "dim", 4),
    ("Fixed timetable", 0.92, "0.92", "", 4),
    ("Shared critic, one network per agent", 0.56, "0.56", "", 3),
    ("Shared critic, shared network", 0.54, "0.54", "", 3),
    ("Independent learners (IPPO)", 0.46, "0.46", "key", 3),
    ("Best plan, voltage first", 0.28, "0.28", "ok", 5),
], 7.2, unit="", wlabel=520) + note("London weekdays, 36 days. Lower is better. On weekends the timetable and the learner are level.", 4))

# =============================================================== 4 what did not carry over
scene(4, "Safety: the voltage constraint makes things worse", [
    "Now the three results that did not carry over, and I begin with safety.",
    "In month five, on the old grid, a constraint on the voltage removed all violations at no cost.",
    "On the feeder, the constrained learner cuts the peak by one point six percentage points less.",
    "And it has more low-voltage half-hours, not fewer.",
    "On this feeder, cutting the peak well is what protects the voltage, and the constrained learner cuts it less well.",
], split(
    stack(big("−1.6 points", "peak cut, against the same learner without the constraint", 3, "risk"), note("Worse on 36 of 36 London weekdays.", 3, "risk")),
    stack(big("+0.5", "low-voltage half-hours per day", 4, "risk"), note("Month 5 claim: zero violations at no cost, on the 14-bus grid. Not shown on the feeder.", 2)),
    ratio="1fr 1fr"))

scene(4, "Privacy: federated learning costs more here", [
    "Second, privacy.",
    "In federated learning the homes share only updates of the model, and never their data.",
    "On the feeder this costs two point three percentage points of peak cut.",
    "On the old grid it cost less than one point.",
    "A formal privacy guarantee, with epsilon equal to one, costs another one point three.",
], bars([
    ("Central learner (reference)", 12.91, "12.9 %", "key", 1),
    ("Federated learners", 10.59, "10.6 %", "", 3),
    ("Federated, with privacy (epsilon 1)", 9.33, "9.3 %", "risk", 5),
], 15, wlabel=520) + note("London weekdays, 3 seeds each, 600,000 training steps, the same amount of data.", 1))

scene(4, "With privacy, the seeds disagree", [
    "With the privacy guarantee there is a second problem.",
    "The central learner gives the same result with every seed.",
    "The federated learner varies between nine point seven and eleven point one percent.",
    "With privacy, one seed reaches eleven point seven percent, and two seeds stay below eight.",
    "Public pre-training closed this gap in month seven, but it is not yet tried on the feeder.",
], table("1.6fr 1fr 1fr 1fr", ["Controller", "Mean", "Lowest seed", "Highest seed"], [
    (["Central learner", "12.91 %", "12.89 %", "12.94 %"], 2, ""),
    (["Federated learners", "10.59 %", "9.68 %", "11.08 %"], 3, ""),
    (["Federated, with privacy (epsilon 1)", "9.33 %", ("7.68 %", "n"), "11.70 %"], 4, "key"),
]) + note("The month 7 claim, privacy at epsilon 1 with all targets met, is not shown on the feeder.", 5, "risk"))

scene(4, "Explanations: below the target", [
    "Third, the explanations.",
    "In month eight, the five most important inputs reproduced ninety-four percent of the decisions.",
    "For the corrected controller they reproduce seventy-four to seventy-eight percent, and the target is ninety.",
    "This controller decides in a more varied way, and it uses more of its inputs.",
    "The checks of the method itself still pass: the controller is simply harder to summarise.",
], table("1.8fr 1fr 1.2fr", ["", "Month 8, old controller", "Corrected controller"], [
    (["Decisions reproduced by the top 5 inputs", "94.3 %", ("74 to 78 %", "n")], 3, "key"),
    (["Same, for decisions that differ from the default", "87.1 %", ("60 to 66 %", "n")], 3, ""),
    (["Inputs needed to reach 90 %", "at most 5", "10 to 12"], 4, ""),
    (["Checks of the method", ("pass", "y"), ("pass", "y")], 5, ""),
]) + note("Main drivers: time of day, income group, total feeder load, household identity. 3 seeds, shared-network learner.", 4))

# =============================================================== 5 what held
scene(5, "Fairness holds without a fairness term", [
    "Now what held, and first fairness.",
    "The measure is the Jain index of the curtailed share, where one means that every home carries the same burden.",
    "All learners are between zero point nine four and zero point nine six, far above the gate of zero point eight five.",
    "Adding a fairness term to the reward changes almost nothing.",
    "The unfair controller is the plan with perfect foresight, at zero point seven two.",
], bars([
    ("Fixed timetable", 0.976, "0.976", "", 3),
    ("Shared critic, with fairness term", 0.965, "0.965", "", 4),
    ("Shared critic, no fairness term", 0.964, "0.964", "", 3),
    ("Independent learners (IPPO)", 0.936, "0.936", "key", 3),
    ("Best plan, peak only", 0.72, "0.72", "risk", 5),
], 1.0, unit="", target=(0.85, "gate 0.85"), wlabel=520) + note("London weekdays. Fairness between income groups, as in month 4, was not examined again.", 5))

scene(5, "A cost on curtailment is not the missing piece", [
    "One more idea was tested.",
    "The learners switch off almost three times as much energy as the best plan.",
    "So a cost on every unit of curtailment was added to the reward.",
    "The energy switched off falls, and the peak cut rises a little in London, but it falls in Australia.",
    "So this cost is not what separates the learners from the optimum.",
], table("1fr 1.2fr 1.1fr 1.1fr", ["Weight of the cost", "Energy switched off", "London weekdays", "Australia"], [
    (["0 (reference)", "5.7 %", "11.88 %", "12.20 %"], 2, ""),
    (["0.03", "5.1 %", ("+0.25", "y"), ("−0.47", "n")], 4, ""),
    (["0.10", "4.0 %", ("+0.41", "y"), ("−0.52", "n")], 4, "key"),
]) + note("Shared-critic learner, 5 seeds. The best plan switches off 2.1 %; independent learners 4.2 % without any cost.", 2))

# =============================================================== 6 what remains
scene(6, "The criticisms after this batch", [
    "So where do the criticisms stand now?",
    "The seeds are closed, and the reuse of the validation days is closed for London.",
    "The Australian result now uses all days, but still sixty-two households.",
    "Level with a timetable in London is unchanged.",
    "And two points are fully open: one feeder with one family of learners, and the assumed flexible share.",
], table("1.6fr 0.7fr 1.9fr", ["Criticism", "State", "Detail"], [
    (["Three seeds", ("closed", "y"), "ten seeds for the four main learners"], 2, ""),
    (["Validation days used for a choice", ("closed", "y"), "for London: two fresh sets agree"], 2, ""),
    (["Australia on every third day", ("partly", "m"), "all 66 days; still 62 households"], 3, ""),
    (["Level with a timetable", ("unchanged", "m"), "level in London, +5.0 points in Australia"], 4, ""),
    (["Old claims on the new setting", ("measured", "m"), "fairness holds; three do not carry over"], 4, ""),
    (["One feeder, one family of learners", ("open", "n"), "all learners are PPO variants"], 5, "key"),
    (["Flexible share is an assumption", ("open", "n"), "15, 25 and 35 % by income group"], 5, "key"),
]))

scene(6, "Three questions are now sharper", [
    "The batch also leaves three sharper questions.",
    "Why does a shared critic hurt on this feeder?",
    "Why does a constraint on the voltage raise the number of low-voltage half-hours?",
    "And does public pre-training rescue privacy on the feeder, as it did on the old grid?",
    "Each of them is a small study, and each would make a chapter stronger.",
], cards([
    ("The shared critic", "about one point worse than independent learners on London weekdays. Why?", 2, "key"),
    ("The voltage constraint", "less peak cut and more low-voltage half-hours. Why?", 3, "key"),
    ("Privacy on the feeder", "is the cost of 3.6 points repaired by public pre-training?", 4, "key"),
], cols=3))

scene(6, "The limits of this batch", [
    "The limits must be said as clearly as the results.",
    "There is one feeder, one country for training, and one family of learning methods.",
    "The privacy and explanation checks have three seeds, and the explanations were studied on the shared-network learner.",
    "The choice of independent learners as the headline was itself made on these four sets.",
    "Only the locked test split is untouched by every choice, and it stays closed.",
], cards([
    ("One feeder, one family", "IEEE 33-bus · all learners are PPO variants", 2),
    ("Three seeds", "for privacy and for explanations", 3),
    ("The headline was chosen here", "the four sets agree, but they are not a final test", 4, "risk"),
    ("Test split", "locked · never opened · for the one final table", 5, "ok"),
], cols=4))

scene(6, "Watch the controllers at work: the grid replay", [
    "You can also watch these controllers at work.",
    "A new page replays real days on the feeder, half-hour by half-hour.",
    "You choose a day and a controller, and you see the voltage at every bus and the action of every agent.",
    "It uses the same trained policies and the same power flow as the tables.",
    "It runs on your own computer, and nothing is sent anywhere.",
], split(
    '<img class="shot r b1" src="assets/grid_replay.png" alt="grid replay page">',
    cards([("Open", "http://127.0.0.1:8765/grid", 2, "key"), ("Or the file", "results/grid_replay.html", 2), ("Rebuild", "python experiments/grid_replay.py · python scripts/grid_replay_page.py", 4)], cols=1),
    ratio="1.5fr 1fr"))

scene(6, "For January: what to say", [
    "Finally, what this means for the presentation in January.",
    "The headline controller is clear: independent learners, with the comfort shield and the daily-peak reward.",
    "They reach eighty-six to eighty-seven percent of a proven optimum on unseen London homes, and seventy-three percent on Australian homes.",
    "Say plainly what did not carry over: those are findings on a harder setting, and not failures to hide.",
    "And keep the test split closed until the final table.",
], layers([
    ("Headline", "independent learners · shield · daily-peak reward", 2, "key"),
    ("The numbers", "86 to 87 % of the optimum in London · 73 % in Australia · ten seeds", 3, ""),
    ("Say plainly", "the constraint, the privacy cost and the explanation target do not carry over", 4, ""),
    ("Keep", "the test split closed until the final table", 5, ""),
]), hold=2.5)

if __name__ == "__main__":
    OUT.write_text(B.build().replace("GovGridMARL research story", "GovGridMARL evidence batch"), encoding="utf-8")
    words = sum(len(" ".join(s["say"]).split()) for s in B.SCENES)
    print(f"wrote {OUT.name}: {len(B.SCENES)} scenes, {sum(len(s['say']) for s in B.SCENES)} sentences, {words} words")
