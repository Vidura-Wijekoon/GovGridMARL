"""Third narrated video: an examiner's critical review of the project and the road to a Q1 journal.

Reuses the helpers and the look of build_deck.py. Output: govgridmarl_critique.html

    python docs/video/build_critique_deck.py

Every number quoted comes from CURRENT_STAGE.md, docs/reports/phase2_milestone_report.md and
docs/thesis/06_privacy.md. The scores and the advice are a reviewer's judgement, not measurements.
"""

from __future__ import annotations

from pathlib import Path

import build_deck as B
from build_deck import bars, big, cards, flow, note, split, stack

B.SCENES.clear()
B.PARTS[:] = [
    "Start",
    "1 · Contribution",
    "2 · Realism",
    "3 · Comparisons",
    "4 · Fairness and safety",
    "5 · Privacy",
    "6 · Explanations",
    "7 · Evidence",
    "8 · Road to Q1",
]
OUT = Path(__file__).with_name("govgridmarl_critique.html")
scene = B.scene

B.CSS += """
.layers{display:grid;gap:8px}
.layer{display:grid;grid-template-columns:250px 1fr;gap:18px;align-items:center;padding:12px 18px;border:1.5px solid var(--bd);border-radius:6px;background:rgba(23,33,46,.72)}
.layer b{font-size:25px}.layer span{font-size:22px;color:var(--dim)}
.layer.key{border-color:var(--ac)}.layer.key b{color:var(--ac)}
.tbl{display:grid;gap:0;font-size:23px}
.trow{display:grid;grid-template-columns:var(--cols);gap:18px;align-items:center;padding:11px 14px;border-bottom:1.5px solid var(--bd)}
.trow.head{color:var(--dim);font-size:19px;letter-spacing:.06em;text-transform:uppercase;border-bottom-color:var(--bdb)}
.trow b{font-weight:600}.trow .y{color:var(--ok)}.trow .n{color:var(--risk)}.trow .m{color:var(--dim)}
.trow.key{background:rgba(23,33,46,.8);border:1.5px solid var(--ac);border-radius:6px}.trow.key b{color:var(--ac)}
.qs{display:grid;grid-template-columns:1fr 1fr;gap:10px 28px}
.q{display:grid;grid-template-columns:54px 1fr;gap:10px;align-items:baseline;font-size:24px;padding:9px 0;border-bottom:1.5px solid var(--bd)}
.q i{font:600 26px 'Fraunces',serif;color:var(--ac);font-style:normal}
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


def questions(items):
    return '<div class="qs">' + "".join(f'<div class="q r b{b}"><i>{i + 1}</i><span>{t}</span></div>' for i, (t, b) in enumerate(items)) + "</div>"


Y, N, M = ("yes", "y"), ("no", "n"), ("partly", "m")

# =============================================================== Start
scene(0, "An examiner reads this project", [
    "In this video I take the role of a senior professor who examines this project.",
    "My task is not to praise the work, but to find where it can be attacked.",
    "I will go through the claims one by one, and ask the questions a strict reviewer would ask.",
    "Then I will tell the student what must be done to reach a first quartile journal.",
    "Every criticism uses the project's own numbers.",
], cards([
    ("The role", "a strict examiner and journal reviewer", 1),
    ("The method", "claim by claim: what is said, what the evidence shows", 3, "key"),
    ("The goal", "a concrete path to a Q1 journal paper", 4),
], cols=3) + note("All numbers are taken from the project's own reports. The judgements are the examiner's.", 5), cls="title")

scene(0, "The verdict first: a strong thesis, not yet a Q1 paper", [
    "Let me give the verdict first.",
    "As a master's thesis, this is strong and unusually honest work.",
    "As a submission to a first quartile journal today, I would recommend major revision, and many reviewers would reject it.",
    "The reason is not the quality of the engineering.",
    "The reason is that the central claims are broader than the evidence.",
], split(
    stack(big("Strong", "as a master's thesis", 2, "ok"), note("Validated physics, open negative results, reproducible runs.", 4)),
    stack(big("Major revision", "as a Q1 journal submission today", 3, "risk"), note("Claims are broader than the evidence behind them.", 5, "risk")),
    ratio="1fr 1.2fr"))

scene(0, "What a reviewer at a top journal checks", [
    "A reviewer at a top journal checks five things.",
    "Is there one clear, new contribution?",
    "Is the test setting realistic enough to matter?",
    "Are the comparisons strong and fair?",
    "Are the statistics sound, and do the claims stay inside the evidence?",
], cards([
    ("1 · Novelty", "one new finding, stated in one sentence", 2, "key"),
    ("2 · Realism", "a setting engineers accept", 3),
    ("3 · Baselines", "strong, tuned, from other families", 4),
    ("4 · Statistics", "enough runs, clean test data", 5),
    ("5 · Claims", "no wider than the evidence", 5),
], cols=5))

scene(0, "My scorecard for the project as it stands", [
    "Here is my scorecard for the project as it stands.",
    "Engineering quality and honesty of reporting are high.",
    "Novelty is moderate, because the parts are known and the combination is the claim.",
    "Realism of the test setting and strength of the comparisons are the weak points.",
    "Statistics are below the standard that top journals now expect.",
], bars([
    ("Engineering and reproducibility", 4.5, "high", "ok", 2),
    ("Honest reporting", 4.5, "high", "ok", 2),
    ("Novelty", 3, "moderate", "", 3),
    ("Realism of the test setting", 2, "weak", "risk", 4),
    ("Strength of comparisons", 2, "weak", "risk", 4),
    ("Statistical evidence", 2.5, "below standard", "risk", 5),
], 5, wlabel=400, wval=200) + note("An examiner's judgement, not a measurement.", 1))

scene(0, "First, what deserves credit", [
    "A fair examiner starts with what is good.",
    "The physics is validated, with three solvers checked against each other.",
    "Negative results are reported openly, such as the dial controller that failed, and the privacy target that was missed from scratch.",
    "The privacy accountant was checked against an independent library, and the attacks were compared with the theoretical limit.",
    "And every run can be reproduced from one script.",
], cards([
    ("Validated physics", "energy balance exact; own solver matches the reference", 2, "ok"),
    ("Open negative results", "failed dial controller, missed target at epsilon 1, infeasible first fairness measure", 3, "ok"),
    ("Checked privacy maths", "accountant agrees with Opacus; attack 0.54 under the bound 0.57", 4, "ok"),
    ("Reproducible", "152 logged runs, 78 tests, one script", 5, "ok"),
], cols=4))

# =============================================================== 1 Contribution
scene(1, "Criticism 1: five claims at once, none of them deep", [
    "My first criticism is about the contribution.",
    "The project claims efficiency, fairness, safety, privacy and explainability in one system.",
    "Each of these methods already exists in the literature.",
    "So the novelty is the combination, and a reviewer will call that integration, not invention.",
    "A top journal paper needs one sharp claim that the reader can repeat in one sentence.",
], table("1.3fr 1.6fr 0.8fr", ["Building block", "Known method", "Known since"], [
    (["Learning", "proximal policy optimisation, multi-agent version", "2017, 2021"], 3, ""),
    (["Safety", "Lagrangian constraints with PID control; action masking", "2019–2020"], 3, ""),
    (["Privacy", "federated averaging; differentially private gradient descent", "2016–2017"], 3, ""),
    (["Explanation", "Shapley values for model outputs", "2017"], 3, ""),
    (["This project", "all of them in one demand-response system", "the combination"], 4, "key"),
]))

scene(1, "A question for the student: what is your one sentence?", [
    "So I ask the student a direct question.",
    "What is the one finding that nobody knew before your work?",
    "I can see three candidates in your results.",
    "First, that a learned safety constraint does not transfer to new households, while a simple shield does.",
    "Second, that private data added nothing over a public model, and third, that fairness was reached by using the income label directly.",
], cards([
    ("Candidate A", "Learned constraints do not transfer to unseen households: 20–25 % violating hours. The shield stays at zero.", 4, "key"),
    ("Candidate B", "A public model matches the private one: 15.25 % against 15.07 %.", 5, "key"),
    ("Candidate C", "The fair controller relies on the income-group label, not on the burden signals.", 5, "key"),
], cols=3) + note("Each of these is a sharper claim than “everything in one system”.", 3))

scene(1, "Position the work against its closest neighbours", [
    "There is also an open item in your own notes about a competing claim from a recent conference.",
    "You must read that paper closely, and state exactly how your work differs.",
    "A library of one hundred and five papers is a good start, but a reviewer wants a comparison table.",
    "Each row is a closely related paper, and each column is a property, such as network physics, fairness, privacy and real data.",
    "Your paper must be the only row with a yes in the columns that matter.",
], table("1.5fr .8fr .7fr .7fr .8fr .9fr", ["Paper", "Physics", "Fair", "Safe", "Private", "Real data"], [
    (["Closest paper 1", Y, N, Y, N, N], 4, ""),
    (["Closest paper 2", N, Y, N, Y, M], 4, ""),
    (["Competing claim", M, M, M, M, M], 4, ""),
    (["Your paper", Y, Y, Y, Y, M], 5, "key"),
]) + note("An illustration of the table to build. Fill it from the 105-paper library, with the competing paper as a row.", 3))

# =============================================================== 2 Realism
scene(2, "Criticism 2: the wrong kind of network for homes", [
    "My second criticism concerns the test network.",
    "The fourteen bus system is a model of a high voltage transmission network.",
    "Homes are not connected there.",
    "They are connected to low voltage distribution feeders, which are radial, and where voltage problems really occur.",
    "A power systems reviewer will see this in the first minute.",
], cards([
    ("Used", "IEEE 14-bus: transmission level, meshed, homes are 8 % of the load", 2, "risk"),
    ("Expected", "a distribution feeder: radial, low or medium voltage, residential load dominates", 4, "key"),
], cols=2) + note("Standard choices: IEEE 33-bus, IEEE 123-node, the European low-voltage test feeder, SimBench networks.", 5))

scene(2, "The agents cannot move the network", [
    "The second problem is more serious.",
    "Homes are only eight percent of the load on your network.",
    "On normal days, no voltage limit and no line limit is ever reached.",
    "On heat wave days, lines are overloaded in fifty-eight percent of hours, with your controller, with the rule, and with no control at all.",
    "So the power flow is solved every hour, but the agents cannot change its outcome.",
], split(
    stack(big("8 %", "share of homes in the system peak", 2, "risk"), note("Normal days: highest line loading 0.96. No limit is reached.", 3)),
    bars([("No control", 58, "58 % of hours", "dim", 4), ("Rule-based", 58, "58 %", "dim", 4), ("Governed learner", 58, "58 %", "risk", 4)], 100, wlabel=230, wval=170),
    ratio="1fr 1.3fr") + note("Line overload hours in the heat wave are identical for every policy.", 4))

scene(2, "So what does “zero violations” really mean?", [
    "This changes the meaning of your safety result.",
    "Zero violating hours is in practice zero comfort violations.",
    "And comfort is guaranteed by the shield, by construction.",
    "A reviewer will say that network safety has not been tested, because the network limits never depend on the agents.",
    "You need a setting where a bad action really causes a voltage or line violation, and a good action prevents it.",
], table("1.1fr 1.2fr 1.5fr", ["Limit", "Can the agents affect it?", "What the result shows"], [
    (["Comfort", ("yes", "y"), "zero, guaranteed by the shield"], 2, ""),
    (["Voltage", ("not in this setting", "n"), "never reached on normal days"], 4, ""),
    (["Line loading", ("not in this setting", "n"), "same overloads with or without control"], 4, ""),
    (["Needed", "a network where actions decide", "violations caused, and prevented, by the agents"], 5, "key"),
]))

scene(2, "The household model is simple", [
    "The household model is also simple.",
    "Flexible load is a share of the total, taken from one French house recorded between two thousand and six and twenty ten.",
    "There is no physical model of a water tank, a heat pump or a car battery.",
    "The rebound is a fixed rule: half of the energy returns within two hours.",
    "And the time step is one hour, while real programmes work in steps of fifteen or thirty minutes.",
], cards([
    ("Flexible share", "from one house in France, 2006–2010, applied to London homes", 2, "risk"),
    ("No device physics", "no tank temperature, no battery state, no heat pump", 3, "risk"),
    ("Fixed rebound", "50 % returns over 2 hours, for every home", 4, "risk"),
    ("Hourly steps", "smart meters record every 30 minutes", 5, "risk"),
], cols=4))

scene(2, "On real households, the main target is missed", [
    "Now the result that I would press hardest.",
    "On synthetic households, the peak falls by fifteen percent.",
    "On real London households, it falls by about eleven percent.",
    "So on real data, the main target of the proposal is missed.",
    "The paper must lead with the real data result, and explain the gap.",
], bars([
    ("Synthetic households", 15.24, "15.2 %", "key", 2),
    ("Real London households", 11.5, "11.5 %", "risk", 3),
    ("London, federated", 10.69, "10.7 %", "risk", 3),
], 18, target=(15, "target 15 %"), wlabel=330, wval=150) + note("A reviewer trusts the real-data row. Today it sits in a side section.", 5, "risk"))

scene(2, "Fourteen agents is a small multi-agent system", [
    "One more point on realism.",
    "There are only fourteen agents on the main network.",
    "On the large network there are sixty agents, but only one training run, and a short one.",
    "A reviewer will ask how the method behaves with hundreds of agents, and how long it takes to compute.",
    "A curve of result and run time against the number of agents answers that.",
], split(
    stack(big("14", "agents, main results", 2, ""), big("60", "agents, one seed, 100,000 steps", 3, "risk")),
    cards([("Asked for", "scaling curve: 14, 60, 200 and more agents", 4, "key"), ("Also report", "training time and decision time per agent", 5)], cols=1),
    ratio="1fr 1.1fr"))

# =============================================================== 3 Comparisons
scene(3, "Criticism 3: the learner barely beats a simple rule", [
    "My third criticism is about the comparisons.",
    "Your best learners cut the peak by about fifteen and a half percent.",
    "A hand written rule reaches fifteen percent, but breaks comfort limits.",
    "With the same shield, the rule gets thirteen and a half percent.",
    "So the benefit of all the learning machinery is two points, and I ask whether a better tuned rule could close that gap.",
], bars([
    ("Learner with shield", 15.47, "15.5 %", "key", 2),
    ("Rule, no shield", 15.0, "15.0 %, violates", "dim", 3),
    ("Rule with shield", 13.5, "13.5 %", "", 4),
], 18, target=(15, "target 15 %"), wlabel=300, wval=220) + note("The gain from learning: 2 points. Was the rule tuned with the same effort as the learner?", 5, "risk"))

scene(3, "There is no upper bound", [
    "What is missing completely is an upper bound.",
    "Power engineers solve this kind of problem with optimisation, for example model predictive control or optimal power flow.",
    "With a perfect forecast, such a solver gives the best possible result.",
    "Without it, nobody knows whether fifteen percent is close to the optimum or far from it.",
    "This baseline is not optional for a power systems journal.",
], bars([
    ("No control", 0.01, "0 %", "dim", 1),
    ("Rule with shield", 13.5, "13.5 %", "", 1),
    ("Learner with shield", 15.47, "15.5 %", "key", 1),
    ("Best possible, perfect forecast", 18, "unknown", "risk", 3),
], 18, wlabel=400, wval=160) + note("Missing: an optimisation baseline with perfect foresight, and one with a realistic forecast.", 5, "risk"))

scene(3, "All learning baselines come from one family", [
    "The learning baselines are also from one family.",
    "All three are versions of the same algorithm.",
    "A reviewer will expect at least one value based method, and one other safe learning method.",
    "Examples are Q mix, multi agent deep deterministic policy gradient, and constrained policy optimisation.",
    "Each baseline must receive the same tuning effort, and you must report that effort.",
], cards([
    ("Now", "PPO, IPPO, MAPPO: one family", 2, "risk"),
    ("Value-based", "QMIX or a similar method", 4, "key"),
    ("Actor-critic, off-policy", "MADDPG or MATD3", 4, "key"),
    ("Safe learning", "constrained policy optimisation, or a safety layer", 4, "key"),
], cols=4) + note("Report the tuning budget of every method in one table.", 5))

scene(3, "Three learners, one result: is this a multi-agent problem?", [
    "Here is a finding that you report, but do not discuss enough.",
    "The central learner, the independent learner and the shared coach learner all reach the same result.",
    "That suggests the agents do not need to coordinate.",
    "If each neighbourhood can act alone and still do as well, the problem is not really a multi agent problem.",
    "Either show a case where coordination matters, or say openly that it does not.",
], bars([
    ("Central (PPO)", 15.83, "15.8 %", "", 2),
    ("Independent (IPPO)", 15.80, "15.8 %", "", 2),
    ("Shared coach (MAPPO)", 15.60, "15.6 %", "", 2),
], 18, wlabel=300) + note("No measurable benefit from coordination. This follows from Criticism 2: no shared limit is ever reached.", 4, "risk"))

scene(3, "Is the learned behaviour just a daily schedule?", [
    "The same doubt appears from another side.",
    "A model trained on different, synthetic households works just as well on the private ones.",
    "And your explanations show that decisions follow the price, the time and the load.",
    "Together, this suggests that the learned behaviour is close to a fixed daily schedule.",
    "You must test this, by comparing against the best fixed schedule found by a simple search.",
], flow([
    ("node", "Evidence 1", "a public model transfers without loss", 2, ""),
    ("arrow", "and", 3),
    ("node", "Evidence 2", "top inputs: price, own load, solar", 3, ""),
    ("arrow", "suggest", 4),
    ("node", "Suspicion", "a fixed schedule may do the same", 4, "risk"),
]) + note("Test: search the best fixed 24-hour schedule with the shield, and report it as a baseline.", 5))

scene(3, "Two smaller points on the learning side", [
    "Two smaller points on the learning side.",
    "The controller with a fairness dial did not follow its dial, and it is still in the method list.",
    "Either repair it, or remove it from the paper and keep it in the thesis as a negative result.",
    "And there is no study of how sensitive the results are to the learning settings.",
    "A short table for learning rate, network size and reward weights closes that gap.",
], cards([
    ("Dial controller", "does not follow its preference input. Repair or remove from the paper.", 2, "risk"),
    ("Sensitivity table", "learning rate, network size, reward weights: three values each", 4, "key"),
], cols=2))

# =============================================================== 4 Fairness and safety
scene(4, "Criticism 4: the fairness measure changed after the results", [
    "My fourth criticism is about fairness.",
    "The first fairness measure, equal kilowatt hours, could not be met.",
    "So the measure was changed to an equal share of flexible energy.",
    "Your reasoning is sound, but a reviewer may read it as moving the goal after seeing the results.",
    "Defend it with the energy justice literature, and report both measures in every table.",
], flow([
    ("node", "First measure", "equal kWh from every home", 2, ""),
    ("arrow", "not reachable", 2),
    ("node", "Finding", "peak cut limited to 9 %", 2, "risk"),
    ("arrow", "so", 3),
    ("node", "New measure", "equal share of flexible energy", 3, "key"),
]) + note("Show both in every results table, and cite the justice principle that supports the second.", 5))

scene(4, "The simple rule is already fairer than the learner", [
    "Look at your own table.",
    "The simple rule has a Jain index of zero point nine nine seven.",
    "Your governed learner has zero point nine six nine.",
    "So the baseline is fairer than your method, and both are far above the target of zero point eight five.",
    "If everything meets the target, then fairness is not the hard problem in this setting.",
], bars([
    ("Rule-based", 0.997, "0.997", "", 2),
    ("Rule with shield", 0.992, "0.992", "", 2),
    ("Governed learner", 0.969, "0.969", "key", 3),
], 1.0, unit="", target=(0.85, "target 0.85"), wlabel=300) + note("Under the relative measure, fairness is easy here. A harder, defensible test is needed.", 5, "risk"))

scene(4, "Fairness is reached through the income label", [
    "Your own audit found how the learner reaches fairness.",
    "It reads the income group and the household identity directly, and almost ignores the burden signals.",
    "In many legal settings, treating people by a group label is itself a problem.",
    "It also explains why the learned behaviour does not transfer to new households.",
    "I want to see the same experiment without these two inputs.",
], bars([
    ("Income group", 3.0, "3.0", "risk", 2),
    ("Household identity", 2.8, "2.8", "risk", 2),
    ("Own burden", 0.7, "0.7", "", 2),
    ("Burden against the mean", 0.2, "0.2", "", 2),
], 3.2, unit="", wlabel=330) + note("Importance of each input in the governed controller. Needed: an ablation without the first two.", 5))

scene(4, "Fairness questions that are not asked", [
    "Three fairness questions are not asked at all.",
    "Who is paid for the flexibility, and does the bill of a poor household go down?",
    "Does the result hold when income groups are close together, as they are in the real London data?",
    "And is the burden fair over a year, or only over twenty test days?",
    "A fairness paper needs at least the first of these.",
], cards([
    ("Money", "bill change and payment per income group", 2, "key"),
    ("Real groups", "London groups differ far less than the synthetic ones", 3),
    ("Time", "fairness over seasons, not only 20 winter days", 4),
], cols=3))

scene(4, "Safety: separate the guarantee from the observation", [
    "On safety, separate two things: a guarantee and an observation.",
    "The shield gives a guarantee, but only for comfort.",
    "The Lagrangian method gives only an observation, and on new households it violates in twenty to twenty-five percent of hours.",
    "Zero violations in twenty test days is not a proof of zero.",
    "State the guarantee as a short theorem, and report an upper confidence limit for everything else.",
], cards([
    ("Guarantee", "shield: comfort limit can never be passed. Write it as a theorem with a proof.", 2, "ok"),
    ("Observation", "Lagrangian: zero on its own population, 20–25 % on unseen homes", 3, "risk"),
    ("Statistics of zero", "0 events in 480 test hours still allows a rate up to about 0.6 %", 4, "key"),
], cols=3) + note("Rule of three: with zero events in n trials, the 95 % upper limit is about 3 ÷ n.", 5))

# =============================================================== 5 Privacy
scene(5, "Criticism 5: which epsilon is the real one?", [
    "My fifth criticism is about privacy, and it is the sharpest.",
    "You report epsilon one.",
    "But that is for one household on one day.",
    "A household that takes part in the whole training accumulates an epsilon of about twenty-one.",
    "A privacy reviewer will say that twenty-one is the real number, and that it is a weak guarantee.",
], bars([
    ("Per household, per day", 1, "epsilon 1", "key", 2),
    ("Per household, whole training", 21, "epsilon 21", "risk", 4),
], 22, unit="", wlabel=400, wval=170) + note("You do report both. The headline uses the small one. A reviewer will use the large one.", 5, "risk"))

scene(5, "The evidence at epsilon one is thin", [
    "Next, the result at epsilon one without pre training.",
    "The peak cut is thirteen point four percent, with an uncertainty of almost four points.",
    "That interval is so wide that it supports almost no conclusion.",
    "With pre training, two of three runs reach the target.",
    "Two out of three is not evidence that a journal accepts.",
], bars([
    ("No privacy, federated", 15.04, "15.0 ± 0.5 %", "", 1),
    ("Epsilon 1, from scratch", 13.36, "13.4 ± 3.8 %", "risk", 2),
    ("Epsilon 1, pre-trained", 15.07, "15.1 ± 0.4 %", "key", 4),
], 18, target=(15, "target 15 %"), wlabel=330, wval=210) + note("Three seeds per setting. The pre-trained result reaches 15 % in 2 of 3 runs.", 5, "risk"))

scene(5, "The public model undermines the privacy contribution", [
    "And now your most surprising result.",
    "The public model, with no private data at all, reaches fifteen point two five percent.",
    "The private model reaches fifteen point zero seven.",
    "So in this setting, federated learning with differential privacy adds nothing.",
    "You can hide this, or you can make it your headline, and I advise the headline, if it survives harder tests.",
], bars([
    ("Public model, no private data", 15.25, "15.25 %", "key", 2),
    ("Public, then private at epsilon 1", 15.07, "15.07 %", "", 3),
    ("London: public model", 11.10, "11.10 %", "key", 4),
    ("London: public, then private", 11.07, "11.07 %", "", 4),
], 18, wlabel=400, wval=140) + note("The same pattern on synthetic and on real households.", 4))

scene(5, "Find the case where private data does matter", [
    "To make it survive, you must look for the case where private data does matter.",
    "Make the private households very different from the public ones.",
    "Use another country, another climate, and homes with electric cars or heat pumps.",
    "If the public model still wins, you have a strong and useful finding.",
    "If it fails, you have shown exactly when privacy protection is worth its cost.",
], flow([
    ("node", "Widen the gap", "public and private homes made more and more different", 2, ""),
    ("arrow", "measure", 3),
    ("node", "Public model", "does it still match?", 4, "key"),
    ("arrow", "either way", 5),
    ("node", "A publishable answer", "when is private training worth it?", 5, "ok"),
]))

scene(5, "Three further weaknesses in the privacy part", [
    "Three further weaknesses in the privacy part.",
    "The remedies were chosen by looking at the test days, so the reported gain is optimistic.",
    "The attacks are simple ones, and stronger attacks that rebuild the data from gradients are missing.",
    "The server is assumed to be honest but curious, with no secure aggregation and no dishonest clients.",
    "And noise protects the training only, while the actions of the running controller can still reveal a household.",
], cards([
    ("Selection on test days", "use a separate validation set for choosing remedies", 2, "risk"),
    ("Weak attacks", "add gradient reconstruction and an adaptive attacker", 3, "risk"),
    ("Narrow threat model", "no secure aggregation, no dishonest clients", 4, "risk"),
    ("Deployment leak", "curtailment actions are visible, and they depend on private load", 5, "risk"),
], cols=4))

# =============================================================== 6 Explanations
scene(6, "Criticism 6: fidelity is lowest where it matters", [
    "My sixth criticism concerns the explanations.",
    "The headline says ninety-four percent fidelity.",
    "But most decisions are the default action, which is easy to reproduce.",
    "On the decisions that differ from the default, fidelity is eighty-seven percent, and seventy percent for the private controller.",
    "The target is missed exactly where an explanation is needed.",
], bars([
    ("All decisions, governed", 94.3, "94.3 %", "ok", 2),
    ("All decisions, private", 95.3, "95.3 %", "ok", 2),
    ("Non-default, governed", 87.1, "87.1 %", "risk", 4),
    ("Non-default, private", 70.2, "70.2 %", "risk", 4),
], 100, target=(90, "target 90 %"), wlabel=330))

scene(6, "Limits of the explanation method", [
    "There are method limits too.",
    "Your Shapley values replace hidden inputs with values from other situations.",
    "That creates impossible combinations, such as a night time price with midday sun.",
    "A conditional method avoids this, and you already list it as an open question.",
    "And explanations were computed for one training run per controller, so we do not know if they are stable.",
], cards([
    ("Impossible inputs", "mixing values across situations breaks the links between price, time and solar", 3, "risk"),
    ("Conditional Shapley", "respects those links. Compare both methods.", 4, "key"),
    ("One seed", "repeat on every seed and report how often the top inputs agree", 5, "risk"),
], cols=3))

scene(6, "No person has read these explanations", [
    "The biggest gap is that no human has read these explanations.",
    "You plan templates for households, operators and auditors.",
    "But an explanation is only good if a person understands it, and acts correctly on it.",
    "Even a small study with twenty participants would change the weight of this chapter.",
    "Without it, call the result attribution fidelity, not explainability.",
], split(
    stack(big("0", "people who have read an explanation", 1, "risk"), note("A study with people needs ethics approval. Start that early.", 4)),
    cards([("Small study", "20 participants: do they predict the controller's next action better with the explanation?", 4, "key"), ("Or rename", "“attribution fidelity”, an honest and narrower term", 5)], cols=1),
    ratio="1fr 1.2fr"))

scene(6, "The audit layer: warnings before it is built", [
    "The audit layer does not exist yet, so I can only warn.",
    "A hash chain proves that a log was not changed, but not that the log is true.",
    "And a mapping to the European A I Act is a legal claim.",
    "Have it checked by someone with legal training, or present it as a design aid only.",
    "Also correct the date of the Act that your own notes mark as open.",
], cards([
    ("Hash chain", "shows tampering. Does not show that what was logged is correct.", 2),
    ("Legal mapping", "a claim about the law. Needs a legal check, or the label “design aid”.", 3, "risk"),
    ("Open item", "the AI Act date in the proposal is still flagged", 5),
], cols=3))

# =============================================================== 7 Evidence
scene(7, "Criticism 7: too few training runs", [
    "My seventh criticism is about statistics.",
    "Most results rest on three to five training runs.",
    "With three runs, the multiplier for a ninety-five percent interval is four point three, instead of about two with many runs.",
    "An effect size of minus one from three runs against three only says that three numbers were smaller than three others.",
    "Current practice asks for at least ten runs, with bootstrap intervals and robust averages.",
], split(
    bars([("3 runs", 4.30, "× 4.30", "risk", 3), ("5 runs", 2.78, "× 2.78", "", 3), ("10 runs", 2.26, "× 2.26", "key", 5), ("many runs", 1.96, "× 1.96", "dim", 3)], 4.5, unit="", wlabel=150, wval=120),
    cards([("Now", "3 seeds for privacy, 5 for the main table, 1 for explanations", 2, "risk"), ("Standard", "10 or more seeds, interquartile mean, bootstrap intervals", 5, "key")], cols=1),
    ratio="1fr 1fr") + note("Width multiplier of a 95 % interval. Reference practice: Agarwal and others, 2021.", 3))

scene(7, "The test days are no longer a clean test", [
    "The same twenty test days were used to judge one hundred and fifty-two runs.",
    "Every design decision was taken after looking at them.",
    "So they are no longer a clean test.",
    "Create a fresh set of days and a fresh population now, lock them, and use them once, at the end.",
    "And test on households that were not in the training, because today policies are judged on their own training population.",
], split(
    stack(big("152", "runs judged on the same 20 days", 1, "risk"), note("Each look at the test set makes it a little less independent.", 3, "risk")),
    cards([("Locked final set", "new days, new population, opened once", 4, "key"), ("Unseen households", "report results on homes outside the training population", 5, "key")], cols=1),
    ratio="1fr 1.2fr"))

scene(7, "Three more points on evidence", [
    "Three more points on evidence.",
    "You make many statistical comparisons, so correct the p values for multiple testing.",
    "The fast solver disagrees with the reference on the large network, and the cause is still unknown.",
    "A disagreement between two solvers is not closed until it is explained.",
    "And the large network result is a single short run, which is a demonstration, not a result.",
], cards([
    ("Many tests", "apply a correction such as Holm's method", 2),
    ("Solver disagreement", "voltages differ by 0.014 per unit on 118 buses. Find the cause.", 3, "risk"),
    ("118-bus result", "one seed, 100,000 steps: a demonstration only", 5, "risk"),
], cols=3))

scene(7, "Claims and evidence, side by side", [
    "Let me put claims and evidence side by side.",
    "Peak reduction of fifteen percent holds on synthetic data, and fails on real data.",
    "Fairness holds, but the baseline is fairer.",
    "Safety holds for comfort by construction, and is untested for the network.",
    "Privacy holds per day, not over the training, and explanations hold on average, not on the hard cases.",
], table("1fr 1.5fr 1.7fr", ["Claim", "Holds", "But"], [
    (["Peak −15 %", ("synthetic homes: 15.2 %", "y"), ("real London homes: 11.5 %", "n")], 2, ""),
    (["Fair, Jain ≥ 0.85", ("0.969", "y"), ("the simple rule reaches 0.997", "n")], 3, ""),
    (["Zero violations", ("comfort, by the shield", "y"), ("network limits never tested", "n")], 4, ""),
    (["Epsilon ≤ 1", ("per household-day", "y"), ("about 21 over the training", "n")], 5, ""),
    (["Fidelity ≥ 90 %", ("all decisions: 94 %", "y"), ("non-default: 87 % and 70 %", "n")], 5, ""),
]))

# =============================================================== 8 Road to Q1
scene(8, "Step 1: not one paper, three", [
    "Now the constructive part: how to reach a first quartile journal.",
    "Step one is to stop writing one paper about everything.",
    "This thesis contains three papers.",
    "A flagship paper on fair and safe control with a shield, on a realistic feeder.",
    "A privacy paper on when private data matters, and a shorter paper on auditing a learned controller with explanations.",
], cards([
    ("Paper 1 · flagship", "Learned constraints do not transfer; a shield does. Fair and safe demand response on a distribution feeder.", 4, "key"),
    ("Paper 2 · privacy", "When does private data matter? Public pre-training against private federated learning.", 5),
    ("Paper 3 · audit", "What a fair controller really uses: an explanation audit and its limits.", 5),
], cols=3))

scene(8, "Step 2: the experiments the flagship paper needs", [
    "Step two is the list of new experiments for the flagship paper.",
    "Move to a distribution feeder where residential load dominates, and where voltage limits are really reached.",
    "Add an optimisation baseline with perfect foresight, and a tuned rule.",
    "Add two learning baselines from other families.",
    "And run ten seeds on a locked test set, with unseen households.",
], cards([
    ("1 · Feeder", "a distribution network where the agents' actions decide voltage and loading", 2, "key"),
    ("2 · Upper bound", "optimisation with perfect foresight; tuned rule; best fixed schedule", 3, "key"),
    ("3 · Other learners", "one value-based, one other safe method, same tuning budget", 4),
    ("4 · Evidence", "10 seeds, locked test set, unseen households", 5),
], cols=4))

scene(8, "Step 3: make the setting more real", [
    "Step three is realism.",
    "Replace the flexible share by physical models of at least two devices, such as a water heater and an electric car.",
    "Use a half hourly time step, to match the smart meter data.",
    "Add a second real dataset from another country.",
    "And report the real data result first, with synthetic data only as support.",
], cards([
    ("Device models", "tank temperature, battery state of charge: comfort becomes physical", 2, "key"),
    ("30-minute steps", "the resolution of the London data", 3),
    ("Second real dataset", "another country and climate. Check the licence first.", 4),
    ("Real data first", "the headline number comes from real homes", 5, "key"),
], cols=4))

scene(8, "Step 4: the privacy paper", [
    "Step four is the privacy paper.",
    "State the guarantee for a household over the whole training, not per day.",
    "Add secure aggregation, which your own notes say cuts the needed noise almost four times.",
    "Add a gradient reconstruction attack.",
    "And build the experiment that finds where the public model stops being enough.",
], cards([
    ("User-level guarantee", "one epsilon for the whole participation of a household", 2, "key"),
    ("Secure aggregation", "noise lower by a factor of 3.7 for the same guarantee", 3),
    ("Stronger attacks", "reconstruction from gradients, adaptive attacker", 4),
    ("The crossover", "how different must private homes be before private training pays?", 5, "key"),
], cols=4))

scene(8, "Step 5: evidence and openness", [
    "Step five is evidence and openness.",
    "Ten seeds, bootstrap intervals, robust averages and corrected p values.",
    "A full ablation, where each component is switched off in turn.",
    "Publish the code and the generated data with a permanent identifier.",
    "Reviewers at top journals check this more and more, and you are already close.",
], cards([
    ("Statistics", "10 seeds, interquartile mean, bootstrap intervals, Holm correction", 2, "key"),
    ("Ablation", "remove fairness, constraint, shield, privacy: one at a time", 3),
    ("Open release", "code, configurations and synthetic data with a DOI", 4, "ok"),
    ("Already there", "78 tests, one reproduction script, tagged versions", 5, "ok"),
], cols=4))

scene(8, "Step 6: the writing", [
    "Step six is the writing.",
    "State three contributions at most, each as a claim that an experiment can test.",
    "Write a section called threats to validity, before a reviewer writes it for you.",
    "Put your negative results in the main text, because they are your most credible results.",
    "And remove every claim that the evidence table does not support.",
], cards([
    ("Three contributions", "each one testable, each one tied to a table or figure", 2, "key"),
    ("Threats to validity", "simulation, synthetic data, aggregation, few seeds: said openly", 3),
    ("Negative results up front", "missed targets and failed methods in the main text", 4, "ok"),
    ("Cut", "any claim without a row in the evidence table", 5, "risk"),
], cols=4))

scene(8, "Where to submit", [
    "Where should it go?",
    "For the flagship paper, journals such as I triple E Transactions on Smart Grid, or Applied Energy, are natural targets.",
    "For the privacy and the explanation papers, a journal at the border of energy and artificial intelligence fits better.",
    "Check the current quartile and the scope of each journal yourself, before you choose.",
    "And read ten recent papers from the target journal, to see the standard you must meet.",
], cards([
    ("Flagship", "IEEE Transactions on Smart Grid · Applied Energy", 2, "key"),
    ("Privacy, audit", "for example Energy and AI", 3),
    ("Verify", "quartile, scope and fees change. Check Scimago or Journal Citation Reports.", 4, "risk"),
    ("Calibrate", "read 10 recent papers of the target journal", 5),
], cols=4))

scene(8, "What fits before May, and what comes after", [
    "Be realistic about time.",
    "The thesis is due in May, and its plan is already full.",
    "Before May, do what also improves the thesis: the locked test set, ten seeds for the main table, the tuned rule, and the experiment without the income label.",
    "After May, do the distribution feeder, the device models and the optimisation baseline.",
    "I would plan the flagship submission for the months after the thesis, not before.",
], split(
    cards([("Before May · cheap, helps the thesis", "locked test set · 10 seeds on the main table · tuned rule and fixed schedule · ablation without income and identity inputs · both epsilons in the headline", 3, "key")], cols=1),
    cards([("After May · the paper work", "distribution feeder · device models · optimisation baseline · other learners · second real dataset · study with people", 4)], cols=1),
    ratio="1fr 1fr") + note("An examiner's suggestion. The order is for the student and the supervisors to decide.", 5))

scene(8, "Eight questions I would ask at the defence", [
    "I close with the questions I would ask at the defence.",
    "Why a transmission network for homes?",
    "What is the best possible result, and how far are you from it?",
    "What remains of your privacy claim when I count the whole training?",
    "And what is the one thing we know now, that we did not know before your work?",
], questions([
    ("Why a transmission network for homes?", 2),
    ("Which limit did your agents ever prevent from being broken?", 2),
    ("What is the optimum, and how far are you from it?", 3),
    ("Why does a simple rule come within two points?", 3),
    ("What is epsilon over the whole training?", 4),
    ("Why train privately, if the public model is as good?", 4),
    ("Is it fair to decide by income label?", 5),
    ("What is the one new thing we now know?", 5),
]))

scene(8, "The work is honest. Now make it sharp.", [
    "My final word to the student.",
    "Your strongest quality is that you report what you find, including what failed.",
    "That is rare, and it is what makes this work worth improving.",
    "Narrow the claim, strengthen the test, and let the surprising results lead.",
    "Then this thesis can become a paper that a top journal will take seriously.",
], layers([
    ("Keep", "honest reporting, validated physics, reproducible runs", 2, ""),
    ("Narrow", "one claim per paper, three papers", 4, "key"),
    ("Strengthen", "real feeder, upper bound, ten seeds, locked test set", 4, ""),
    ("Lead with", "the surprising results: transfer failure, public model, income label", 4, ""),
]), hold=2.5)

if __name__ == "__main__":
    OUT.write_text(B.build().replace("GovGridMARL research story", "GovGridMARL examiner's review"), encoding="utf-8")
    words = sum(len(" ".join(s["say"]).split()) for s in B.SCENES)
    print(f"wrote {OUT.name}: {len(B.SCENES)} scenes, {sum(len(s['say']) for s in B.SCENES)} sentences, {words} words")
