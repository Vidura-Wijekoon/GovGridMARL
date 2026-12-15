"""Fifth narrated video: an examiner's progress review, four weeks before the progress presentation.

Status of the project on 10 December 2026, what is missing, and what to do before the
presentation in the first week of January. Reuses the helpers and the look of build_deck.py.
Output: govgridmarl_progress_critique.html

    python docs/video/build_progress_critique_deck.py

Numbers come from CURRENT_STAGE.md, docs/roadmap.md, docs/reports/data_and_stack_revision.md and
docs/reports/timetable_gap.md. The ratings, the plan and the advice are a reviewer's judgement.
The date of the presentation is as stated by the student; no other detail of it is assumed.
"""

from __future__ import annotations

from pathlib import Path

import build_deck as B
from build_deck import bars, big, cards, flow, note, split, stack

B.SCENES.clear()
B.PARTS[:] = [
    "Start",
    "1 · Where it stands",
    "2 · The criticism",
    "3 · What is left",
    "4 · Four weeks",
    "5 · The presentation",
    "6 · Verdict",
]
OUT = Path(__file__).with_name("govgridmarl_progress_critique.html")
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
.qs{display:grid;grid-template-columns:1fr 1fr;gap:8px 28px}
.q{display:grid;grid-template-columns:48px 1fr;gap:10px;align-items:baseline;font-size:23px;padding:8px 0;border-bottom:1.5px solid var(--bd)}
.q i{font:600 25px 'Fraunces',serif;color:var(--ac);font-style:normal}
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


# =============================================================== Start
scene(0, "A progress review, four weeks before the presentation", [
    "In this video I am again the examiner.",
    "The question today is different.",
    "A progress presentation is due in the first week of January, about four weeks from now.",
    "So I ask three things: where does the project really stand, what is still missing, and what must be done first.",
    "I use the project's own records, as they are on the tenth of December.",
], cards([
    ("Where it stands", "the plan, the results, and what changed this week", 4),
    ("What is missing", "seven criticisms, from the hardest to the simplest", 4, "key"),
    ("What comes first", "a plan for four weeks, and what to leave out", 4),
], cols=3) + note("Status: 10 December 2026. Numbers are the project's own. Ratings and advice are the examiner's judgement.", 5), cls="title")

scene(0, "The verdict first: ahead in work, behind in argument", [
    "Let me give the verdict first.",
    "The work is ahead of its timetable: one hundred and seven of one hundred and eighty tasks are done, with five months left.",
    "But this week the project found that its main results were measured with the wrong goal.",
    "That is a good discovery, and a late one.",
    "So the next four weeks are not for new features: they are for rebuilding the evidence on the corrected setting.",
], split(
    stack(big("107 of 180", "planned tasks done, month 7 of 12", 2, "ok"), note("About five weeks ahead of the plan on paper.", 2)),
    stack(big("7 months", "of results measured with the wrong goal", 3, "risk"), note("Found by the project itself on 9 and 10 December.", 4, "risk")),
    ratio="1fr 1.1fr"))

# =============================================================== 1 where it stands
scene(1, "The plan and the calendar", [
    "First, the plan.",
    "Phases one and two are done, but the gate of phase two still has no sign off in the records.",
    "In phase three, privacy is done, explanations are one third done, and the audit layer is not started.",
    "Phases four and five have not started, which is normal for December.",
    "On paper, the project is about five weeks ahead.",
], table("1.5fr 0.9fr 2.2fr", ["Phase", "Window", "State on 10 December"], [
    (["1 · Foundation and baseline", "Jun to Aug", ("done", "y")], 2, ""),
    (["2 · Fairness and safety", "Sep to Nov", ("done; gate sign-off pending", "m")], 2, ""),
    (["3 · Privacy, explanations, audit", "Dec to Feb", "privacy done · explanations 5 of 15 · audit not started"], 3, "key"),
    (["4 · Integration and compliance", "Mar to Apr", ("not started", "m")], 4, ""),
    (["5 · Submission", "May", ("not started", "m")], 4, ""),
]))

scene(1, "What is solid today", [
    "Before I criticise, let me say what is solid.",
    "The power flow of both networks is checked against a reference solver.",
    "The data are real days from two countries, split into training, validation and a locked test set.",
    "For every day, the best possible result is known, with a proof.",
    "And the project reports its failures as openly as its successes.",
], cards([
    ("Checked physics", "own solver agrees with the reference to nine decimal places", 2, "ok"),
    ("Real days", "5,566 London homes · 300 Australian homes · test set locked", 3, "ok"),
    ("A proven optimum", "upper bound for every day: nobody can do better", 4, "ok"),
    ("Honest reporting", "negative results stated · 89 automatic tests pass", 5, "ok"),
], cols=4))

scene(1, "What changed in the last two days", [
    "Now the last two days.",
    "After the first review, the test setting was rebuilt: a real feeder, real days, and a proven optimum.",
    "On that setting, a fixed timetable beat the learners.",
    "Three experiments then showed why: the reward measured the squared load of every half hour, and not the peak of the day.",
    "With the corrected reward, the learner moved from sixty-two to eighty-five percent of the optimum.",
], flow([
    ("node", "New setting", "feeder, real days, optimum", 2, ""),
    ("arrow", "9 Dec", 3),
    ("node", "Timetable wins", "12.4 % against 9.1 %", 3, "risk"),
    ("arrow", "18 runs", 4),
    ("node", "Wrong goal found", "reward corrected", 5, "key"),
]) + note("Longer training changed nothing. One network per agent helped only after the goal was corrected.", 4))

scene(1, "The scoreboard today: London homes never seen in training", [
    "Here is the scoreboard today, on London homes the controllers never saw.",
    "The best possible plan cuts the peak by fourteen point seven percent.",
    "The corrected learner reaches twelve and a half percent, level with the fixed timetable.",
    "The December learner reached nine percent.",
    "And the hand written rule reached seven.",
], bars([
    ("Best possible plan", 14.69, "14.7 %", "ok", 2),
    ("Learner, corrected goal, one network per agent", 12.46, "12.5 %", "key", 3),
    ("Fixed timetable", 12.36, "12.4 %", "", 3),
    ("Learner, corrected goal, shared network", 11.89, "11.9 %", "", 3),
    ("Learner, December goal", 9.07, "9.1 %", "dim", 4),
    ("Rule with shield", 7.06, "7.1 %", "dim", 5),
], 17, wlabel=520) + note("36 validation days, 3 seeds per learner, 95 % intervals about ± 0.5 points.", 1))

scene(1, "And on Australian homes, without retraining", [
    "The same policies were then applied to Australian homes, without retraining.",
    "There, the corrected learner reaches thirteen percent.",
    "The fixed timetable reaches eight and a half.",
    "So the learner is the only controller that works in both places.",
    "This is the strongest result the project has today.",
], bars([
    ("Best possible plan", 17.68, "17.7 %", "ok", 1),
    ("Learner, corrected goal, shared network", 13.13, "13.1 %", "key", 2),
    ("Learner, corrected goal, one network per agent", 12.18, "12.2 %", "", 2),
    ("Learner, December goal", 10.86, "10.9 %", "dim", 2),
    ("Fixed timetable", 8.51, "8.5 %", "risk", 3),
], 21, wlabel=520) + note("22 validation days, 62 Australian households, policies trained on London homes only.", 5))

# =============================================================== 2 criticism
scene(2, "Criticism 1: seven months were measured with the wrong goal", [
    "Now my criticism, and I begin with the hardest point.",
    "The reward with the wrong goal was not new in December.",
    "It was used in every experiment since the third month.",
    "So the fairness result, the safety result, the privacy result and the explanations all describe a controller that spreads its action over the whole day.",
    "None of them can be presented in January as final.",
], table("1.3fr 1fr 1fr 1.3fr", ["Result", "Reward used", "Network", "For January"], [
    (["Fairness (month 4)", "squared load", "14-bus grid", ("to be shown again", "n")], 4, ""),
    (["Safety (month 5)", "squared load", "14-bus grid", ("to be shown again", "n")], 4, ""),
    (["Privacy (month 7)", "squared load", "14-bus grid", ("to be shown again", "n")], 4, ""),
    (["Explanations (month 8)", "squared load", "14-bus grid", ("to be shown again", "n")], 4, ""),
    (["Peak and voltage (December)", "daily peak", "33-bus feeder", ("current", "y")], 5, "key"),
]))

scene(2, "Criticism 2: the thesis has two halves that do not meet", [
    "The second point makes this worse.",
    "Those chapters were also measured on the transmission grid, where homes are eight percent of the load.",
    "The new evidence is on the feeder.",
    "So today the thesis has two halves that do not meet.",
    "A panel will see this in the first five minutes.",
], split(
    cards([("The old half", "14-bus transmission grid · synthetic days · squared-load reward · target 15 %", 2, "risk"), ("It carries", "fairness, safety, privacy, explanations", 2)], cols=1),
    cards([("The new half", "33-bus feeder · real days · daily-peak reward · share of the optimum", 3, "ok"), ("It carries", "peak reduction and voltage only", 4, "key")], cols=1),
    ratio="1fr 1fr"))

scene(2, "Criticism 3: the new evidence is thin", [
    "Third, the new evidence is thin.",
    "Every new number rests on three random seeds.",
    "The corrected reward was chosen after looking at the validation days, so those days are no longer a clean test.",
    "The Australian result rests on sixty-two households.",
    "And there is one feeder, one season, and one family of learning methods.",
], cards([
    ("3 seeds", "per learner, 200,000 training steps", 2, "risk"),
    ("Validation days used twice", "to choose the reward, and to report it", 3, "risk"),
    ("62 households", "behind the Australian result", 4, "risk"),
    ("One of each", "one feeder · one season · one family of learners", 5, "risk"),
], cols=4) + note("The locked test set is still untouched. That is the one clean estimate left, so keep it closed.", 3, "ok"))

scene(2, "Criticism 4: level with a timetable is not yet a victory", [
    "Fourth, be careful with the word level.",
    "In London, the best learner and the fixed timetable are equal, and a timetable needs no learning at all.",
    "The case for learning rests on two things: fewer voltage problems, and the transfer to Australia.",
    "Both are real, and both come from small samples.",
    "And the learner still switches off more than twice the energy of the best plan, so part of the possible gain is lost.",
], split(
    table("1.5fr 1fr 1fr", ["London", "Learner", "Timetable"], [
        (["Peak cut", "12.5 %", "12.4 %"], 2, ""),
        (["Low-voltage half-hours per day", ("0.5", "y"), "0.9"], 3, ""),
        (["Australia, peak cut", ("12.2 to 13.1 %", "y"), "8.5 %"], 3, ""),
    ]),
    bars([("Best plan", 2.1, "2.1 %", "ok", 5), ("Timetable", 2.8, "2.8 %", "", 5), ("Learner", 5.3, "5.3 %", "risk", 5)], 7, wlabel=150, wval=100),
    ratio="1.5fr 1fr") + note("Right: share of the day's energy that is switched off.", 5))

scene(2, "Criticism 5: the flexible share is still an assumption", [
    "Fifth, the most important input is still assumed.",
    "The experiments give households a flexible share of fifteen to thirty-five percent.",
    "The project's own measurement says that households delivered about five percent under a price signal.",
    "With that value, the best possible peak cut is seven percent, and not fifteen.",
    "A panel member from power systems will ask about this first.",
], bars([
    ("Assumed shares", 15.3, "15.3 %", "", 2),
    ("Measured hot-water shares", 14.9, "14.9 %", "key", 2),
    ("What households delivered under a price", 6.9, "6.9 %", "risk", 4),
], 18, wlabel=470) + note("Best possible peak cut on the feeder under three assumptions about flexibility. 12 validation days.", 3))

scene(2, "Criticism 6: the record of supervision has gaps", [
    "Sixth, a point about process, and not about science.",
    "The project records show no sign off for the gate of phase two.",
    "The notes of meetings three and four have no outcome, and meetings five and six were not held.",
    "And the largest change of the whole project, this revision, has not been seen by the supervisor.",
    "A progress presentation is not the place for a supervisor to hear such news for the first time.",
], table("1.6fr 1.4fr", ["Item", "What the records say"], [
    (["Gate of phase two", ("sign-off pending", "n")], 2, ""),
    (["Supervisor meetings 3 and 4", ("outcome left blank", "n")], 3, ""),
    (["Supervisor meetings 5 and 6", ("not held", "n")], 3, ""),
    (["Revision of 9 and 10 December", ("not yet shown to the supervisor", "n")], 4, "key"),
]))

scene(2, "Criticism 7: the new work is not saved", [
    "Seventh, and this one is simple.",
    "None of the work of the last two days is committed.",
    "Almost fifty files are changed or new, and the result tables exist only on one laptop.",
    "Last night, that laptop ran out of memory during training.",
    "Commit the code today, and copy the results to a second place.",
], split(
    stack(big("48 files", "changed or new, not committed", 3, "risk"), note("Last commit: 3 December.", 2)),
    cards([("Results", "tables, trained policies and logs are outside version control, on one disk", 3, "risk"), ("Today", "commit the code · copy the results folder to a second place", 5, "key")], cols=1),
    ratio="1fr 1.2fr"))

# =============================================================== 3 what is left
scene(3, "What is left in the plan", [
    "Now, what is left.",
    "Seventy-three of the one hundred and eighty tasks are open.",
    "Ten belong to the explanation month, fifteen to the audit layer, and forty-five to integration, evaluation and submission.",
    "Three are sign offs and meetings from earlier months.",
    "That would be comfortable, if nothing had to be repeated.",
], bars([
    ("Earlier months: sign-offs, meetings", 3, "3", "risk", 4),
    ("Month 8 · Explanations (January)", 10, "10", "key", 3),
    ("Month 9 · Audit layer (February)", 15, "15", "", 3),
    ("Month 10 · Integration (March)", 15, "15", "", 3),
    ("Month 11 · Evaluation and write-up (April)", 15, "15", "", 3),
    ("Month 12 · Submission (May)", 15, "15", "", 3),
], 16, unit="", wlabel=470, wval=70) + note("Open tasks by month. Total 73 of 180.", 2))

scene(3, "The debt that the revision created", [
    "But something does have to be repeated.",
    "The revision created a debt that is not in the plan.",
    "The comparison of methods, fairness, safety, privacy and the explanations must all be shown again on the feeder, with the corrected reward.",
    "Two older requests are also open: a learner from another family, and a physical model of the flexible devices.",
    "My estimate is three to four weeks of extra work, most of it computer time.",
], table("1.7fr 1.6fr 0.8fr", ["To be shown again or added", "On the corrected setting", "Before January?"], [
    (["Comparison of the learners", "three learners · 5 seeds", ("yes", "y")], 3, "key"),
    (["Fairness", "fairness term added to the reward", ("yes", "y")], 3, ""),
    (["Safety", "voltage constraint added", ("yes", "y")], 3, ""),
    (["Privacy", "federated learning with privacy", ("a check", "m")], 3, ""),
    (["Explanations", "fidelity for the corrected controller", ("a check", "m")], 3, ""),
    (["A learner from another family", "value-based method", ("after", "n")], 4, ""),
    (["Device model for flexibility", "hot water and heating", ("after", "n")], 4, ""),
]), cls="tight")

scene(3, "What can wait until after January", [
    "Not everything is urgent.",
    "The audit layer is planned for February, and it can stay there.",
    "Ten seeds for every experiment can wait: five seeds on the headline result are enough for now.",
    "The device model and the second family of learners belong to the journal paper.",
    "And the locked test set waits until the very end.",
], cards([
    ("Audit layer", "planned for February: leave it there", 2),
    ("Ten seeds everywhere", "five on the headline are enough for a progress review", 3),
    ("Device model · other learners", "needed for the paper, not for January", 4),
    ("The test set", "opened once, for the final thesis table", 5, "key"),
], cols=4))

# =============================================================== 4 four weeks
scene(4, "The rule: one setting, one reward, one table", [
    "So what should happen in the four weeks to the presentation?",
    "One rule: freeze one setting, one reward, and one results table.",
    "The setting is the feeder with real days.",
    "The reward is the daily peak.",
    "Every experiment from now on fills one row of that single table.",
], table("1.5fr 1fr 1fr 1fr 1fr", ["Controller", "Share of optimum", "Low voltage", "Fairness", "Transfer"], [
    (["Fixed timetable", "84 %", "0.9", "0.98", "48 %"], 2, ""),
    (["Learner, shared network", "81 %", "0.5", "0.96", "74 %"], 2, "key"),
    (["Learner, separate networks", "85 %", "0.5", "0.96", "69 %"], 2, ""),
    (["+ fairness term", ("?", "m"), ("?", "m"), ("?", "m"), ("?", "m")], 5, ""),
    (["+ voltage constraint", ("?", "m"), ("?", "m"), ("?", "m"), ("?", "m")], 5, ""),
    (["+ privacy", ("?", "m"), ("?", "m"), ("?", "m"), ("?", "m")], 5, ""),
]) + note("Low voltage: half-hours per day. Fairness: Jain index. Transfer: share of optimum in Australia.", 2), cls="tight")

scene(4, "Week 1, 10 to 16 December: secure and decide", [
    "Week one is for securing and deciding.",
    "Commit the code, and back up the results.",
    "Meet the supervisor, and bring four decisions: the setting, the reward, the headline claim, and the open gate.",
    "Then start the comparison of the learners under the new reward, with five seeds instead of three.",
    "That is about fourteen new training runs, or two nights on the laptop.",
], cards([
    ("Secure", "commit the code · copy the results", 2, "risk"),
    ("Decide with the supervisor", "the setting · the reward · the headline claim · the open gate", 3, "key"),
    ("Run", "independent, shared critic, constrained learners · 5 seeds · about 14 runs", 4),
], cols=3))

scene(4, "Week 2, 17 to 23 December: fairness and safety on the feeder", [
    "Week two brings back the two oldest claims.",
    "Add the fairness term to the corrected reward, and measure what it costs in peak reduction.",
    "Add the voltage constraint, and see if it now removes the last low voltage half hours.",
    "Also test a small cost on switched off energy, to come closer to the optimum.",
    "These are about eighteen runs, or three nights.",
], cards([
    ("Fairness", "what does an even burden cost, now that the goal is right?", 2),
    ("Safety", "does the constraint remove the last 0.5 low-voltage half-hours?", 3),
    ("Energy cost", "the learner switches off 5.3 %, the best plan 2.1 %", 4, "key"),
], cols=3) + note("About 18 runs.", 5))

scene(4, "Week 3, 24 to 30 December: privacy and explanations, as a check", [
    "Week three is for the two newest chapters, but only as a check.",
    "Run the federated learner with privacy on the feeder, with three seeds.",
    "Recompute how well the explanations describe the corrected controller.",
    "The aim is one honest sentence for each: does the earlier finding hold, or not?",
    "If time is short, this is the week to cut.",
], cards([
    ("Privacy", "federated learning at epsilon 1 on the feeder · 3 seeds · about 9 runs", 2),
    ("Explanations", "fidelity of the top five features for the corrected controller · no training", 3),
    ("The aim", "one sentence each: the earlier finding holds, or it does not", 4, "key"),
], cols=3) + note("The first thing to drop if the earlier weeks run late.", 5, "risk"))

scene(4, "Week 4: write, rehearse, and stop experimenting", [
    "The last week has no new experiments.",
    "Write a two page progress report, and build the slides from the single table.",
    "Rehearse once in front of someone who will interrupt you.",
    "Prepare one backup slide for each of the seven criticisms in this video.",
    "And freeze the numbers three days before the presentation.",
], layers([
    ("Write", "a two-page progress report, and slides built from the one table", 2, ""),
    ("Rehearse", "once, with someone who interrupts", 3, ""),
    ("Prepare", "one backup slide for each of the seven criticisms", 4, "key"),
    ("Freeze", "no number changes in the last three days", 5, ""),
]))

scene(4, "Is there enough computer time?", [
    "Is there enough computer time?",
    "Last night, eighteen runs took about six hours, on a laptop that was busy with other work.",
    "The plan needs about fifty runs, so six or seven nights.",
    "That fits into four weeks, with room for one repeat.",
    "It does not fit if every experiment is run twice, so write the list before you start.",
], split(
    bars([("Week 1", 14, "14 runs", "", 3), ("Week 2", 18, "18 runs", "", 3), ("Week 3", 9, "9 runs", "", 3), ("Reserve", 10, "10 runs", "dim", 4)], 20, unit="", wlabel=130, wval=110),
    stack(big("3 runs an hour", "measured on 9 and 10 December", 2, ""), note("At most 12 runs at once: 15 exhausted the memory.", 5, "risk")),
    ratio="1.2fr 1fr"))

scene(4, "What not to do before January", [
    "It is just as important to say what not to do.",
    "Do not open the test set.",
    "Do not start the audit layer, and do not add a new dataset or a new network.",
    "Do not run ten seeds of everything.",
    "And do not submit a paper before the single table is full.",
], table("1.3fr 2fr", ["Do not", "Because"], [
    (["Open the test set", "it is the only clean estimate left, and it is for the final table"], 2, "key"),
    (["Start the audit layer", "it is planned for February"], 3, ""),
    (["Add datasets or networks", "the setting is frozen"], 3, ""),
    (["Run ten seeds of everything", "five on the headline are enough now"], 4, ""),
    (["Submit a paper", "evidence first"], 5, ""),
]))

# =============================================================== 5 presentation
scene(5, "The story in five slides", [
    "Now the presentation itself.",
    "The story fits on five slides.",
    "The question, the setting, and the finding of December come first.",
    "Then say openly which earlier results must be shown again.",
    "And close with the plan to May.",
], layers([
    ("1 · The question", "can learning agents cut the evening peak fairly, safely and privately?", 3, ""),
    ("2 · The setting", "a real feeder, real days from two countries, a proven optimum", 3, ""),
    ("3 · The finding", "the reward measured the wrong goal; corrected: 62 % to 85 % of the optimum", 3, "key"),
    ("4 · What must be redone", "fairness, safety, privacy and explanations on the corrected setting", 4, ""),
    ("5 · The plan to May", "what is done, what is open, and what was cut", 5, ""),
]))

scene(5, "What you may claim, and what you may not", [
    "Be exact about your claims.",
    "You may say that the learner reaches about eighty-five percent of a proven optimum, on homes it has never seen.",
    "You may say that it works on Australian homes, where a timetable fails.",
    "You may not say that the fifteen percent target is met, because it cannot be met on real days.",
    "And you may not call the new controller fair, safe or private, until that is measured on the new setting.",
], split(
    cards([("You may say", "“85 % of a proven optimum on unseen homes”", 2, "ok"), ("You may say", "“it transfers where a timetable fails”", 3, "ok"), ("You may say", "“we found and corrected our own error”", 3, "ok")], cols=1),
    cards([("Do not say", "“the 15 % target is met”", 4, "risk"), ("Do not say", "“fair, safe and private” for the new controller", 5, "risk"), ("Do not say", "“tested”: these are validation days", 5, "risk")], cols=1),
    ratio="1fr 1fr"))

scene(5, "Eight questions the panel will ask", [
    "Here are the questions I would ask as a member of the panel.",
    "Why did seven months of results use a reward that does not measure your metric?",
    "Why should I trust a number that you chose on the same days?",
    "If a timetable is just as good in London, why learn at all?",
    "Prepare one sentence for each of the eight, and say it without slides.",
], questions([
    ("Why did seven months of results use the wrong reward?", 2),
    ("Why trust a number chosen on the same days?", 3),
    ("If a timetable is as good, why learn?", 4),
    ("What is your flexible share based on?", 5),
    ("Which earlier results still hold?", 5),
    ("How far are you from the optimum, and why?", 5),
    ("What is the one contribution of this thesis?", 5),
    ("Will you finish by May, and what was cut?", 5),
]))

# =============================================================== 6 verdict
scene(6, "Readiness for the presentation", [
    "Here is my rating of the readiness.",
    "The technical base is strong, and it will stay strong.",
    "The evidence for the headline is thin today, and five seeds and the single table make it adequate.",
    "The story is split today, and it becomes one story if weeks one to three are done.",
    "The record of supervision is the weakest point, and only a meeting this week repairs it.",
], table("1.4fr 1fr 1.6fr", ["Area", "Today", "By January, if the plan is followed"], [
    (["Technical base", ("strong", "y"), ("strong", "y")], 2, ""),
    (["Evidence for the headline", ("thin", "n"), "adequate: 5 seeds, one table"], 3, ""),
    (["One consistent story", ("split in two", "n"), "adequate: old claims shown again"], 4, ""),
    (["Record of supervision", ("weak", "n"), "repaired only by a meeting in week 1"], 5, "key"),
    (["Time to May", "adequate", "adequate, if the scope is cut"], 5, ""),
]) + note("An examiner's judgement, not a measurement.", 1))

scene(6, "Final word: build on the mistake you found", [
    "My final word.",
    "The best thing in this project is that it found its own mistake, and reported it.",
    "Many projects never do.",
    "But a discovery made in December must become evidence by January.",
    "Freeze the setting, fill the one table, speak to your supervisor this week, and you will stand in front of the panel with a story that holds.",
], layers([
    ("This week", "commit · back up · meet the supervisor", 5, "key"),
    ("Weeks 1 to 3", "fill the one table on the corrected setting", 5, ""),
    ("Week 4", "write, rehearse, freeze", 5, ""),
    ("Keep", "the test set closed, and the reporting honest", 2, ""),
]), hold=2.5)

if __name__ == "__main__":
    OUT.write_text(B.build().replace("GovGridMARL research story", "GovGridMARL progress review"), encoding="utf-8")
    words = sum(len(" ".join(s["say"]).split()) for s in B.SCENES)
    print(f"wrote {OUT.name}: {len(B.SCENES)} scenes, {sum(len(s['say']) for s in B.SCENES)} sentences, {words} words")
