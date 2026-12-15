# Narrated research video

Six videos. `GovGridMARL_evidence.mp4` (build_evidence_deck.py, 25 scenes, about 11 minutes) explains the evidence batch of 10 December 2026: 64 training runs on the corrected reward, four sets of evaluation days, what was confirmed, what did not carry over, and what is still open; its numbers come from `docs/reports/december_evidence.md`. `GovGridMARL_progress_critique.mp4` (build_progress_critique_deck.py, 29 scenes, about 12 minutes) is an examiner's progress review of 10 December 2026: the state of the project, seven criticisms, what is left, and a four-week plan to the progress presentation in the first week of January; its numbers come from `CURRENT_STAGE.md` and `docs/reports/timetable_gap.md`, its ratings and plan are a reviewer's judgement; it was made before the evidence batch, so its counts (three seeds) are older than the evidence video. `GovGridMARL_revision.mp4` (build_revision_deck.py, 37 scenes, about 17 minutes) explains what was changed in the data and the test setting after the critical review, and the new results of 9 December 2026; its numbers come from `results/tables/feeder_val_stats.csv`, `feeder_benchmark_val_*.csv`, `revision_*.csv` and `data/processed/real_flexibility.json`. `GovGridMARL_critique.mp4` (build_critique_deck.py, about 22 minutes) is an examiner's critical review of the project with a path to a Q1 journal paper; its scores and advice are a reviewer's judgement, its numbers come from the project reports. `GovGridMARL_methods.mp4` (build_methods_deck.py, about 22 minutes) covers the datasets, the power-system equations, the methods used and the methods planned. `GovGridMARL_research_story.mp4` explains the research from Month 1 to the start of Month 8 in plain
language: 47 scenes, 227 narrated sentences, burned-in captions, about 20 minutes.

| File | Role |
|---|---|
| `build_deck.py` | Script and visuals. Every scene holds its narration and its picture. |
| `govgridmarl_research_story.html` | The generated deck (open in a browser to see the scenes). |
| `make_voice.py` | Offline voice-over with the Piper neural voice `en_GB-alan-medium`. No text leaves the machine. |

Rebuild:

```bash
python docs/video/build_deck.py
visual-explainer-video docs/video/govgridmarl_research_story.html --lines > lines.tsv
python docs/video/make_voice.py lines.tsv clips <voice.onnx> 1.06
visual-explainer-video docs/video/govgridmarl_research_story.html docs/video/GovGridMARL_research_story.mp4 --voice clips --captions --fps 24
```

Needs `ffmpeg`, `ffprobe`, `playwright-core` and Chrome. The numbers come from `results/tables` as
summarised in `CURRENT_STAGE.md`. After a change to the results, edit the scene in `build_deck.py`;
only the changed sentences need new voice clips.

Audio: each `GovGridMARL_<name>.mp4` carries MP3 audio, which plays in VS Code's preview and in
ordinary players. `GovGridMARL_<name>_aac.mp4` is the same video with AAC audio (VS Code shows
it without sound).
