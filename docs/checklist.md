# Weekly checklist

Roles and timeline: [plan.md](../plan.md), sections 4 and 5. Final presentation: **Tue Dec 22, 2026**.

Tick a box (edit this file on GitHub, or locally and push) when the task is merged into main, or done for tasks without code.

**Status updated Mon Dec 14** (Dec 12 notes kept below them). Notes in *italics* say where each open task stands. New tasks are in [Added Dec 12](#added-dec-12) and [Added Dec 14](#added-dec-14) at the end. Open pull requests: #16 unreadable videos, #17 report chapters + score table, #18 pedestrian false alarm, #19 real-weather test + round-3 clips (+ draft labels and scores, Dec 15), #20 this checklist, #21 amb06 contact, #22 same-moment stops, #23 tracking-noise stops, #24 fallen-object false alarms, #25 emergency-vehicle lights. All of them together can be tried on branch `ming/preview-all` (do not merge that branch).

## CP0 · Tue Dec 1 · Plan and setup

**Goal:** Agree on roles and the final date. Everyone can download the videos and run the project.

- [ ] **Everyone**: Download the videos and run the project once
  pip install -r requirements.txt, then python scripts/videos.py pull (Windows: scripts\windows\videos_pull.bat), then python scripts/run_pipeline.py "data/third_person/Data_7.mp4" --max-frames 300. Post any error in the group chat.
  *Dec 12: MING ran it on Dec 1 on a laptop (CPU only; live alerts need yolo11n or 640 px to reach 8 fps). Others not confirmed.*
- [ ] **Everyone**: Confirm roles and the final date at the meeting
  plan.md section 7. Final presentation is Tue Dec 22. After the meeting Alice changes the plan status to confirmed.
  *Dec 12: plan.md still says "draft"; section 7 still has 3 open questions (roles, report format, TTS). The TTS question is answered: the browser voice on /driver.*
- [x] **Akmal**: Put the weekly checklists on GitHub
  Pull request: docs/checklist.md with tick boxes per checkpoint, and the final date plus a link in plan.md. Commit: `docs/checklist.md, plan.md`

## CP1 · Tue Dec 8 · Label the data

**Goal:** All 9 videos labelled and cross-checked, Data_2 and Data_7 processed, alert sound on the driver screen.

- [x] **Alice**: Rename data/Thrid-Person View to data/third_person (done 12/11)
  plan.md section 3, point 2. Update .gitignore, README and eval/annotations/videos.csv. The docs/add-project-doc branch is merged and can be deleted. Commit: `.gitignore, README.md, videos.csv`
- [ ] **Everyone**: Label all 9 videos (2-3 each) and cross-check
  Format: docs/annotation-format.md, templates in eval/annotations/. Done when every row in videos.csv says checked. Commit: `eval/annotations/`
  *Dec 14: PR #19 registers 21 more clips (18 bad-weather, 3 ambulance) as `todo`; upload them once with `scripts\windows\upload_testset3.bat` on MING's laptop (the cloud upload is blocked from Claude's side). None of them is labelled yet. data2 still waits for a teammate check.*
  *Dec 12: 4 videos in videos.csv. data7, v010, v011 checked by Morris (12/12). **data2 still waits for a teammate check** (status done, labelled by Claude). The other 5 videos (v3 crash compilation and the rest, labels only in eval/v3_gt.json) are not in videos.csv / events.csv yet.*
- [x] **John**: Run the full pipeline on Data_2 and Data_7 (done 12/9, eval/results/data2_events.json, data7_events.json)
  Done when eval/results/ has events.json for both videos. Commit: `eval/results/`
- [x] **Akmal**: Alert sound + English voice on the driver screen
  web/driver.html already speaks Mandarin with the browser voice. Add a beep before it (1 for caution, 3 for danger) and an English option. Browser voice needs no install, which also answers the TTS question in plan.md section 7. Commit: `web/driver.html`
- [x] **Morris**: List why 4 of 6 labelled crashes are missed (done 12/11: docs/progress-2026-12-15.md section 4; tree crash now caught, 2/6)
  Prep for rule tuning: compare eval/results/v3_crash_compilation_events.json with eval/v3_gt.json using eval/eval_gt.py. For each miss: time, which rule should fire, why it didn't. Commit: `eval/results/missed_events.md`

## CP2 · Tue Dec 15 · Improve and measure

Updated plan and priorities (Dec 11): [progress-2026-12-15.md](progress-2026-12-15.md), section 6.

**Goal:** Fine-tuned YOLO, better accident recall, GPU speed and a score table for every video.

- [ ] **John**: Bigger detector, then fine-tune YOLO, on Google Colab (T4)
  *Dec 14: bigger detector done on Colab T4 (eval/results/colab_t4/): yolo11x and top-half tiling both stay at 3/7 on Data_2, yolo11x adds false alarms. Fine-tuning not started; it is the only lever left for the far scooter crashes, probably too late for Dec 22.*
  No one has an NVIDIA GPU: [colab.md](colab.md) sections 2-3. First try yolo11x and --tile-top on Data_2 (baseline recall 3/7; misses at 62.5, 81.5, 140.5 s), then fine-tune if time allows. Before/after recall and Data_7 false alarms in the commit message. Commit: `eval/results/`, README
  *Dec 12: not started. On CPU, --tile-top 0.5 alone kept the 140.5 s rider for 3.2 s but still missed it (progress doc section 7A). This is the main lever left for recall.*
- [x] **Morris**: Tune rules from the labels: accident recall above 2/6 (target met: Data_2 3/7, 0 false alarms)
  No more false alarms than before. Put the numbers in the commit message, e.g. 'brake threshold 0.3 to 0.25, recall 2/6 to 3/6'. Commit: `src/reason.py`
  *Dec 12: partly done on Dec 11 (Claude): Data_2 3/7 with 0 false alarms, v010 type errors 3 to 0, v011 3/3, ablation table done. Still open: the 112.5 s stop (rule D needs stop-line positions, not merged) and the false alarms in the ambulance clips (see Added Dec 12).*
- [x] **Akmal**: Measure GPU speed on Google Colab (T4) (done 12/13: eval/results/colab_t4/)
  No one has an NVIDIA GPU, so use Colab: [colab.md](colab.md) section 1. Put fps and latency in README, marked "Colab T4". Commit: `README.md`
  *Dec 13: done on Colab T4: yolo11m at 1280 16.1 fps, yolo11n at 640 21.7 fps (README). Laptop CPU for reference: about 2.3 fps with yolo11s at 960, about 8.6 fps at 640.*
- [ ] **Alice**: Score table for every video
  Recall and false alarms per video, in README's progress section. Commit: `README.md, eval/results/`
  *Dec 14: added to README (English and Chinese) in PR #17: data2 3/7, data7 0 false, v010 1/1, v011 3/3, paper dataset 8/29. Tick after merge; add the round-3 clips once labelled.*
  *Dec 12: the table exists in progress-2026-12-15.md sections 3 and 7 (data2, data7, v010, v011) but not in README yet. Add the 3 ambulance clips once they are labelled.*
- [ ] **Everyone**: Merge all pull requests into main by Sun Dec 13 (due Sun Dec 13)
  Then one person runs the pipeline from a fresh clone of main.
  *Dec 14: four new PRs are open (#16-#19). Merged branches that can be deleted: `MING10891113-patch-1`, `akmal/beep-replay-picker`, `akmal/one-click-bats`, `ming/checklist-dec12`, `ming/image-enhance`, `ming/split-clips` (the branch owner or MING deletes them on GitHub).*
  *Dec 12: no open pull requests. Branches already merged or closed and safe to delete: `docs/add-project-doc`, `morris/python313-ssl-fix`, `akmal/beep-replay-picker`, `akmal/one-click-bats`, `MING10891113-patch-1`, `ming/review-direct-pushes`, `claude/ablation`, `claude/far-riders`, `claude/fallen-object-fp`. `claude/youthful-planck-pcxf48` (old Data_2/Data_7 draft labels) is replaced by events.csv and can go too. Fresh-clone run still to do.*

## Final · Tue Dec 22 · Enhance, write, present

**Goal:** Rain/night enhancement numbers, live demo, report chapters, final slides. Final presentation Tue Dec 22.

- [ ] **John**: Rain/night image enhancement experiment
  With Morris. Night mode in realtime.py already lowers thresholds; this is enhancing the image before YOLO. Before/after detection numbers. Commit: `src/`
  *Dec 14: done. Synthetic test merged (PR #14). Real clips in PR #19: on 18 real snow/ice/rain/night clips the clean-up changes almost nothing (8.24 → 8.25 boxes per frame, alerts 10 → 9), so the synthetic gains do not carry over. Written into report 4.3. Tick after #19 is merged.*
  *Dec 12: first version on branch `ming/image-enhance` (`--enhance auto`, src/enhance.py). Synthetic test: rain 54% → 82%, compression 68% → 79%, blur 79% → 82%, noise 0.002/0.005/0.010: 91→97%, 84→91%, 77→83%, night 78% → 80%, glare no gain (eval/results/enhance.md). Data_2 and Data_7 give identical alerts with it on. Still to do: real rain/night clips with labels; 10 candidates (rain ×7, night, snow, fog) are in TestSet/candidates3.json on MING's laptop, run `run_collect3.bat` to download.*
- [ ] **Morris**: Check the enhancement effect on alerts
  With John: recall and false alarms on night/rain videos before and after. Commit: `eval/results/`
  *Dec 14: alert counts before/after are in PR #19 (same alerts except one HARD_DECEL). Recall needs the round-3 clips labelled first.*
- [ ] **Akmal**: Live demo: camera stream to driver screen with voice (due Sun Dec 20)
  scripts/windows/run_web.bat taipei:<camera> or a webcam; a phone opens /driver. Record a backup video in case Wi-Fi fails. Commit: `docs/ (demo video link)`
- [ ] **Everyone**: Report chapter drafts in docs/report/ (due Sat Dec 19)
  *Dec 14: every chapter has a first draft. 3 and 4 on main; 1, 2, 5, 6 and references.md in PR #17. Each owner now edits their chapter.*
  Alice 1, 3.2, 4.1-4.2, 6. John 3.3, 4.3. Morris 3.4, 4.4. Akmal 3.1, 5. Everyone: 2 (related work for your own module). Commit: `docs/report/`
- [ ] **Alice**: Final report and final slides
  Merge the chapters, final numbers, demo video. Commit: `docs/report/, docs/presentation/`
- [ ] **Everyone**: Rehearse Mon Dec 21, present Tue Dec 22
  Everyone speaks; run the demo live once at rehearsal.

## Added Dec 12

Found while testing three new ambulance clips from TestSet (amb06, amb17, amb20; all three are crashes involving an ambulance). Best possible setting: yolo11s at 960, every frame analysed.

| Clip | What happens | System result |
|---|---|---|
| amb06 | ~7 s: ambulance enters from the left and hits a white car | Caught as HARD_DECEL (L1) at 7.5 s, should be ACCIDENT (L2). 5 false MOTO_CRASH at 26-51 s: bystanders walking, crouching, running (Dec 14: 1 left on main, 0 with PR #18) |
| amb17 | ~10-12 s: ambulance rolls over, far right | Missed. HARD_DECEL at 11 s on car #150 (Dec 14: not a false alarm, the car really drove in and stopped) |
| amb20 | ~5-6 s: ambulance hit and overturned, far top left | Missed. Ambulance detected as truck, lost once overturned |

No EMERGENCY_VEHICLE alert in any of them (daylight, no visible flashing lights).

- [ ] **Morris**: Pedestrians must not trigger MOTO_CRASH (Dec 14: done in PR #18; tick after merge)
  amb06: 5 false L2 alerts from bystanders. Require a motorcycle or bicycle track next to the rider. Check Data_2 recall stays 3/7. Commit: `src/reason.py`
- [x] **Morris**: Parked cars must not trigger HARD_DECEL (Dec 14: closed, nothing to fix)
  amb17 11 s: checked the track and the picture: car #150 drove in from the left and stopped while the ambulance crashed further right. A real stop, so the caution alert is fair.
- [ ] **Akmal**: Clear error for videos OpenCV cannot read (Dec 14: done in PR #16, also keeps the web console running; tick after merge. The round-3 download already came as H.264)
  amb06 is AV1: the program reads 0 frames and ends with 0 alerts, which looks like "nothing happened". Stop with a message that names the codec and the ffmpeg command to convert it; make the test-set download prefer H.264. Commit: `src/`, TestSet download script
- [ ] **Alice**: Register and label the ambulance clips (Dec 14: registered in PR #19 with amb06 converted to H.264; upload with `upload_testset3.bat`; labels still to do)
  Convert amb06 to H.264, push all three with `scripts/videos.py push`, add rows to videos.csv and events.csv (times above are a first guess, please check). Commit: `eval/annotations/`
- [x] **Morris**: Compare with the paper's dataset (done Dec 14: video level 8/29, eval/results/paper/, report 4.5; the paper's own numbers still to copy in)
  Ghahremannezhad 2022, GitHub hadi-ghnd/AccidentDetection. Convert to eval_gt format and run our system. Commit: `eval/results/`
- [ ] **John**: Far and overturned vehicles (with the Colab task)
  amb17 and amb20 fail for the same reason as Data_2 62.5/81.5/140.5 s: small, far vehicles are not detected. Include these clips in the before/after numbers.

## Added Dec 14

From the real bad-weather test (PR #19) and the pedestrian fix (PR #18).

- [ ] **Everyone**: Review and merge PRs #16-#25
  Each has the test numbers in its description. #17 and #20 are text only; #16, #18, #21, #22 touch `src/`. Merging one may make the others show a conflict in `docs/team-activity/` (the upload bot's record); keep both sides.
- [ ] **MING**: Upload the round-3 clips
  After #19 is merged: `scripts\windows\upload_testset3.bat`, then commit `eval/annotations/videos.csv` on a branch and open a PR.
- [ ] **Alice**: Check the round-3 labels (Dec 15: draft labels for 19 clips by Claude in PR #19, `eval/gt/w*_gt.json`, `amb*_gt.json`; realtime scores in `eval/results/testset3/`: crash 2/5, emergency vehicle 1/2, 0 false alarms. w03_01/w03_02 excluded as TV edits, w01 re-cut. Check the times by eye, then set `status` to checked)
  `eval/annotations/events.csv`. Most useful first: w07_01 (5 alerts in normal dusk traffic, probably false), w06_01 (night crash at about 5-6 s, then bystanders), w07_02 (fire engines), amb06/17/20. Then the enhancement test gives recall, not just box counts.
- [ ] **Morris**: amb06 crash should be ACCIDENT, not HARD_DECEL (Dec 15: done in PR #21, the hit is looked for up to 1 s before the stop; tick after merge)
  The two cars touch at the left edge of the picture, where the boxes are cut off, so no contact is seen. Commit: `src/reason.py`
- [ ] **Morris**: w07_01 false alarms (Dec 15: all fixed in PRs: #22 the two ACCIDENTs at 121.1 s, a recording skip; #23 the two HARD_DECEL, a merged box and a tracker hopping between queued cars; #25 the EMERGENCY_VEHICLE, a blue car entering at the frame edge. Tick after merge)
  2 ACCIDENT (121.1 s), 1 EMERGENCY_VEHICLE (143.8 s), 2 HARD_DECEL (161.7, 208.7 s) in normal dusk traffic at a Seattle intersection. Check after labelling.

## Added Dec 15

- [ ] **Everyone**: Known misses to write up, not to fix before Dec 22 (`eval/results/testset3/README.md`)
  amb20 ambulance flips over and the detector loses it; w06_01 car hidden by dust after 0.7 s; w07_01 crash in the 4th second of the clip. Report section 4.3 and limitations already say this.
- [ ] **Akmal**: Demo on the desktop with the RTX 3050, not the laptop
  On MING's laptop CPU, yolo11s runs about 8.6 fps at 640 (just over the 8 fps the system needs before it raises alerts; any slowdown silences alerts) and 2.3 fps at 960. On the desktop: yolo11s or yolo11m at 960. Good demo clips: amb06 (crash at 7 s), w07_02 (fire engines), v011 (dogs).

## How we work in GitHub

Same as plan.md section 6:

1. Pull before you push. The bot adds a commit after every push, so a push without pulling is rejected. Never use --force.
2. Code goes on a branch named name/topic (e.g. john/finetune-yolo) with a pull request one teammate reviews. Docs can go straight to main.
3. Commit messages say what changed and the result, e.g. 'brake threshold 0.3 to 0.25, accident recall 2/6 to 3/6'.
4. No big files in git: videos, outputs/, YOLO weights. Upload videos with python scripts/videos.py push.
5. When a number changes, update README's progress section in the same commit.
6. The day before each weekly meeting, each owner posts in the group: done, stuck, next.
7. Tick your task in docs/checklist.md when it is merged or done (edit the file on GitHub).
