# Weekly checklist

Roles and timeline: [plan.md](../plan.md), sections 4 and 5. Final presentation: **Tue Dec 22, 2026**.

Tick a box (edit this file on GitHub, or locally and push) when the task is merged into main, or done for tasks without code.

## CP0 · Tue Dec 1 · Plan and setup

**Goal:** Agree on roles and the final date. Everyone can download the videos and run the project.

- [ ] **Everyone**: Download the videos and run the project once
  pip install -r requirements.txt, then python scripts/videos.py pull (Windows: scripts\windows\videos_pull.bat), then python scripts/run_pipeline.py "data/third_person/Data_7.mp4" --max-frames 300. Post any error in the group chat.
- [ ] **Everyone**: Confirm roles and the final date at the meeting
  plan.md section 7. Final presentation is Tue Dec 22. After the meeting Alice changes the plan status to confirmed.
- [x] **Akmal**: Put the weekly checklists on GitHub
  Pull request: docs/checklist.md with tick boxes per checkpoint, and the final date plus a link in plan.md. Commit: `docs/checklist.md, plan.md`

## CP1 · Tue Dec 8 · Label the data

**Goal:** All 9 videos labelled and cross-checked, Data_2 and Data_7 processed, alert sound on the driver screen.

- [x] **Alice**: Rename data/Thrid-Person View to data/third_person (done 12/11)
  plan.md section 3, point 2. Update .gitignore, README and eval/annotations/videos.csv. The docs/add-project-doc branch is merged and can be deleted. Commit: `.gitignore, README.md, videos.csv`
- [ ] **Everyone**: Label all 9 videos (2-3 each) and cross-check
  Format: docs/annotation-format.md, templates in eval/annotations/. Done when every row in videos.csv says checked. Commit: `eval/annotations/`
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
  No one has an NVIDIA GPU: [colab.md](colab.md) sections 2-3. First try yolo11x and --tile-top on Data_2 (baseline recall 3/7; misses at 62.5, 81.5, 140.5 s), then fine-tune if time allows. Before/after recall and Data_7 false alarms in the commit message. Commit: `eval/results/`, README
- [ ] **Morris**: Tune rules from the labels: accident recall above 2/6
  No more false alarms than before. Put the numbers in the commit message, e.g. 'brake threshold 0.3 to 0.25, recall 2/6 to 3/6'. Commit: `src/reason.py`
- [ ] **Akmal**: Measure GPU speed on Google Colab (T4)
  No one has an NVIDIA GPU, so use Colab: [colab.md](colab.md) section 1. Put fps and latency in README, marked "Colab T4". Commit: `README.md`
- [ ] **Alice**: Score table for every video
  Recall and false alarms per video, in README's progress section. Commit: `README.md, eval/results/`
- [ ] **Everyone**: Merge all pull requests into main by Sun Dec 13 (due Sun Dec 13)
  Then one person runs the pipeline from a fresh clone of main.

## Final · Tue Dec 22 · Enhance, write, present

**Goal:** Rain/night enhancement numbers, live demo, report chapters, final slides. Final presentation Tue Dec 22.

- [ ] **John**: Rain/night image enhancement experiment
  With Morris. Night mode in realtime.py already lowers thresholds; this is enhancing the image before YOLO. Before/after detection numbers. Commit: `src/`
  *Dec 12: first version on branch `ming/image-enhance` (`--enhance auto`, src/enhance.py). Synthetic test: rain 54% → 82%, compression 68% → 79%, blur 79% → 82%, noise 0.002/0.005/0.010: 91→97%, 84→91%, 77→83%, night 78% → 80%, glare no gain (eval/results/enhance.md). Data_2 and Data_7 give identical alerts with it on. Still to do: real rain/night clips with labels; 10 candidates (rain ×7, night, snow, fog) are in TestSet/candidates3.json on MING's laptop, run `run_collect3.bat` to download.*
- [ ] **Morris**: Check the enhancement effect on alerts
  With John: recall and false alarms on night/rain videos before and after. Commit: `eval/results/`
- [ ] **Akmal**: Live demo: camera stream to driver screen with voice (due Sun Dec 20)
  scripts/windows/run_web.bat taipei:<camera> or a webcam; a phone opens /driver. Record a backup video in case Wi-Fi fails. Commit: `docs/ (demo video link)`
- [ ] **Everyone**: Report chapter drafts in docs/report/ (due Sat Dec 19)
  Alice 1, 3.2, 4.1-4.2, 6. John 3.3, 4.3. Morris 3.4, 4.4. Akmal 3.1, 5. Everyone: 2 (related work for your own module). Commit: `docs/report/`
- [ ] **Alice**: Final report and final slides
  Merge the chapters, final numbers, demo video. Commit: `docs/report/, docs/presentation/`
- [ ] **Everyone**: Rehearse Mon Dec 21, present Tue Dec 22
  Everyone speaks; run the demo live once at rehearsal.

## How we work in GitHub

Same as plan.md section 6:

1. Pull before you push. The bot adds a commit after every push, so a push without pulling is rejected. Never use --force.
2. Code goes on a branch named name/topic (e.g. john/finetune-yolo) with a pull request one teammate reviews. Docs can go straight to main.
3. Commit messages say what changed and the result, e.g. 'brake threshold 0.3 to 0.25, accident recall 2/6 to 3/6'.
4. No big files in git: videos, outputs/, YOLO weights. Upload videos with python scripts/videos.py push.
5. When a number changes, update README's progress section in the same commit.
6. The day before each weekly meeting, each owner posts in the group: done, stuck, next.
7. Tick your task in docs/checklist.md when it is merged or done (edit the file on GitHub).
