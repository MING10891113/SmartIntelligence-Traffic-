# Ablation study

Each row switches off one improvement (`REASON_ABLATE=<name>`), everything else on. Same detection tracks for every row; scored with `eval/eval_gt.py` against `eval/gt/`.

Cell = recall · false alarms in no-alert windows · wrong-type alerts · unlabelled alerts. **Bold** = differs from the full system.

| Switched off | What it does | data2 | data7 | v010 | v011 |
|---|---|---|---|---|---|
| (none: full system) | all improvements on | 2/10 · 0 · 0 · 0 | 0/0 · 0 · 0 · 0 | 1/1 · 0 · 0 · 0 | 3/3 · 0 · 0 · 0 |
| stitch_overlap | re-join a track whose new ID starts in the same frame (tree crash); small two-wheelers | **1/10 · 0 · 0 · 0** | 0/0 · 0 · 0 · 0 | 1/1 · 0 · 0 · 0 | 3/3 · 0 · 0 · 0 |
| struct_jump | structure edge counts as truncation only while the box size jumps (lane lines, kerbs) | **1/10 · 0 · 0 · 0** | 0/0 · 0 · 0 · 0 | 1/1 · 0 · 0 · 0 | 3/3 · 0 · 0 · 0 |
| occlusion | box covered by another road user while its size jumps counts as truncation | 2/10 · 0 · 0 · 0 | 0/0 · 0 · 0 · 0 | **1/1 · 0 · 1 · 0** | 3/3 · 0 · 0 · 0 |
| fo_history | fallen object must differ from the median of the last 3-20 s | **2/10 · 0 · 1 · 0** | 0/0 · 0 · 0 · 0 | 1/1 · 0 · 0 · 0 | 3/3 · 0 · 0 · 0 |
| fo_confirm | fallen object must still be there 1 s later | **3/10 · 0 · 0 · 0** | **0/0 · 1 · 0 · 0** | 1/1 · 0 · 0 · 0 | 3/3 · 0 · 0 · 0 |
| fo_cam_motion | pause fallen-object checks while the whole picture moves | 2/10 · 0 · 0 · 0 | 0/0 · 0 · 0 · 0 | 1/1 · 0 · 0 · 0 | 3/3 · 0 · 0 · 0 |
| fo_near_vehicle | fallen object must not touch a moving vehicle | 2/10 · 0 · 0 · 0 | 0/0 · 0 · 0 · 0 | 1/1 · 0 · 0 · 0 | 3/3 · 0 · 0 · 0 |
| fo_warmup | fallen-object backgrounds learn a pixel only once no vehicle covers it; no candidates in a shot's first 5 s (else 3 s) | 2/10 · 0 · 0 · 0 | 0/0 · 0 · 0 · 0 | 1/1 · 0 · 0 · 0 | 3/3 · 0 · 0 · 0 |
| cut_colour | same-camera cuts (another day) found by the colour change, not only by a large pixel jump | **3/10 · 0 · 0 · 2** | 0/0 · 0 · 0 · 0 | 1/1 · 0 · 0 · 0 | 3/3 · 0 · 0 · 0 |
| animal_repeat | animal still in view is reported again every 4 s | 2/10 · 0 · 0 · 0 | 0/0 · 0 · 0 · 0 | 1/1 · 0 · 0 · 0 | **2/3 · 0 · 0 · 0** |
