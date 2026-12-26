# Content of the IN312 final report. Citations are written [@key] or [@a,@b];
# build.py numbers them in order of first appearance (IEEE style).

TITLE = "AI-Based Road Hazard Detection and Early Warning from Fixed Traffic CCTV"

AUTHORS = [
    ("John", "1133506"),
    ("Alice", "1133516"),
    ("Morris", "1133520"),
    ("Akmal", "1133571"),
]
DEPT = "IBPI"
ORG = "Yuan Ze University"
CITY = ""  # left out on purpose

ABSTRACT = (
    "Intersections are covered by traffic cameras, but the footage is watched by people, so a crash, a fallen "
    "load or an animal on the road is often noticed late. We present a system that turns a fixed "
    "CCTV feed into real-time, located warnings for a control centre and for drivers' phones. Road users are "
    "detected with a COCO-pretrained YOLO11 model and tracked with BoT-SORT; eight rules then reason over the last "
    "eight seconds of trajectories to report crashes, scooter falls, hard braking, fallen objects, animals and "
    "emergency vehicles, plus two rules for dashboard cameras. Most of our effort went "
    "into the noise between the detector and the rules: identity switches at the moment of impact, boxes cut by "
    "poles, and shadows or camera shake that look like new objects. We added track stitching, a truncation check "
    "and a ten-step fallen-object filter, and evaluated every change against hand labels that include windows "
    "where the system must stay quiet, with type-aware scoring. On four labelled videos the final system finds "
    "6 of 14 hazard events with no false alarms, wrong-type alerts or unlabelled alerts, against 5 false alarms "
    "and 9 unlabelled alerts for our first version; most misses are scooter crashes that the pretrained detector "
    "does not see. An ablation shows that seven of the ten improvements change the result. On the public dataset "
    "of a reference paper, however, only 8 of 29 clips raise a crash-type alert, which shows that rules tuned on "
    "a few Taiwanese videos do not transfer."
)

KEYWORDS = ("traffic surveillance, accident detection, object tracking, YOLO, BoT-SORT, "
            "fallen object detection, rule-based reasoning, early warning")

# Blocks: ("h1", text) ("h2", text) ("p", text) ("bullets", [..]) ("eq", text, num)
#         ("table", key) ("figure", key)
BODY = [
("h1", "Introduction"),
("p", "Road traffic crashes kill about 1.19 million people a year and injure many more [@who]. "
 "A large share of the harm after a crash is secondary: following vehicles run into the wreck, a rider who "
 "fell is hit again, or drivers swerve around cargo that dropped from a truck. These secondary hazards are "
 "short-lived and local, and the drivers approaching them usually cannot see them in time."),
("p", "Many intersections in Taiwan already have fixed cameras, and city governments publish some of these "
 "streams. The cameras see the hazard, but nobody is guaranteed to be looking at the right screen at the right "
 "moment. Traffic here is also dense with scooters, and a fallen scooter rider is both a casualty and an obstacle. "
 "An automatic system that watches the feed and says what happened, where in the view and from which direction "
 "could warn both a control room and the drivers who are about to reach the spot."),
("p", "Vision-based accident detection has been studied for both fixed cameras and dashboard cameras "
 "[@ghsurvey,@fang]. Our starting point is the work of Ghahremannezhad et al. [@ghahrem], who detect vehicles "
 "with YOLOv4, track them with a Kalman filter and the Hungarian algorithm, and flag conflicts between pairs of "
 "trajectories at urban intersections. We kept their detect, track and reason design, but changed the goal in "
 "three ways: we cover more hazard types than vehicle crashes, we deliver alerts to people in real time, and we "
 "measure false alarms on purpose, because a warning system that cries wolf is switched off."),
("p", "This report makes four contributions:"),
("bullets", [
 "A working system that runs offline on recorded video and live on camera or city CCTV streams, with the same "
 "rules in both modes, a web console for a control room and a phone page for drivers with voice alerts.",
 "Post-processing between the tracker and the rules: track stitching across identity switches, a truncation "
 "check for boxes cut by structures, a frame-freeze check, and a ten-step filter chain for fallen objects.",
 "A labelled evaluation with “no-alert” windows and type-aware scoring, and an ablation study of ten "
 "improvements, seven of which change the result on our videos.",
 "A cross-dataset test on the reference paper's public clips, which exposes the limits of hand-set rules.",
]),
("p", "Section II reviews related work. Section III describes the method, Section IV reports results, "
 "Section V discusses them and Section VI concludes."),

("h1", "Related Work"),
("h2", "Object Detection in Traffic Video"),
("p", "Two-stage detectors such as Faster R-CNN [@fasterrcnn] first propose regions and then classify them; "
 "single-stage detectors such as SSD [@ssd], RetinaNet [@focal] and the YOLO family [@yolo] predict boxes in one "
 "pass and are the usual choice for real-time video. YOLOv4 [@yolov4] was used by our reference paper; we use "
 "YOLO11 from the Ultralytics library [@ultralytics], whose main changes are summarised in [@yolo11]. Both are "
 "trained on MS COCO [@coco], which contains cars, motorcycles, buses, trucks, bicycles, people and several "
 "animals, but few distant or fallen two-wheelers. Detection in traffic videos is surveyed in [@ghsurvey], "
 "and benchmarks such as UA-DETRAC [@uadetrac] measure detection and tracking on traffic cameras. For small objects, slicing the image into tiles and detecting on each "
 "tile (SAHI) can help [@sahi]; we test a simple form of this in Section IV."),
("h2", "Multi-Object Tracking"),
("p", "Most trackers follow the tracking-by-detection scheme: a motion model, usually the Kalman filter "
 "[@kalman], predicts each track, and the Hungarian algorithm [@hungarian] matches predictions to new boxes. "
 "SORT [@sort] showed that this is enough for many scenes; DeepSORT [@deepsort] adds an appearance descriptor. "
 "ByteTrack [@bytetrack] also associates low-confidence boxes in a second pass, which keeps tracks alive through "
 "partial occlusion, and BoT-SORT [@botsort] adds camera-motion compensation and a refined Kalman state. We use "
 "BoT-SORT with low thresholds, because distant scooters and vehicles in shadow are found only at low scores."),
("h2", "Accident and Anomaly Detection"),
("p", "For fixed cameras, Ijjina et al. [@ijjina] combine Mask R-CNN with centroid tracking and check "
 "acceleration, trajectory and overlap anomalies. Ghahremannezhad et al. [@ghahrem] analyse the angle and "
 "distance between pairs of trajectories and report a 93.10% detection rate with a 6.89% false-alarm rate. "
 "CADP [@cadp] collects CCTV accident videos from the web, the UCF-Crime dataset [@sultani] includes "
 "road accidents among its anomalies, and the AI City Challenge has run an anomaly track on highway cameras "
 "[@aicity]. For dashboard cameras, accident anticipation [@chan,@bao] and unsupervised detection from predicted "
 "object locations [@yao19,@dota] are active topics; Fang et al. survey both settings [@fang]. Our setting is "
 "the fixed third-person camera, but we reuse two dashboard-camera cues for the optional in-car mode."),
("h2", "Fallen Objects, Animals and Safety Measures"),
("p", "Static hazards are usually found with background modelling. Gaussian mixture models [@stauffer,@zivkovic] "
 "adapt to slow changes; Porikli et al. [@porikli] keep a fast and a slow background and report an abandoned "
 "object where the two disagree for long enough. Our fallen-object rule follows this dual-background idea and "
 "adds filters against the false alarms that it produces in traffic. Sharma and Shah [@sharma] detect animals "
 "on highways and estimate whether a collision can be avoided. In traffic safety, time to collision [@hayward] "
 "and other surrogate measures [@gettman] describe how close a near-miss was; we use time to collision only in "
 "the dashboard mode."),

("h1", "Methodology"),
("h2", "System Overview"),
("p", "Fig. 1 shows the pipeline. Video enters from a file, a USB or RTSP camera, a city CCTV stream or a screen "
 "capture, is optionally enhanced, and goes through detection and tracking. Our post-processing then cleans "
 "the trajectories, and eight rules decide whether a hazard is present. Each alert has a type, a level "
 "(Caution or Danger), a position in the view and, where it applies, a direction of travel."),
("figure", "fig1"),
("p", "The system has two modes that share the rule code (src/reason.py). In offline mode, detection runs "
 "once and every track is saved to a file (tracks.jsonl); the rules then re-run on the saved tracks in minutes, "
 "which made it practical to test each change on all labelled videos. In real-time mode a reader thread keeps "
 "only the newest frame, so latency stays constant when the detector is slower than the stream, and the rules "
 "run every 0.5 s on the last 8 s of tracks."),
("h2", "Data and Annotation"),
("p", "Table I lists the four videos we labelled. Data_2 is a compilation from one roadside camera in Taoyuan "
 "with rain, sun, day and night; Data_7 is one minute of normal traffic at a Taipei intersection and is used to "
 "count false alarms; v010 and v011 test the animal rule, the second one from a moving car. Videos are stored "
 "in a GitHub release and checked by SHA-256 hash so that every member runs on identical files."),
("table", "data"),
("p", "Each label is one row with start and end time, event type, the objects involved, position and direction. "
 "We also label NO_ALERT windows in which the system must stay silent; the whole of Data_7 is such a window. One "
 "member labels a video and another checks it; a second frame-by-frame pass over Data_2 added three scooter "
 "crashes the first pass had missed and corrected two windows. In total there are 14 hazard events and 4 no-alert "
 "windows, for example a roadside device that our first version took for a truck. Compilation videos are split at shot changes, where the rules reset "
 "their background and tracks."),
("h2", "Optional Pre-Processing"),
("p", "An optional enhancement step measures each frame once per second and applies only the corrections it "
 "needs: a 5×5 median filter for thin bright rain streaks, an edge-preserving bilateral filter [@tomasi] for "
 "compression blocks and sensor noise, with strength set from a fast noise estimate [@immerkaer], gamma "
 "brightening for dark frames, glare suppression and an unsharp mask for blur."),
("h2", "Detection and Tracking"),
("p", "Offline, we run YOLO11m [@ultralytics] at 1280 px input with a confidence threshold of 0.12 on every second "
 "frame (15 fps). The low threshold is deliberate: distant scooters and vehicles in shadow are only found at low "
 "scores, and the tracker and rules reject most of the extra noise. In real time we use YOLO11n or YOLO11s on a CPU "
 "and YOLO11m on a GPU. We keep cars, motorcycles, buses, trucks, bicycles, people, and the COCO [@coco] animal "
 "classes."),
("p", "BoT-SORT [@botsort] runs with a high threshold of 0.20, a low threshold of 0.05 and a 60-frame (about 4 s) "
 "buffer for lost tracks. Each track's class is decided by a confidence-weighted vote over its frames, so that "
 "it does not flicker between “car” and “truck”. A separate YOLO11s classifier, fine-tuned on "
 "1,646 public images, labels emergency vehicles (84% recall and 1.7% false positives on 329 validation images "
 "at a 0.8 threshold); whether an alert is raised is decided by flashing roof lights, because the classifier "
 "confused brightly wrapped Taiwanese buses with ambulances."),
("h2", "Motion Features"),
("p", "Image speed depends on distance from the camera, so we measure it in box heights per second. For a "
 "track with box centre c(t) and box height h(t), over a trailing window of Δt ≤ 0.5 s,"),
("eq", "v(t) = √(‖Δc‖² + (2Δh)²) / (h̃ · Δt)", 1),
("p", "where Δc and Δh are the changes in centre and height over the window and h̃ is the median box height in "
 "it. The size term lets motion toward or away from the camera count as speed; the result is smoothed with a "
 "three-sample median. A speed of 1.0 means the object moves its own height every second. Boxes smaller than 6% of the frame height are ignored "
 "for cars, because a few pixels of jitter there become large normalised speeds."),
("h2", "Hazard Rules"),
("p", "Table II lists the rules. The central one is hard deceleration: a track whose speed falls below 30% of a "
 "peak of at least 1.0 within 0.6 s, and whose median speed over the next 1.5 s stays below 40% of the peak. A "
 "red-light stop takes several seconds, so it does not qualify. A hard deceleration becomes an accident when the "
 "box touches another road user or is briefly occluded (impact, dust) during the stop. Animals raise a Caution, "
 "which becomes Danger when a vehicle approaches, and are reported again every 4 s while still in view."),
("table", "rules"),
("h2", "Track Post-Processing"),
("p", "Our first version missed the clearest crash in Data_2 because of tracking noise, not because of the rule. "
 "We added three steps between the tracker and the rules."),
("p", "Track stitching. At the moment of impact the tracker often gives the car a new identity, and the speed "
 "history that would show the deceleration is lost. A new track that starts near the old track's predicted "
 "position is joined to it if the gap is at most 1.5 s. In crashes the old and new identities often overlap in "
 "the same frame, so we also accept an overlap of up to 0.2 s and drop the duplicated rows. Fig. 2 shows why this "
 "matters for the tree crash in Data_2: the car's speed falls below 30% of its peak within 0.54 s, but at 8.7 s "
 "the tracker switches it from track #185 to #278 and does not detect it for 0.7 s. The standstill that the "
 "hard-deceleration rule checks afterwards is only on the new track, so without stitching the crash is missed."),
("figure", "speed"),
("p", "Truncation check. A box cut by the frame edge, a pole, a signal arm or another road user shrinks "
 "suddenly and its centre jumps, which looks like a stop. Fixed structures are learned per camera from the edges "
 "of a median background; in real-time mode the background is sampled once per second and rebuilt every 5 s. "
 "A sample is treated as truncated, and its speed ignored, only if the box width or height also changes by more "
 "than 15% from the previous sample. Without this condition, lane lines and kerbs counted as structures and real "
 "stops were ignored."),
("p", "Frame-freeze check. When a stream stalls, every vehicle appears to stop at once. Runs of nearly identical "
 "frames are marked as frozen and no braking-type alert is raised inside them."),
("h2", "Fallen-Object Filter Chain"),
("p", "Following the dual-background idea of [@porikli], we keep a fast background (about 1 s) and a slow one "
 "(about 20 s); a region where they disagree is a candidate. In traffic this produces many false candidates: "
 "shadows of buses, boxes on scooters, waiting vehicles, the empty spot where a parked car used to be, and any "
 "shake of a hand-held camera. A candidate must pass ten checks, in order:"),
("bullets", [
 "the fast and slow backgrounds disagree;",
 "the region has new texture, not the “ghost” left when an object leaves;",
 "a vehicle passed the spot in the last 3 s (something could have fallen from it);",
 "it is not on a learned fixed structure;",
 "it does not touch the frame edge;",
 "re-detecting on a zoomed crop does not find a road user;",
 "it differs (mean grey level above 18) from the median of the scene 3–20 s earlier, before the object arrived;",
 "it is not within 8 px (at 640×360) of a moving vehicle;",
 "it is still there 1 s later;",
 "the whole frame has not shifted by more than 1 px, measured by phase correlation [@phasecorr]; after a shift, "
 "checks pause for 20 s.",
]),
("p", "Checks 7 to 10 were added during this project; Section IV-D measures what each one does. Both "
 "backgrounds restart at every shot change, found by a jump in grey level or in the colour histogram. After a "
 "restart a pixel enters them only once no road user covers it, and nothing is reported in a shot's first 5 s."),
("h2", "Real-Time System"),
("p", "The real-time program reads a file, a camera, an RTSP stream, a Taipei city CCTV stream or the screen, and "
 "pushes alerts to three outputs: a web console for a control room (live view, a sign-style ticker, an event "
 "log, counts and direction), a phone page for drivers (beep, voice and vibration with a compass arrow) and a "
 "webhook for other systems. The console and the phone page are served on the local network. It is built on "
 "OpenCV [@opencv] and PyTorch [@pytorch] through the Ultralytics library."),
("h2", "Evaluation Protocol"),
("p", "The scorer compares the system's events with the labels and counts four outcomes:"),
("bullets", [
 "Hit: an alert of a matching type within the labelled window, widened by 0.5 s on each side. Accident, "
 "scooter crash and hard braking count as one family; a scooter crash label also accepts a fallen-object alert "
 "for the rider on the ground.",
 "False alarm: any alert inside a NO_ALERT window.",
 "Type error: an alert inside a labelled window but of the wrong type, such as a deer reported as an accident.",
 "Unlabelled: an alert outside every label, which we inspect by eye.",
]),
("p", "Our first scorer ignored the event type. Switching to type-aware scoring revealed three wrong-type alerts "
 "on v010 that had been counted as hits."),

("h1", "Results"),
("h2", "Experimental Setup"),
("p", "Development and all offline runs used a 4-core cloud CPU. GPU experiments ran on a free NVIDIA T4 in "
 "Google Colab. Unless stated otherwise, the setting is YOLO11m, 1280 px, every second frame, and the BoT-SORT "
 "configuration of Section III-D. All results below come from the same saved tracks, so differences are due to "
 "the rules alone."),
("h2", "Results on the Labelled Videos"),
("p", "Table III shows the final system. Both alerts on Data_2 match labels: the car hitting a tree "
 "(detected at 8.5 s) and the fallen tree left on the road (12.1 s). Both animal videos are fully detected, and "
 "the minute of normal traffic in Data_7 produces no alert."),
("table", "main"),
("p", "The eight misses on Data_2 have three causes. Six are scooter crashes, at night, in rain or far from the "
 "camera. For the three we measured (62.5, 81.5 and 140.5 s) the detector found the rider for at most 0.2 s "
 "around the event, so no rule had a track to work on. The seventh is cargo that falls from a truck at 56 s: the "
 "debris is a spray of small fragments, and a car stops on top of it 1.5 s later, so the moving-vehicle check "
 "rejects it. An earlier version did report it, but its alert came 1 s before the cargo fell: a ghost of the "
 "previous day after a missed shot change, matching the label by chance. The eighth miss is a car that stops while driving toward the camera (112.5 s); its peak image speed is "
 "half our threshold, and from trajectories alone it cannot be told apart from a car stopping for a red light. "
 "We tried using whether nearby vehicles also stop, and it did not separate the cases."),
("table", "before"),
("p", "Table IV compares the final system with our first version of 1 December. The first version had one true "
 "hit on Data_2 (a second hit was a coincidental false alarm; Table IV uses the labels of that time), nine unlabelled alerts, mostly false fallen "
 "objects, and five false alarms on Data_7, such as the shadow of a bus. The real-time mode improved in the same "
 "way: with YOLO11n, false alarms on Data_7 fell from 2 to 0 after the structure learning and freeze checks were "
 "added to it."),
("h2", "Examples"),
("p", "Fig. 3 shows outputs of the final system: the tree crash on Data_2, the fallen tree left on the road, the "
 "deer in v010 and the control-room console."),
("figure", "fig2"),
("h2", "Ablation Study"),
("p", "We turned the improvements off one at a time on the same tracks (Table V). Seven of the ten change "
 "the result. The 1 s confirmation is a trade-off: without it the cargo on Data_2 is found (57.6 s) but Data_7 "
 "gets a false alarm; we keep it. The camera-shift pause and the moving-vehicle check removed errors in an "
 "earlier run that other checks now catch; the warm-up targets the reference clips (Section IV-F)."),
("table", "ablation"),
("h2", "Robustness and Hardware"),
("p", "Pre-processing. We added synthetic degradations to 72 frames and measured the share of the clean-frame "
 "detections that were still found (YOLO11s, 640 px). Table VI shows clear gains for rain and compression, "
 "smaller ones for noise and night, and none for glare. On the real videos Data_2 and Data_7, enhancement left "
 "the alerts unchanged; both are mostly clean daytime footage, so the real benefit still needs labelled rainy or "
 "night video."),
("table", "enhance"),
("p", "Larger detector and tiling. To recover the far scooter crashes we tried YOLO11x and, separately, YOLO11m "
 "with the upper half of the frame tiled and enlarged, in the spirit of SAHI [@sahi]. Table VII (measured on 14 Dec "
 "with the earlier labels of 7 events, before the review) shows that neither recovered any missed event; YOLO11x added a wrong-type alert, two unlabelled alerts and two "
 "false alarms, and tiling quadrupled the run time. The missing riders are a training-data problem, not a model-size "
 "problem."),
("table", "gpu"),
("p", "Speed. On a 2-core laptop-class CPU, YOLO11n at 640 px runs at 10.4 fps with a median latency of 97 ms. "
 "On the T4, YOLO11m at 1280 px runs at 16.1 fps and YOLO11n at 640 px at 21.7 fps. The gap between models is "
 "small on the GPU because video decoding on the CPU becomes the bottleneck."),
("h2", "Comparison with the Reference Paper"),
("p", "We ran our system, unchanged, on the 29 clips published by Ghahremannezhad et al. [@ghahrem]. The clips "
 "have no per-second labels, so we count a clip as detected if the system raises any crash-type alert in it. "
 "Table VIII gives the result next to the figures reported in the paper."),
("table", "paper"),
("p", "The comparison is not like for like: the paper counts detected trajectory conflicts with its own labels, "
 "while we count clips. Checking each alert frame by frame, 6 of our 8 detected clips show a real crash at the "
 "alert time (two of them typed as hard braking), one is probable and one is unclear. The gap is still large and "
 "depends on the clip format: 5 of the 8 car MP4 clips are detected but only 1 of the 16 AVI clips. The AVI clips "
 "are only 2.7–8.5 s long with the crash in the first seconds, so our rules, which need a speed history before "
 "the event and 1.5 s of standstill after it, have too little track to work on. The warm-up of Section III-H "
 "removed the fallen-object alerts that v1 raised at 4.0 s, but on two short clips new ones appear at 6.0 s, "
 "the first moment after warm-up and confirmation, so on clips this short it only delays the problem."),

("h1", "Discussion"),
("p", "The results support three conclusions. First, for a rule-based system the noise between the detector and "
 "the rules matters as much as the rules. Our first version missed the clearest crash because of an identity "
 "switch and a lane line treated as a pole, and most of its false alarms came from shadows and camera shake. "
 "Cleaning the tracks and filtering the fallen-object candidates removed all false and unlabelled alerts on our "
 "videos and raised recall on v011 from 2 of 3 to 3 of 3. Recall on Data_2 stays low, 2 of 10 events after "
 "the second labelling pass."),
("p", "Second, labelled no-alert windows and type-aware scoring changed what we worked on. Counting only hits "
 "had hidden the wrong-type alerts on v010 and rewarded coincidental hits on Data_2; the second one, the cargo, "
 "was found only when we checked the alerts frame by frame. Saving the tracks once and "
 "re-running the rules in minutes made it practical to check every change on every video and to run the "
 "ablation."),
("p", "Third, the remaining errors are not threshold problems. The far scooter crashes are not detected by a "
 "COCO-pretrained model of any size, and a stop in the lane cannot be told from a red-light queue without knowing "
 "where each camera's stop line is. The reference-paper test shows the other side of hand-set rules: thresholds "
 "tuned on a few Taiwanese videos do not transfer to American intersections, and a single-vehicle view of a "
 "crash misses near-misses that a trajectory-conflict analysis such as [@ghahrem] would catch."),
("p", "The study has clear limits. Four labelled videos with 14 events give wide uncertainty on every number, and "
 "the thresholds and filters were tuned on these same videos, so Table III is an in-sample result; the "
 "reference dataset is our only held-out test, and there the system is much weaker. "
 "The detector is not fine-tuned, so deer are labelled “cow” and fallen riders are often missed. The "
 "enhancement and the flashing-light detector were verified on synthetic footage only. The fallen-object rule "
 "assumes a fixed camera and is paused, not solved, when the camera moves. Finally, CCTV analysis raises privacy "
 "questions; our system stores no identities and only events, but a deployment would need the same review as any "
 "other camera system."),

("h1", "Conclusion"),
("p", "We built a road-hazard warning system for fixed traffic cameras that detects and tracks road users with "
 "YOLO11 and BoT-SORT, reasons over trajectories with eight rules and sends located alerts to a control-room "
 "console and to drivers' phones, offline or live. Track stitching, a truncation check and a fallen-object filter "
 "chain reduced false alarms on normal traffic from 5 to 0 and unlabelled alerts on our accident video from 9 to "
 "0; an ablation showed which of the changes matter on our videos. The next steps follow from the "
 "remaining errors: fine-tune the detector on Taiwanese footage with scooters, fallen riders, rain and night; add "
 "trajectory-conflict rules for near-misses; mark stop lines per camera; and label more video, including the "
 "reference dataset, so that the numbers carry less uncertainty."),
]

ACK = ("We thank the course instructor for the guidance and for pointing us to paper-based evaluation, and "
       "Ghahremannezhad et al. for publishing their dataset. Parts of the code and the first draft of this report "
       "were written with the help of an AI coding assistant (Claude); all results were produced by our code and "
       "checked by the authors.")

# Tables: caption, column widths (twips), header rows, body rows.
TABLES = {
"data": ("Labelled Videos", [740, 1380, 1000, 760, 1000],
  [["Video", "Content", "Camera", "Length", "Purpose"]],
  [["Data_2", "Roadside crash compilation; rain, sun, day, night", "Fixed", "2:23",
    "Crashes, objects, scooter falls"],
   ["Data_7", "Normal traffic, Taipei intersection", "Fixed", "1:00", "False alarms"],
   ["v010", "Deer on a crossing (Nara)", "Hand-held", "0:16", "Animal"],
   ["v011", "Dogs crossing, filmed from a car", "Dashboard", "0:20", "Animal, moving camera"]]),
"rules": ("Hazard Rules", [1350, 3530],
  [["Event", "Condition"]],
  [["Hard braking", "Speed drops below 30% of a peak ≥ 1.0 within 0.6 s and stays low for 1.5 s"],
   ["Accident", "Hard braking with contact with another road user or brief occlusion during the stop"],
   ["Scooter crash", "Rider stops suddenly, or the box changes shape (fall) while slowing and not occluded"],
   ["Fallen object", "New static region that passes the ten-step filter chain (Section III-H)"],
   ["Animal on road", "Animal detected; Danger when a vehicle approaches; repeated every 4 s"],
   ["Emergency vehicle", "At least 4 on–off changes of red or blue roof lights within 2 s; direction reported"],
   ["Collision risk*", "Time to collision from box growth below 1.2 s for 3 frames"],
   ["Loss of control*", "Width-to-height ratio of the vehicle ahead grows 1.5× within 0.6 s"]],
  "*Dashboard-camera mode only."),
"main": ("Final System on the Labelled Videos", [960, 860, 1020, 1020, 1020],
  [["Video", "Recall", "False alarms", "Type errors", "Unlabelled alerts"]],
  [["Data_2", "2/10", "0", "0", "0"], ["Data_7", "–", "0", "0", "0"],
   ["v010", "1/1", "0", "0", "0"], ["v011", "3/3", "0", "0", "0"],
   ["Total", "6/14", "0", "0", "0"]]),
"before": ("First Version (1 Dec) and Final System", [2900, 990, 990],
  [["Measure", "First", "Final"]],
  [["Data_2 recall", "1/6*", "2/10*"], ["Data_2 unlabelled alerts", "9", "0"],
   ["Data_7 false alarms (fallen object)", "5", "0"], ["v010 type errors", "3", "0"],
   ["v011 recall", "2/3", "3/3"], ["Data_7 false alarms, real-time (YOLO11n)", "2", "0"]],
  "*Labels differ: Data_2 had 6 events on 1 Dec (the fallen tree was added later) and 10 after the 16 Dec "
  "review."),
"ablation": ("Ablation: One Improvement Turned Off at a Time", [2000, 850, 2030],
  [["Improvement turned off", "Video", "Change"]],
  [["Track stitching with overlap", "Data_2", "Recall 2/10 → 1/10"],
   ["Truncation needs a size jump", "Data_2", "Recall 2/10 → 1/10"],
   ["Occlusion as truncation", "v010", "Type errors 0 → 1"],
   ["Fallen object: history check", "Data_2", "Type errors 0 → 1"],
   ["Fallen object: 1 s confirmation", "Data_7", "False alarms 0 → 1 (Data_2 recall 3/10)"],
   ["Shot change by colour", "Data_2", "Unlabelled 0 → 2"],
   ["Animal: repeat every 4 s", "v011", "Recall 3/3 → 2/3"],
   ["Camera-shift pause, moving-vehicle check, warm-up", "–", "No change"]]),
"enhance": ("Detections Kept under Synthetic Degradation", [1900, 1490, 1490],
  [["Degradation", "No enhancement", "Enhancement"]],
  [["Rain", "54%", "82%"], ["Compression", "68%", "79%"], ["Noise (variance 0.005)", "84%", "91%"],
   ["Night", "78%", "80%"], ["Glare", "67%", "67%"]],
  "72 frames; share of clean-frame detections still found (YOLO11s, 640 px)."),
"gpu": ("Larger Detector and Tiling (Colab T4)", [1500, 720, 1060, 720, 880],
  [["Setting", "Data_2 recall", "Type err. / unlabelled", "Data_7 false al.", "Time (Data_2)"]],
  [["YOLO11m (ours)", "3/7", "0 / 0", "0", "177 s"],
   ["YOLO11x", "3/7", "1 / 2", "2", "408 s"],
   ["YOLO11m + tiling", "3/7", "0 / 1", "0", "711 s"]]),
"paper": ("Reference Paper Dataset (29 Clips)", [1700, 1880, 1300],
  [["Method", "Measure", "Result"]],
  [["Ghahremannezhad et al. [@ghahrem]", "Detection rate (conflicts)", "93.10%"],
   ["", "False-alarm rate", "6.89%"],
   ["Ours (clip level)", "Car clips detected", "6/24"],
   ["", "Bike clips detected", "1/2"],
   ["", "Pedestrian clips detected", "1/3"],
   ["", "All clips detected", "8/29 (28%)"]],
  "Paper figures as reported in [@ghahrem], computed over trajectory conflicts. "
  "Ours: clips with at least one crash-type alert."),
}

FIGURES = {
"fig1": ("fig1.png", 3.3, "Overview of the method. Shaded boxes are the main changes in this work; dashed "
         "boxes are optional or used offline only."),
"speed": ("fig_speed.png", 3.3, "Speed of the car in the Data_2 tree crash, computed as in (1) from our "
          "tracks. At the impact the tracker switches the car from track #185 to #278; stitching joins them so "
          "that the rule sees both the drop below 30% of the peak and the standstill after it. The brief rise "
          "when the car re-appears is a change of box size, not motion."),
"fig2": ("fig2.jpg", 3.25, "Outputs of the final system: (a) car hitting a tree on Data_2, (b) fallen tree left on "
         "the road, (c) deer on the road in v010, (d) control-room console with the event ticker and log."),
}

REFS = {
"who": 'World Health Organization, "Global status report on road safety 2023," Geneva, Switzerland, 2023.',
"ghsurvey": 'H. Ghahremannezhad, H. Shi, and C. Liu, "Object detection in traffic videos: A survey," IEEE Trans. Intell. Transp. Syst., vol. 24, no. 7, pp. 6780–6799, Jul. 2023.',
"fang": 'J. Fang, J. Qiao, J. Xue, and Z. Li, "Vision-based traffic accident detection and anticipation: A survey," IEEE Trans. Circuits Syst. Video Technol., vol. 34, no. 4, pp. 1983–1999, Apr. 2024.',
"ghahrem": 'H. Ghahremannezhad, H. Shi, and C. Liu, "Real-time accident detection in traffic surveillance using deep learning," in Proc. IEEE Int. Conf. Imaging Syst. Techn. (IST), 2022, pp. 1–6.',
"fasterrcnn": 'S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2015, pp. 91–99.',
"ssd": 'W. Liu et al., "SSD: Single shot multibox detector," in Proc. Eur. Conf. Comput. Vis. (ECCV), 2016, pp. 21–37.',
"focal": 'T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 2999–3007.',
"yolo": 'J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 779–788.',
"yolov4": 'A. Bochkovskiy, C.-Y. Wang, and H.-Y. M. Liao, "YOLOv4: Optimal speed and accuracy of object detection," arXiv:2004.10934, 2020.',
"ultralytics": 'G. Jocher and J. Qiu, "Ultralytics YOLO11," version 11.0.0, 2024. [Online]. Available: https://github.com/ultralytics/ultralytics',
"yolo11": 'R. Khanam and M. Hussain, "YOLOv11: An overview of the key architectural enhancements," arXiv:2410.17725, 2024.',
"coco": 'T.-Y. Lin et al., "Microsoft COCO: Common objects in context," in Proc. Eur. Conf. Comput. Vis. (ECCV), 2014, pp. 740–755.',
"uadetrac": 'L. Wen et al., "UA-DETRAC: A new benchmark and protocol for multi-object detection and tracking," Comput. Vis. Image Underst., vol. 193, Art. no. 102907, 2020.',
"sahi": 'F. C. Akyon, S. O. Altinuc, and A. Temizel, "Slicing aided hyper inference and fine-tuning for small object detection," in Proc. IEEE Int. Conf. Image Process. (ICIP), 2022, pp. 966–970.',
"kalman": 'R. E. Kalman, "A new approach to linear filtering and prediction problems," J. Basic Eng., vol. 82, no. 1, pp. 35–45, 1960.',
"hungarian": 'H. W. Kuhn, "The Hungarian method for the assignment problem," Naval Res. Logist. Q., vol. 2, no. 1–2, pp. 83–97, 1955.',
"sort": 'A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, "Simple online and realtime tracking," in Proc. IEEE Int. Conf. Image Process. (ICIP), 2016, pp. 3464–3468.',
"deepsort": 'N. Wojke, A. Bewley, and D. Paulus, "Simple online and realtime tracking with a deep association metric," in Proc. IEEE Int. Conf. Image Process. (ICIP), 2017, pp. 3645–3649.',
"bytetrack": 'Y. Zhang et al., "ByteTrack: Multi-object tracking by associating every detection box," in Proc. Eur. Conf. Comput. Vis. (ECCV), 2022, pp. 1–21.',
"botsort": 'N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, "BoT-SORT: Robust associations multi-pedestrian tracking," arXiv:2206.14651, 2022.',
"ijjina": 'E. P. Ijjina, D. Chand, S. Gupta, and K. Goutham, "Computer vision-based accident detection in traffic surveillance," in Proc. 10th Int. Conf. Comput. Commun. Netw. Technol. (ICCCNT), 2019, pp. 1–6.',
"cadp": 'A. P. Shah, J.-B. Lamare, T. Nguyen-Anh, and A. Hauptmann, "CADP: A novel dataset for CCTV traffic camera based accident analysis," in Proc. 15th IEEE Int. Conf. Adv. Video Signal Based Surveill. (AVSS), 2018, pp. 1–9.',
"sultani": 'W. Sultani, C. Chen, and M. Shah, "Real-world anomaly detection in surveillance videos," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2018, pp. 6479–6488.',
"aicity": 'M. Naphade et al., "The 5th AI City Challenge," in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW), 2021, pp. 4258–4268.',
"chan": 'F.-H. Chan, Y.-T. Chen, Y. Xiang, and M. Sun, "Anticipating accidents in dashcam videos," in Proc. Asian Conf. Comput. Vis. (ACCV), 2016, pp. 136–153.',
"bao": 'W. Bao, Q. Yu, and Y. Kong, "Uncertainty-based traffic accident anticipation with spatio-temporal relational learning," in Proc. 28th ACM Int. Conf. Multimedia, 2020, pp. 2682–2690.',
"yao19": 'Y. Yao, M. Xu, Y. Wang, D. J. Crandall, and E. M. Atkins, "Unsupervised traffic accident detection in first-person videos," in Proc. IEEE/RSJ Int. Conf. Intell. Robots Syst. (IROS), 2019, pp. 273–280.',
"dota": 'Y. Yao et al., "DoTA: Unsupervised detection of traffic anomaly in driving videos," IEEE Trans. Pattern Anal. Mach. Intell., vol. 45, no. 1, pp. 444–459, Jan. 2023.',
"stauffer": 'C. Stauffer and W. E. L. Grimson, "Adaptive background mixture models for real-time tracking," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 1999, vol. 2, pp. 246–252.',
"zivkovic": 'Z. Zivkovic, "Improved adaptive Gaussian mixture model for background subtraction," in Proc. 17th Int. Conf. Pattern Recognit. (ICPR), 2004, vol. 2, pp. 28–31.',
"porikli": 'F. Porikli, Y. Ivanov, and T. Haga, "Robust abandoned object detection using dual foregrounds," EURASIP J. Adv. Signal Process., vol. 2008, Art. no. 197875, 2008.',
"sharma": 'S. U. Sharma and D. J. Shah, "A practical animal detection and collision avoidance system using computer vision technique," IEEE Access, vol. 5, pp. 347–358, 2017.',
"hayward": 'J. C. Hayward, "Near-miss determination through use of a scale of danger," Highway Res. Rec., no. 384, pp. 24–34, 1972.',
"gettman": 'D. Gettman and L. Head, "Surrogate safety measures from traffic simulation models," Transp. Res. Rec., no. 1840, pp. 104–115, 2003.',
"tomasi": 'C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," in Proc. 6th IEEE Int. Conf. Comput. Vis. (ICCV), 1998, pp. 839–846.',
"immerkaer": 'J. Immerkær, "Fast noise variance estimation," Comput. Vis. Image Underst., vol. 64, no. 2, pp. 300–302, 1996.',
"phasecorr": 'C. D. Kuglin and D. C. Hines, "The phase correlation image alignment method," in Proc. IEEE Int. Conf. Cybern. Soc., 1975, pp. 163–165.',
"opencv": 'G. Bradski, "The OpenCV library," Dr. Dobb\'s J. Softw. Tools, vol. 25, no. 11, pp. 120–125, 2000.',
"pytorch": 'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2019, pp. 8024–8035.',
}
