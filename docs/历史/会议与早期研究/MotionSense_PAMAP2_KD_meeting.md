# Choosing a second dataset for lightweight HAR distillation

**Project #112 · Knowledge Distillation for Lightweight Human Activity Recognition**

I propose using UCI HAR for the main experiment and MotionSense for a second, independently trained comparison. The question is whether a small student benefits from a teacher’s soft predictions when its architecture and inference cost are fixed.

| | MotionSense | PAMAP2 |
|---|---|---|
| Participants and activities | 24 participants, six activities. Five overlap with UCI HAR: walking, walking upstairs, walking downstairs, sitting and standing. | Nine participants, 12 protocol activities and six optional activities. Eight participants have all five shared activities in the protocol recordings. |
| Measurements | An iPhone in the front pocket, sampled at 50 Hz. UCI HAR also uses a phone at 50 Hz, worn at the waist. | Wrist, chest and ankle inertial sensors at 100 Hz, plus heart rate. Using one sensor requires choosing a body location and handling missing readings. |
| Best use for this project | Repeat the same teacher–student comparison with a new group of phone users. | Study a different question: can a teacher using several body locations help a student using only the wrist sensor at inference? |

For the main experiment, I will train a larger 1D CNN teacher and compare three versions of the same small student: hard-label training, label smoothing and classical knowledge distillation. I will split by participant, report macro-F1 and per-activity results, and measure parameter count, saved model size and batch-one CPU latency. On MotionSense, I would repeat the comparison within that dataset and report the change in macro-F1 due to distillation in each dataset. Each dataset can retain its six native classes for this design. If we later want to test pooled training, I would use the five shared classes and align the input channels and units first.

**Decision for discussion.** Would UCI HAR plus MotionSense be a suitable scope, with PAMAP2 reserved for a multi-sensor distillation extension?

Data sources and local activity coverage: [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [MotionSense](https://github.com/mmalekzadeh/motion-sense) · [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) · [Project data notes](../../../data/README.md)
