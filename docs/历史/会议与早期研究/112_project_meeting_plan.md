# Knowledge Distillation for Lightweight Human Activity Recognition

**Project #112 · Proposed twelve-week dissertation plan**

### Research question

Does training with a larger teacher help a fixed lightweight video classifier recognise fight or violence labels on held-out clips? Does any gain over label smoothing carry across video sources?

I will use RLVS as the main benchmark and Hockey Fight as the sports-broadcast comparison. UCI HAR provides the motivation and an introductory example of teacher–student training. The video datasets assign labels to whole clips. Their available records support clip-level and cross-dataset evaluation. They do not establish who appears in each clip or which clips come from the same event.

### What I will compare

I will train the same 19,258-parameter 3D CNN with hard labels, label smoothing and the outputs of a larger teacher. I will use the same input clips, student initialisation and training budget for each paired seed. I will fit a teacher per source, select checkpoints on source validation clips and evaluate the frozen models on both test sets. I will report macro-F1, paired seed differences, parameter counts and batch-one CPU latency. Comparing training and validation losses over time will help distinguish late overfitting from a small difference between training methods.

### Starting evidence

Existing exploratory runs provide a reference for my own work. On the 1,328-clip RLVS pilot subset, average held-out macro-F1 was 83.46% with hard labels, 86.00% with label smoothing and 84.92% with distillation. On Hockey Fight the corresponding values were 94.05%, 94.90% and 95.11%. A repeated single frame gave the hard-label model 92.98% on Hockey Fight and 59.06% on RLVS. I will therefore prioritise RLVS for analysing the contribution of temporal information. My reproduction will identify the data version, the removed near-duplicates and the filename blocks used for splitting. These test sets have already been scored in the pilot. [Video pilot and split protocol](../../../experiments/video_kd_pilot/README.md) · [Earlier UCI benchmark](../../../experiments/uci_kd_thesis/正式测试结果.md)

### My work plan

![Twelve active weeks of video experiments and dissertation writing](../../112_project_gantt.png)

| Active weeks | Learning and experiments | Dissertation writing |
|---|---|---|
| 1–2 | Study distillation and both video datasets. Decode one clip, inspect its label and follow eight frames through a video student. Check which RLVS files are available and record the analysis cohort. | Draft the motivation and research question in week 1. Add related work and justify the choice of datasets in week 2. |
| 3–4 | Build the RLVS split and run a teacher and three matched students with one seed. Trace each loss and plot training and validation curves. | Draft the methods and draw the teacher–student training diagram. |
| 5–6 | Complete three paired RLVS seeds. Examine the errors corrected and introduced by distillation. Measure student size and CPU latency with a fixed input. | Write the main RLVS results, including the comparison with label smoothing and the efficiency table. |
| 7–8 | Train on Hockey Fight using the same protocol. Test both transfer directions with frozen weights. Check repeated-frame inputs and whether video dimensions or frame count predict the label. | Write the comparison and limitations. Circulate the core chapters by the end of week 8. |
| 9–10 | Rebuild the tables from predictions and resolve discrepancies. | Integrate feedback, write the abstract and conclusion, and finish the full first draft by the end of week 10. |
| 11–12 | Verify scripts, data manifests and figure provenance. | Revise the dissertation and prepare the submission materials. |

Week 1 begins on the 16th. The winter break pauses the count of active weeks. The final submission date follows the course timetable.
