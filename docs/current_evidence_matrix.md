# Current evidence matrix

This table is the boundary for the manuscript and figures. It prevents the
historical paper files, the no-video development branch and the exploratory
post-processing branch from being described as one experiment.

| Component | Verified scope | Permitted manuscript wording |
|---|---|---|
| Tagged 0.1.2 release | Historical seven-source interface and metadata, including a video proxy family | Describe as historical code only. Do not describe it as the current main model. |
| `CO2_MFIntegration_20261215` | No-video three-channel development branch, fixed windows and paired arms, development panels covering 2018–2023 | Describe the three learned media channels and heterogeneous modality contrasts. Do not write 2017 or claim universal multimodal improvement. |
| `CO2_MFFullDirection_20261216` | Exploratory neural-direction follow-up using the same development panels | Report only as a sensitivity or development analysis unless independently promoted. |
| `CO2_MFConsensus_20261216` | Exploratory fixed external correction of fitted outputs | Do not call it a newly fitted end-to-end MF-GTNNWR model. Its receipt records no manuscript change and no independent validation. |
| Social allocation and weather substitution | Existing downstream application receipts | Keep the allocation and weather-substitution definitions separate from model training. Do not describe weather substitution as a full future-emissions forecast. |

## Required corrections before a final paper update

1. The current no-video experiment files contain `B2018`–`B2023` and
   `H2018`–`H2023`. They do not verify a 2017 panel. A 2017–2023 statement
   requires a new registered input manifest and a closed run.
2. Video is excluded from the current candidate branch. It may remain in the
   historical metadata release, but it must not appear as a main-model input in
   the title, abstract, main architecture figure or Methods.
3. The first integration branch has a query-fusion MAE of 630.538 t versus
   639.262 t for its numeric arm, while the FG reference is 598.848 t. The
   later Consensus result is a post-processing sensitivity and cannot be used
   to claim that a refitted multimodal model dominates the FG reference.
4. Aggregate tables in `experiments/no_video_20261216/` have no property IDs.
   They support an audit trail, not a replacement for the qualified data and
   weights needed to reproduce the study estimates.
