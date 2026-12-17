# Sənan · Experiment catalog

**English** · [Azərbaycanca](sanan_catalog.az.md)

[Research report](sanan_report.md) · [Model and verification guide](../models/NDWS_Sanan_v1/README.md)

This index links the original protocols, individual runs and comparison tables. The research report explains the findings in English. Historical lab notes retain their original language. Some notes include proposed follow-up experiments. Only entries with recorded results document completed runs. NDWS and WSTS reuse hypothesis numbers in separate series.

## Final NDWS experiments

- [NDWS and FireComp training audit](../runs/ndws_32952_audit/report.md)
- [BandGraph on NDWS and FireComp](../runs/ndws_32952_audit/graph_compare.md)
- [H1 Dual Encoder + Gated Fusion](../runs/ndws_32952_audit/h1_compare.md)
- [H1.1 · NDWS](../runs/ndws_32952_audit/h11_ndws/comparison.md)
- [Targeting 70% recall](../runs/ndws_32952_audit/h11_ndws/recall70.md)
- [NDWS · H1.2](../models/NDWS_Sanan_v1/comparison.md)

## NDWS research and benchmarks

- [Wildfire spread experiments and results](experiment_results.md)
- [Choosing a model for newly detected fire pixels](ndws_deep_research.md)
- [Order of NDWS hypothesis tests](ndws_experiments.md)
- [Fire-conditioned attention over environmental features](ndws_factor_attention.md) · [Code](ndws_factor_attention.py)
- [Predicting newly active areas on NDWS](spread_research.md)

## Temporal history, decoder and pooling

- [Decoder attention experiments](decoder_attention_experiments.md)
- [MaxPool, AvgPool and attention pooling](pooling_experiments.md)
- [Number of fire events and forecast quality](wsts_learning_curve.md) · [Code](wsts_learning_curve.py)
- [WSTS+ source geometry and detection timing](wsts_new_evidence.md)
- [Where does distant-fire ranking fail?](wsts_next_research.md)

## WSTS graphs, data volume, self-supervised learning and robustness

- [798 windows with a 960-step budget](wsts_798_duration.md) · [Code](wsts_798_duration.py)
- [Weaker auxiliary count supervision](wsts_band_count_light.md) · [Code](wsts_band_count_light.py)
- [Regularization and event-grouped replication of the 798-window graph](wsts_band_regularization.md) · [Code](wsts_band_regularization.py)
- [Fixed-band masked-day training at 1020 updates](wsts_band_ssl_budget.md) · [Code](wsts_band_ssl_budget.py)
- [Four independent modifications to distance-band attention](wsts_band_trials.md) · [Code](wsts_band_trials.py)
- [Distance-band graph with 798 training windows](wsts_bands_798.md) · [Code](wsts_bands_798.py)
- [Wind-corrected horizontal reflection on distance-band attention](wsts_bands_reflection.md) · [Code](wsts_bands_reflection.py)
- [H5. Does a recurrent bottleneck improve distant detection?](wsts_convgru.md) · [Code](wsts_convgru.py)
- [H2. Predict count and distribute it over distant pixels](wsts_count_head.md) · [Code](wsts_count_head.py)
- [H4. Detection hour at active pixels](wsts_detection_hour.md) · [Code](wsts_detection_hour.py)
- [WSTS experiment ledger](wsts_experiment_ledger.md)
- [Matched exposure for the WSTS fixed-band graph](wsts_exposure.md) · [Code](wsts_exposure.py)
- [Exterior fire nodes and local distance correction](wsts_exterior.md) · [Code](wsts_exterior.py)
- [H6. Spatial graph from current fire patches](wsts_fire_graph.md) · [Code](wsts_fire_graph.py)
- [H7. Learned displacement and direct detection](wsts_fire_motion.md) · [Code](wsts_fire_motion.py)
- [H3. Full-event distance before cropping](wsts_full_distance.md) · [Code](wsts_full_distance.py)
- [Replication of graph training and AP-based stopping](wsts_graph_replication.md) · [Code](wsts_graph_replication.py)
- [Observation hour and graph messages (H4 + H6)](wsts_hour_graph.md) · [Code](wsts_hour_graph.py)
- [Distance fusion on fixed-band graph predictions](wsts_hybrid.md)
- [H1. Window-level risk correction](wsts_risk_head.md) · [Code](wsts_risk_head.py)
- [Expanded masked-day pretraining and difficult-event diagnostics](wsts_ssl_expanded.md) · [Code](wsts_ssl_expanded.py)
- [Replicating masked-day SSL on seeds 45–47](wsts_ssl_replicate.md) · [Code](wsts_ssl_replicate.py)
- [Conservative augmentation for hour-aware wildfire graphs](wsts_v1_augmentation.md) · [Code](wsts_v1_augmentation.py)
- [Distance-band attention for V1](wsts_v1_bands.md) · [Code](wsts_v1_bands.py)
- [Auxiliary far-pixel count loss on V1 and distance-band attention](wsts_v1_count_pairs.md) · [Code](wsts_v1_count_pairs.py)
- [Discrete adaptive V1 graph](wsts_v1_discrete.md) · [Code](wsts_v1_discrete.py)
- [V1 training duration and overfitting checks](wsts_v1_duration.md) · [Code](wsts_v1_duration.py)
- [V1 ensemble and graph experiments](wsts_v1_ensemble.md) · [Code](wsts_v1_ensemble.py)
- [V1 training expansion on WildfireSpreadTS](wsts_v1_expansion.md) · [Code](wsts_v1_expansion.py)
- [V1 regularization and checkpoint selection](wsts_v1_regularization.md) · [Code](wsts_v1_regularization.py)
- [V1 replication and disjoint 2022 sample](wsts_v1_replication.md) · [Code](wsts_v1_replication.py)
- [V1 masked-day pretraining](wsts_v1_ssl.md) · [Code](wsts_v1_ssl.py)

## WSTS H1–H14, held-out events and ensembles

- [Four frozen WSTS score ensembles](wsts_ensemble_dev.md)
- [H1 historical proximity residual](wsts_h1_history.md) · [Code](wsts_h1_history.py)
- [H2 historical fire graph](wsts_h2.md) · [Code](wsts_h2.py)
- [H3 age-aware gated fusion](wsts_h3.md) · [Code](wsts_h3.py)
- [H4 adaptive graph residual gate](wsts_h4.md) · [Code](wsts_h4.py)
- [H5 late weight averaging](wsts_h5.md) · [Code](wsts_h5.py)
- [H6 event-balanced and hybrid sampling](wsts_h6.md) · [Code](wsts_h6.py)
- [H7 Missing observation training](wsts_h7.md) · [Code](wsts_h7.py)
- [H8 Spatial shifts and BlurPool](wsts_h8.md) · [Code](wsts_h8.py)
- [H9 Sparse point refinement](wsts_h9.md) · [Code](wsts_h9.py)
- [H10 Ranking objectives](wsts_h10.md) · [Code](wsts_h10.py)
- [H11 Ranking loss weight](wsts_h11.md) · [Code](wsts_h11.py)
- [H12 Distance-aware ranking](wsts_h12.md) · [Code](wsts_h12.py)
- [H12.1 through H12.4](wsts_h12_sweep.md) · [Code](wsts_h12_sweep.py)
- [H13 Block masking for ranking models](wsts_h13.md) · [Code](wsts_h13.py)
- [H14 BlurPool on four ranking models](wsts_h14.md) · [Code](wsts_h14.py)
- [WSTS 2020 independent event comparison](wsts_independent_2020.md)

## Label quality, multi-task learning and the M series

- [Five research directions and a WSTS label audit](wsts_data_review_dec17.md)
- [M1 · Auxiliary loss weight](wsts_m1_results.md)
- [M2 · Dropout and distant fire detections](wsts_m2_results.md)
- [M3 · Weight decay and distant fire detections](wsts_m3_results.md)
- [Four controlled WildfireSpreadTS experiments](wsts_methods_dec17.md)
- [WSTS multi-task learning for repeat detections](wsts_mtl_repeat.md) · [Code](wsts_mtl_repeat.py)
- [Shared and dual output results](wsts_mtl_tables.md) · [Code](wsts_mtl_tables.py)
- [Q1 – WSTS reflectance availability pilot](wsts_obs_results.md)
- [Shared repeat loss on seeds 45–47](wsts_shared_results.md)
