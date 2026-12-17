# Sənan · Sınaq kataloqu

[English](sanan_catalog.md) · **Azərbaycanca**

[Əsas hesabat](sanan_report.az.md) · [Yekun model](../models/NDWS_Sanan_v1/README.az.md)

Burada ilkin protokolları və mərhələ-mərhələ nəticələri saxladım. Bəzi qeydlərdə həmin gün üçün növbəti addımlar da təsvir edilir. Bunlar planlardır. İcra edilmiş sınaqları nəticə cədvəlləri ilə ayırmaq olar. Müxtəlif tarixlərdə WSTS və NDWS üçün hipotez nömrələri təkrar istifadə edilib. İlkin texniki qeydlərin bir hissəsi ingilis dilindədir.

## NDWS üzrə son sınaqlar

- [NDWS və FireComp · Sənan, U-Net](../runs/ndws_32952_audit/report.md)
- [NDWS və FireComp üzərində BandGraph](../runs/ndws_32952_audit/graph_compare.md)
- [H1 Dual Encoder + Gated Fusion](../runs/ndws_32952_audit/h1_compare.md)
- [H1.1 · NDWS](../runs/ndws_32952_audit/h11_ndws/comparison.md)
- [70% recall hədəfi](../runs/ndws_32952_audit/h11_ndws/recall70.md)
- [NDWS · H1.2](../models/NDWS_Sanan_v1/comparison.az.md)

## NDWS, ilkin araşdırma və benchmark

- [Wildfire spread experiments and results](experiment_results.md)
- [Sabah yeni görünən yanğın pikselləri üçün hansı modeli quraq?](ndws_deep_research.md)
- [NDWS hipotezlərinin sınaq sırası](ndws_experiments.md)
- [NDWS-də yanğına görə mühit faktorlarının attention sınağı](ndws_factor_attention.md) · [Kod](ndws_factor_attention.py)
- [NDWS-də yeni yanan sahəni necə daha yaxşı proqnozlaşdıraq?](spread_research.md)

## Zaman tarixçəsi, decoder və pooling

- [Decoder-də attention sınaqları](decoder_attention_experiments.md)
- [MaxPool, AvgPool və attention pooling](pooling_experiments.md)
- [Yanğın hadisələrinin sayı və proqnoz keyfiyyəti](wsts_learning_curve.md) · [Kod](wsts_learning_curve.py)
- [WSTS+ source geometry and detection timing](wsts_new_evidence.md)
- [Where does distant-fire ranking fail?](wsts_next_research.md)

## WSTS qrafları, məlumat həcmi, SSL və sabitlik

- [798 windows with a 960-step budget](wsts_798_duration.md) · [Kod](wsts_798_duration.py)
- [Weaker auxiliary count supervision](wsts_band_count_light.md) · [Kod](wsts_band_count_light.py)
- [Regularization and event-grouped replication of the 798-window graph](wsts_band_regularization.md) · [Kod](wsts_band_regularization.py)
- [Fixed-band masked-day training at 1020 updates](wsts_band_ssl_budget.md) · [Kod](wsts_band_ssl_budget.py)
- [Four independent modifications to distance-band attention](wsts_band_trials.md) · [Kod](wsts_band_trials.py)
- [Distance-band graph with 798 training windows](wsts_bands_798.md) · [Kod](wsts_bands_798.py)
- [Wind-corrected horizontal reflection on distance-band attention](wsts_bands_reflection.md) · [Kod](wsts_bands_reflection.py)
- [H5. Does a recurrent bottleneck improve distant detection?](wsts_convgru.md) · [Kod](wsts_convgru.py)
- [H2. Predict count and distribute it over distant pixels](wsts_count_head.md) · [Kod](wsts_count_head.py)
- [H4. Detection hour at active pixels](wsts_detection_hour.md) · [Kod](wsts_detection_hour.py)
- [WSTS experiment ledger](wsts_experiment_ledger.md)
- [Matched exposure for the WSTS fixed-band graph](wsts_exposure.md) · [Kod](wsts_exposure.py)
- [Exterior fire nodes and local distance correction](wsts_exterior.md) · [Kod](wsts_exterior.py)
- [H6. Spatial graph from current fire patches](wsts_fire_graph.md) · [Kod](wsts_fire_graph.py)
- [H7. Learned displacement and direct detection](wsts_fire_motion.md) · [Kod](wsts_fire_motion.py)
- [H3. Full-event distance before cropping](wsts_full_distance.md) · [Kod](wsts_full_distance.py)
- [Replication of graph training and AP-based stopping](wsts_graph_replication.md) · [Kod](wsts_graph_replication.py)
- [Observation hour and graph messages (H4 + H6)](wsts_hour_graph.md) · [Kod](wsts_hour_graph.py)
- [Distance fusion on fixed-band graph predictions](wsts_hybrid.md)
- [H1. Window-level risk correction](wsts_risk_head.md) · [Kod](wsts_risk_head.py)
- [Expanded masked-day pretraining and difficult-event diagnostics](wsts_ssl_expanded.md) · [Kod](wsts_ssl_expanded.py)
- [Replicating masked-day SSL on seeds 45–47](wsts_ssl_replicate.md) · [Kod](wsts_ssl_replicate.py)
- [Conservative augmentation for hour-aware wildfire graphs](wsts_v1_augmentation.md) · [Kod](wsts_v1_augmentation.py)
- [Distance-band attention for V1](wsts_v1_bands.md) · [Kod](wsts_v1_bands.py)
- [Auxiliary far-pixel count loss on V1 and distance-band attention](wsts_v1_count_pairs.md) · [Kod](wsts_v1_count_pairs.py)
- [Discrete adaptive V1 graph](wsts_v1_discrete.md) · [Kod](wsts_v1_discrete.py)
- [V1 training duration and overfitting checks](wsts_v1_duration.md) · [Kod](wsts_v1_duration.py)
- [V1 ensemble and graph experiments](wsts_v1_ensemble.md) · [Kod](wsts_v1_ensemble.py)
- [V1 training expansion on WildfireSpreadTS](wsts_v1_expansion.md) · [Kod](wsts_v1_expansion.py)
- [V1 regularization and checkpoint selection](wsts_v1_regularization.md) · [Kod](wsts_v1_regularization.py)
- [V1 replication and disjoint 2022 sample](wsts_v1_replication.md) · [Kod](wsts_v1_replication.py)
- [V1 masked-day pretraining](wsts_v1_ssl.md) · [Kod](wsts_v1_ssl.py)

## WSTS H1–H14, hadisə yoxlaması və ansambllar

- [Four frozen WSTS score ensembles](wsts_ensemble_dev.md)
- [H1 historical proximity residual](wsts_h1_history.md) · [Kod](wsts_h1_history.py)
- [H2 historical fire graph](wsts_h2.md) · [Kod](wsts_h2.py)
- [H3 age-aware gated fusion](wsts_h3.md) · [Kod](wsts_h3.py)
- [H4 adaptive graph residual gate](wsts_h4.md) · [Kod](wsts_h4.py)
- [H5 late weight averaging](wsts_h5.md) · [Kod](wsts_h5.py)
- [H6 event-balanced and hybrid sampling](wsts_h6.md) · [Kod](wsts_h6.py)
- [H7 Missing observation training](wsts_h7.md) · [Kod](wsts_h7.py)
- [H8 Spatial shifts and BlurPool](wsts_h8.md) · [Kod](wsts_h8.py)
- [H9 Sparse point refinement](wsts_h9.md) · [Kod](wsts_h9.py)
- [H10 Ranking objectives](wsts_h10.md) · [Kod](wsts_h10.py)
- [H11 Ranking loss weight](wsts_h11.md) · [Kod](wsts_h11.py)
- [H12 Distance-aware ranking](wsts_h12.md) · [Kod](wsts_h12.py)
- [H12.1 through H12.4](wsts_h12_sweep.md) · [Kod](wsts_h12_sweep.py)
- [H13 Block masking for ranking models](wsts_h13.md) · [Kod](wsts_h13.py)
- [H14 BlurPool on four ranking models](wsts_h14.md) · [Kod](wsts_h14.py)
- [WSTS 2020 independent event comparison](wsts_independent_2020.md)

## Etiket, çoxhədəfli təlim və M seriyası

- [WSTS üzrə beş istiqamət və etiket auditi](wsts_data_review_dec17.md)
- [M1 · Köməkçi itkinin çəkisi](wsts_m1_results.md)
- [M2 · Dropout və uzaq yanğın aşkarlamaları](wsts_m2_results.md)
- [M3 · Weight decay və uzaq yanğın aşkarlamaları](wsts_m3_results.md)
- [WildfireSpreadTS üçün dörd nəzarətli sınaq](wsts_methods_dec17.md)
- [WSTS multi-task learning for repeat detections](wsts_mtl_repeat.md) · [Kod](wsts_mtl_repeat.py)
- [Shared və Dual üzrə nəticələr](wsts_mtl_tables.md) · [Kod](wsts_mtl_tables.py)
- [Q1 – WSTS reflectance availability pilot](wsts_obs_results.md)
- [Shared repeat loss on seeds 45–47](wsts_shared_results.md)
