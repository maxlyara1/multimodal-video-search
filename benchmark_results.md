# Video Search Retrieval & Late-Fusion Benchmark Results

Comparison of retrieval strategies and score-fusion methods across `50` evaluation queries (`20` speech, `10` OCR, `20` visual) over `31` videos:
- **ASR Only**: Speech transcripts baseline (`Whisper Turbo`)
- **Multimodal (Sum)**: Unweighted sum of cosine similarities with fixed per-query active modalities
- **Multimodal (RRF)**: Reciprocal Rank Fusion (`rrf_k = 60`) with fixed per-query active modalities
- **Multimodal (Max-per-Modality)**: Weighted max similarity per modality (`asr = 1.0`, `ocr = 0.8`, `visual = 0.7`) with fixed per-query active modalities
- **Multimodal (Max-per-Modality, Unrouted)**: Max-per-Modality when all three modalities remain active for every query

> [!IMPORTANT]
> **Evaluation Protocol**: To isolate vector retrieval and fusion mechanics from live LLM decomposition variance, `benchmark/tasks.json` uses fixed per-query modality selections, and `Hit@K` is computed at the video file level across the `31`-video corpus.

## Reproducibility Metadata

- **Baseline Commit**: `715d3a716f306c1a90f8cca717cabc826682f0d9`
- **Config (`configs/config.yaml`) SHA-256**: `ecd7fa91f16f`
- **Queries (`benchmark/tasks.json`) SHA-256**: `8e6a4ca588a2`
- **Dataset Manifest (`benchmark/dataset_manifest.json`) SHA-256**: `d2cfc176f711`
- **Embedding Model**: Local `Qwen/Qwen3-Embedding-0.6B` on Apple Silicon `MPS`
- **Vector Store**: Local `Qdrant` (`50` queries total)

## 1. Aggregate Video-Level Metrics (`Hit@K`)

| Strategy | Fusion Method | Modality Routing | `Hit@1` | `Hit@3` | Local Search Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ASR Only | Sum | None | `66.00%` | `80.00%` | `0.286s` |
| Multimodal | Simple Sum | Fixed | `70.00%` | `94.00%` | `0.406s` |
| Multimodal | RRF | Fixed | `88.00%` | `94.00%` | `0.401s` |
| **Multimodal** | **Max-per-Modality** | **Fixed** | **`90.00%`** | **`96.00%`** | **`0.416s`** |
| Multimodal | Max-per-Modality | None | `76.00%` | `88.00%` | `0.659s` |

## 2. Breakdown by Query Modality (`Hit@1`)

| Query Category | Count | ASR Only | Simple Sum | RRF | Max-per-Modality (Routed) | Max-per-Modality (Unrouted) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Speech` | 20 | `80.00%` | `70.00%` | `85.00%` | **`85.00%`** | `90.00%` |
| `OCR Text` | 10 | `70.00%` | `60.00%` | `80.00%` | **`90.00%`** | `80.00%` |
| `Visual Frame` | 20 | `50.00%` | `75.00%` | `95.00%` | **`95.00%`** | `60.00%` |

## 3. Per-Query Top-1 Retrieved Video

Queries below are Russian-language evaluation prompts matching the `31`-video Russian corpus (`SPEECH`, `OCR`, and `VISUAL` targets).

| Query | Category | Expected | ASR Only | Simple Sum | RRF | Max-per-Modality | Unrouted Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| "В каком направлении нужно откручивать верхушку ананаса" | `SPEECH` | `ananas` | `ananas` | `ananas` | `ananas` | `ananas` | `ananas` |
| "Какая консистенция должна получиться у теста для блинов" | `SPEECH` | `blini` | `blini` | `sirniki` | `blini` | `blini` | `blini` |
| "Стилист Михаил Политковский в титрах" | `OCR` | `bomber` | `zhara` | `sirniki` | `kosuha` | `rubashka` | `kosuha` |
| "Мужчина танцует в зеленой куртке" | `VISUAL` | `bomber` | `borsch` | `bomber` | `bomber` | `bomber` | `trench` |
| "Разбитое яйцо в белой миске" | `VISUAL` | `blini` | `kulich` | `pancakes` | `blini` | `blini` | `blini` |
| "Почему российский или белорусский сыр не подходит для карбонары" | `SPEECH` | `carbonara` | `carbonara` | `blini` | `carbonara` | `carbonara` | `carbonara` |
| "Как сделать ямочку под узлом при завязывании галстука" | `SPEECH` | `galstuk` | `galstuk` | `galstuk` | `galstuk` | `galstuk` | `shnurki` |
| "Инструкция по завязыванию галстука с надписью Slide the Tip Through the Hole" | `OCR` | `galstuk` | `galstuk` | `galstuk` | `galstuk` | `galstuk` | `galstuk` |
| "Человек режет свеклу ножом на разделочной доске" | `VISUAL` | `borsch` | `taco` | `borsch` | `borsch` | `borsch` | `taco` |
| "Нарезка бекона на ярко-желтой доске" | `VISUAL` | `carbonara` | `carbonara` | `carbonara` | `carbonara` | `carbonara` | `carbonara` |
| "кто придумал куртку косуху в 1928 году" | `SPEECH` | `kosuha` | `bomber` | `bomber` | `kosuha` | `kosuha` | `kosuha` |
| "какое соотношение отжатого хлеба к мясу должно быть в идеальных котлетах" | `SPEECH` | `kotleti` | `kotleti` | `kotleti` | `kotleti` | `kotleti` | `kotleti` |
| "косуха Saint Laurent ЦУМ" | `OCR` | `kosuha` | `borsch` | `borsch` | `upload_9eb1c395_2026-05-23_13-32-54` | `kosuha` | `kosuha` |
| "белые кеды на синем фоне" | `VISUAL` | `kedi` | `kedi` | `kedi` | `kedi` | `kedi` | `kedi` |
| "человек жарит котлеты на сковороде" | `VISUAL` | `kotleti` | `kotleti` | `pancakes` | `sirniki` | `sirniki` | `kotleti` |
| "рецепт пышных и влажных куличей со сливками" | `SPEECH` | `kulich` | `kulich` | `kulich` | `kulich` | `kulich` | `kulich` |
| "выкручивать перегоревшую лампочку против часовой стрелки" | `SPEECH` | `lampochka` | `lampochka` | `lampochka` | `lampochka` | `lampochka` | `lampochka` |
| "КАК ПРАВИЛЬНО ЧИСТИТЬ БОТИНКИ ШАГ УБРАТЬ ПЫЛЬ" | `OCR` | `obuv` | `obuv` | `obuv` | `obuv` | `obuv` | `obuv` |
| "натирание лимонной цедры на терке" | `VISUAL` | `kulich` | `kulich` | `pelmeni` | `kulich` | `kulich` | `pelmeni` |
| "три лампочки лежат на столе" | `VISUAL` | `lampochka` | `lampochka` | `lampochka` | `lampochka` | `lampochka` | `lampochka` |
| "Сколько минут нужно варить пельмени после их всплытия?" | `SPEECH` | `pelmeni` | `pelmeni` | `pelmeni` | `pelmeni` | `pelmeni` | `pelmeni` |
| "Почему для пышности панкейков нужно взбивать белки и желтки отдельно?" | `SPEECH` | `pancakes` | `pancakes` | `pancakes` | `pancakes` | `pancakes` | `pancakes` |
| "Надпись СПОРТИВНАЯ ОДЕЖДА на экране" | `OCR` | `palto` | `szhi` | `szhi` | `palto` | `palto` | `palto` |
| "Маленькая собака сидит в миске с ножом и вилкой" | `VISUAL` | `pelmeni` | `taco` | `pelmeni` | `pelmeni` | `pelmeni` | `pelmeni` |
| "Стопка панкейков на тарелке рядом с банкой меда" | `VISUAL` | `pancakes` | `pancakes` | `pancakes` | `pancakes` | `pancakes` | `pancakes` |
| "сколько грамм сухих дрожжей нужно для теста на пиццу" | `SPEECH` | `pizza` | `pizza` | `pizza` | `pizza` | `pizza` | `pizza` |
| "как правильно варить желтки с сахаром для домашнего пломбира чтобы они не свернулись" | `SPEECH` | `plombir` | `pancakes` | `pancakes` | `pancakes` | `pancakes` | `plombir` |
| "надпись обход блокировки на экране" | `OCR` | `roblox` | `roblox` | `roblox` | `roblox` | `roblox` | `roblox` |
| "человек нарезает круглую пиццу ножом на пергаменте" | `VISUAL` | `pizza` | `pizza` | `pizza` | `pizza` | `pizza` | `pizza` |
| "накладывание шарика белого мороженого специальной ложкой в миску" | `VISUAL` | `plombir` | `sirniki` | `plombir` | `plombir` | `plombir` | `sirniki` |
| "Сколько времени нужно держать рубашку в пластиковом пакете перед глажкой?" | `SPEECH` | `rubashka` | `plombir` | `plombir` | `pizza` | `tea` | `pizza` |
| "Как правильно собирать домашние шампиньоны - выкручивать или срезать?" | `SPEECH` | `shampinioni` | `shampinioni` | `shampinioni` | `shampinioni` | `shampinioni` | `shampinioni` |
| "Надпись Как правильно завязывать шнурки на экране" | `OCR` | `shnurki` | `shnurki` | `shnurki` | `shnurki` | `shnurki` | `shnurki` |
| "Мужчина в коричневом свитере гладит белую ткань на столе" | `VISUAL` | `rubashka` | `taco` | `rubashka` | `rubashka` | `rubashka` | `rubashka` |
| "Грибы шампиньоны в коробке на столе" | `VISUAL` | `shampinioni` | `shampinioni` | `shampinioni` | `shampinioni` | `shampinioni` | `shampinioni` |
| "Методом проб и ошибок вывел рецепт идеальных сырников" | `SPEECH` | `sirniki` | `sirniki` | `sirniki` | `sirniki` | `sirniki` | `sirniki` |
| "Как вести себя на первом свидании" | `SPEECH` | `svidanie` | `svidanie` | `svidanie` | `svidanie` | `svidanie` | `svidanie` |
| "Рецепты на YouTube Калнина Наталья творог манная крупа" | `OCR` | `sirniki` | `sirniki` | `sirniki` | `sirniki` | `sirniki` | `sirniki` |
| "Собака в поварском колпаке держит табличку с надписью I love you" | `VISUAL` | `shproti` | `upload_9eb1c395_2026-05-23_13-32-54` | `shproti` | `shproti` | `shproti` | `pelmeni` |
| "Женщина в белой рубашке и черных брюках" | `VISUAL` | `svidanie` | `rubashka` | `svidanie` | `svidanie` | `svidanie` | `palto` |
| "Приветствие Евгения на кулинарном канале Макареич Кичин" | `SPEECH` | `taco` | `shproti` | `blini` | `shproti` | `shproti` | `taco` |
| "Как правильно заваривать чай методом проливов" | `SPEECH` | `tea` | `tea` | `tea` | `tea` | `tea` | `tea` |
| "Рекомендация по температуре воды для заваривания черного чая" | `OCR` | `tea` | `tea` | `tea` | `tea` | `tea` | `tea` |
| "Человек перемешивает нашинкованную капусту в миске" | `VISUAL` | `szhi` | `taco` | `borsch` | `szhi` | `szhi` | `taco` |
| "Нарезка репчатого лука кубиками на деревянной доске" | `VISUAL` | `taco` | `taco` | `borsch` | `taco` | `taco` | `taco` |
| "Кто изобрел плащ тренч согласно истории?" | `SPEECH` | `trench` | `trench` | `trench` | `trench` | `trench` | `trench` |
| "Исследование влияния сообщений Банка России на динамику финансовых рынков" | `SPEECH` | `upload_9eb1c395_2026-05-23_13-32-54` | `upload_9eb1c395_2026-05-23_13-32-54` | `upload_9eb1c395_2026-05-23_13-32-54` | `upload_9eb1c395_2026-05-23_13-32-54` | `upload_9eb1c395_2026-05-23_13-32-54` | `upload_9eb1c395_2026-05-23_13-32-54` |
| "Костюм Calvin Klein 205W39NYC и бренд Burbery в описании" | `OCR` | `trench` | `trench` | `sirniki` | `trench` | `trench` | `kosuha` |
| "Кошка лежит на деревянной скамейке" | `VISUAL` | `zhara` | `taco` | `zhara` | `zhara` | `zhara` | `kulich` |
| "Женщина сидит за столом с бокалом вина" | `VISUAL` | `vino` | `vino` | `vino` | `vino` | `vino` | `vino` |

## 4. Analysis & Key Takeaways

1. **Late-Fusion Strategy Comparison**: With fixed per-query modality routing, `Max-per-Modality` achieved the strongest aggregate retrieval accuracy: video-level `Hit@1` reached `90.00%` (`+24.0 percentage points` over the `66.00%` ASR-only baseline) and `Hit@3` reached `96.00%` (`+16.0 percentage points` over `80.00%`). Reciprocal Rank Fusion (`RRF`, `88.00%` `Hit@1`, `94.00%` `Hit@3`) trailed by `1` query out of `50`.
2. **Impact of Modality Routing**: Comparing routed vs. unrouted `Max-per-Modality` (`90.00%` vs. `76.00%` `Hit@1`, `96.00%` vs. `88.00%` `Hit@3`) shows that suppressing irrelevant modalities reduces cross-modal retrieval noise by `+14.0 percentage points` on `Hit@1`. End-to-end automated routing via Gemini was intentionally excluded from this isolated retrieval benchmark to prevent external LLM variance from confounding fusion comparisons.
3. **Why Simple Sum Underperforms `RRF` and `Max-per-Modality`**: Adding raw cosine similarities across channels (`Simple Sum`) lifts `Hit@3` to `94.00%` vs. `80.00%` ASR-only, but only reaches `70.00%` `Hit@1` because cosine score distributions differ across ASR, OCR, and visual captions. Both rank-based `RRF` (`88.00%`) and weighted `Max-per-Modality` (`90.00%`) resolve this calibration gap.
4. **Local Search Latency**: Mean local retrieval latency (including local `Qwen3-Embedding-0.6B` query encoding on Apple Silicon `MPS`, `Qdrant` lookup, and late fusion) is `0.286s` for `ASR Only` and `0.401s-0.416s` across routed multimodal strategies (`0.659s` when querying all three collections unrouted).
