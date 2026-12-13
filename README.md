# Ранжирование объявлений в поиске

Решение задачи ранжирования объявлений в поисковой выдаче по метрике NDCG@10 (усреднённой по выдачам с действиями target > 0, где 1 — открытие карточки, 3 — контакт с продавцом).
Лучший результат на проверке Stepik — NDCG@10 = 0.30595891 (10 466 активных выдач) — бленд трёх ранжирующих моделей с z-нормировкой скоров внутри каждой выдачи (`search_id`):
- `0.60` — `CatBoostRanker` (`QuerySoftMax`, `depth=6`, `l2_leaf_reg=6.0`, 888 итераций на полном `train`) -> `submission_cb_5_14.csv`
- `0.22` — `CatBoostRanker` (`QuerySoftMax`, `depth=5`, `max_ctr_complexity=1`) -> `submission_cb.csv`
- `0.18` — `LightGBM` (`LGBMRanker`, `objective="rank_xendcg"`, линейный `label_gain=[0, 1, 2, 3]`) -> `submission_v4.csv`

## Ход экспериментов

Валидация проводилась по времени (последние 2 дня train откладывались в val, обучение велось с группировкой по search_id). Базовый ориентир на локальной валидации — сортировка по готовому признаку pctr (NDCG@10 = 0.262840).

| Этап	|  Что сделано	| NDCG@10 (Stepik) |
|-|-|-|
| 1. LightGBM v1 | 	LGBMRanker (lambdarank), групповые ранги и отклонения внутри search_id, словесный TF-IDF (1, 2), агрегаты по item_id | 0.28813316 |
| 2. Бленд v1 + v2 | Добавлены очистка [скрыто], символьный TF-IDF char_wb (3, 5), cat_smooth=30.0, z-нормировка скоров внутри search_id | 0.29259302 |
| 3. Бленд v1 + v2 + v3 | Линейный label_gain=[0, 1, 2, 3] под реальные веса target и относительная позиция первого совпадения слова запроса в заголовке	| 0.29648758|
|4. Бленд с CatBoost | Подключён CatBoostRanker (QuerySoftMax, depth=6, 888 деревьев на полном train) с весом 0.30	| 0.30404591 |
|5. Финальный бленд (выбран) | Убраны слабые ранние версии LightGBM, основной вес отдан CatBoost и LightGBM v4 (rank_xendcg)	| 0.30595891 |
| 6. Дополнительная проверка | Добавлен CatBoostRanker (depth=7, фиксированные 900 деревьев без early stopping) — прироста не дал из-за лёгкого переобучения |	0.30522268 |

## Итоги

Итоговый прогноз формируется как взвешенная сумма скоров трёх моделей после z-нормировки внутри каждого search_id (вычитание среднего и деление на стандартное отклонение по группе):
• 0.60 — CatBoostRanker (QuerySoftMax, depth=6, l2_leaf_reg=6.0, 888 деревьев на полном train) -> submission_cb_5_14.csv (009ge_ctboo.py);
• 0.22 — CatBoostRanker (QuerySoftMax, depth=5, max_ctr_complexity=1) -> submission_cb.csv (010cat2.py);
• 0.18 — LightGBM (LGBMRanker, objective="rank_xendcg", линейный label_gain=[0, 1, 2, 3]) -> submission_v4.csv (train_lgb_v4.py).

## Признаки

• Внутригрупповые признаки по search_id: размер выдачи, ранги, процентили, отклонения от среднего, z-score и отношение к максимуму/минимуму для pctr и price.
• Текстовые признаки (query и title): очистка маркера [скрыто], длины строк, точное совпадение и вхождение запроса в заголовок, пересечение слов, коэффициент Жаккара, относительная позиция первого совпадения, косинусное сходство по TF-IDF (слова (1, 2) и символьные n-граммы char_wb (3, 5)), взаимодействия текстовой близости с pctr.
• Агрегаты и преобразования: трансдуктивные статистики по item_id без использования target (item_shows_total, item_mean_pctr, item_mean_price), pctr_logit и категориальные признаки (category, location_id, user_known, user_history_present).

## Структура репозитория

• 009ge_ctboo.py — обучение основного CatBoostRanker (depth=6).
• 010cat2.py — обучение облегчённого CatBoostRanker (depth=5, max_ctr_complexity=1).
• train_lgb_v4.py — обучение LightGBM (rank_xendcg).
• make_final_blend.py — сборка финального бленда и упаковка в формат BOOTCAMP-TOP10-1.
• pack_submission.py — скрипт упаковки прогнозов для Stepik.
• requirements.txt — список зависимостей.

## Запуск
Поместите `train.csv.gz`, `test.csv.gz` и `sample_submission.csv` в корень проекта, затем выполните:

```bash
pip install -r requirements.txt
python 009ge_ctboo.py
python 010cat2.py
python train_lgb_v4.py
python make_final_blend.py
```

На выходе будут созданы `submission_final_blend.csv` и упакованный `submission-top10-final-blend.txt` (через `pack_submission.py`).

