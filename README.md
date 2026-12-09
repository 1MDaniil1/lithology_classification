# Lithology experiments 

## MLflow (открыть http://127.0.0.1:5000 в браузере после запуска)
```bash
uv run --frozen mlflow ui --backend-store-uri "sqlite:///$PWD/mlflow.db" --host 127.0.0.1 --port 5000
```

## Основные эксперименты

По умолчанию data=<мой локальный путь>; --data позволяет явно заменить. Этот launcher требует разделение train/val по скважинам. Test имеет известные пересечения по скважинам; они записываются в audit.json. Val содержит 12 классов, test 17: macro-F1 напрямую не сравнивать.

```bash
# Scratch CNN: линейная / MLP голова, затем бустинг и пары
for arch in resnet18 resnet50 efficientnet_b0; do
  for head in linear mlp; do
    uv run --frozen python run.py --name "${arch}_${head}_v1" --backbone "$arch" --head "$head" --batch 8 --augment --balance --boost-and-pairs || break 2
  done
done
# Цвет + текстура + полностью обучаемый ResNet18 с нуля
uv run --frozen python run.py --name scratch_fusion_v1 --features fusion --augment --balance
# Frozen ImageNet + fusion
uv run --frozen python run.py --name frozen_fusion_v1 --init imagenet --frozen --features fusion --augment --balance
# Полное дообучение ImageNet + fusion
uv run --frozen python run.py --name full_imagenet_fusion_v1 --init imagenet --features fusion --augment --balance
# Контекст: центральный тайл + до четырёх соседей; одна метка центрального
uv run --frozen python run.py --name context_mean_v1 --context mean --batch 4 --augment --balance
uv run --frozen python run.py --name context_transformer_v1 --context transformer --batch 4 --augment --balance
# Без случайных аугментаций: убрать --augment, выбрать новое --name
```

## Что проверять

- `run.py:validate`: путь, sha256 каждого файла, дубликаты между сплитами, скважины. Не проверяет истинность геологической метки.
- `legacy/fusion_features_ce.py:AugmentedTiles`: PIL RGB; Letterbox 498x222; ToTensor; Normalize. При --augment только train: mirror p=.5, brightness .20 / contrast .15 / saturation .15 / hue .005, autocontrast p=.15. Gaussian blur отсутствует в этом загрузчике. Фон по умолчанию чёрный, шум не включён.
- `legacy/core/experiment.py:Letterbox/transform`: после импорта проверить точные интерполяцию, padding и аугментации общего/контекстного загрузчика. Сейчас эти детали НЕ подтверждены, не считать их идентичными fusion-загрузчику без проверки.
- `legacy/fusion_features_ce.py:train_full_backbone`: RGB mean/std только train для scratch (с чёрным padding), константы ImageNet для ImageNet. Стандартизация hand-признаков только по train. Train sampler только для train.
- `legacy/fusion_features_ce.py:TrainableFusion.forward`: восстановление B×3×222×498 → backbone → concat hand/CNN → head. CNN-only не использует hand. MLP: Linear→ReLU→Dropout→Linear, без LayerNorm. Нормализация в backbone зависит от выбранной архитектуры.
- `legacy/core/experiment.py:train/predict`: после импорта проверить CE, веса классов, optimizer, eval/no_grad, выбор best по val, early stopping. Patience — отсутствие улучшения val, не универсальный детектор переобучения.
- `legacy/context_tiles.py:contexts/ContextDataset/ContextModel`: соседство только в одном split/object/hole, до .6 м; маски отсутствующих соседей; среднее или 2 TransformerEncoder слоя. Это трансформер над CNN-фичами тайлов, не ViT над пикселями.
- `legacy/extract_trained_resnet.py`: best.pt, strict state_dict, eval/inference_mode, без shuffle, хеши файлов. `boost_resnet.py`: fit train, выбор val; `pairwise_planes.py`: scaler/PCA2/SVM только на train пары, голосование. PCA2 теряет часть информации; её разделимость не доказывает переносимость.

## Версионирование

Каждый runs/NAME уникален. Внутри: source/ (копия запускаемого кода), source_hashes.json, tiles.jsonl, audit.json, commands.json, stage_N.log, train/config.json, train/best.pt и результаты downstream. MLflow хранит параметры, потоковые epoch-метрики и все эти артефакты, включая веса. Итоговые test-метрики пока лежат в JSON-артефактах, не в отдельных колонках UI. Не меняйте данные во время запуска. SHA256 позволяет проверить данные, но не восстанавливает их: оригинальные картинки нужно хранить отдельно.

Не запускайте старые скрипты напрямую для отслеживаемых опытов: обходится MLflow. Новые зависимости не объявлены эквивалентными историческим: точный старый uv.lock нужно отдельно сравнить после подключения SATA. Обучение и полноценный smoke-test сейчас не выполнялись; проверен синтаксис доступных исходников.

## Квадраты 4 см (добавлено)

Core уже импортирован. Для поддержанных run.py сценариев код теперь локальный; исходные датасеты остаются внешними. Исторические YOLO/DCID/DenseNet сценарии ещё не перенесены.

`--dataset squares4cm` выбирает `/run/media/nilyamb/SATA/lithology-training/prepared/squares17_4cm_v1` и вход 224×224. 18104 квадратных PNG по манифесту: train 12245, val 1963, test 3896. Разбиение отличается от holeval: train/val имеют 17 общих скважин. Требуется явный `--allow-shared-holes`; список пересечений сохраняется в audit.json. Проверка повторяющихся SHA256 между сплитами остаётся строгой. Не сравнивайте метрики этого набора с holeval как чистый эффект формы тайла.

```bash
uv run --frozen python run.py --dataset squares4cm --allow-shared-holes --check
uv run --frozen python run.py --dataset squares4cm --allow-shared-holes --name resnet18_squares4cm_linear_v1 --backbone resnet18 --init scratch --head linear --batch 16 --augment --balance --boost-and-pairs
```

`--width/--height` позволяют явно выбрать размер; `--data` переопределяет путь. Для произвольного квадратного набора используйте `--data PATH --width 224 --height 224`. Весь путь данных: fusion_features_ce.py AugmentedTiles.__getitem__ → RGB → train augmentation → Letterbox → ToTensor → Normalize → DataLoader → TrainableFusion.forward. Letterbox в core/experiment.py использует BILINEAR, сохраняет пропорции, центрирует на чёрном фоне, не обрезает изображение. Для квадратов и квадратного входа padding не требуется.

Уточнение: core/experiment.py transform (используется контекстными моделями) включает flip/ColorJitter на train даже без --augment; флаг добавляет autocontrast. В однотайловом AugmentedTiles все эти случайные аугментации управляются --augment. Эти две реализации не эквивалентны.

## Основная серия: scratch × heads × datasets

`bash run_main_suite.sh main_v1` выполняет 8 обучений: tiles/squares4cm × resnet18/resnet50 × linear/mlp. В каждом случае отдельный backbone с нуля, CNN-only, аугментации, балансировка, seed 42 (тренер), lr .001, до 200 эпох, patience 25. После выбора backbone по val: извлечение CNN-фичей один раз; HistGradientBoosting; DecisionTree; RandomForest. Все классификаторы работают в полной размерности признаков, без PCA. Выбор параметров исключительно по val macro-F1. Trees/forest используют невзвешенный fit, как исторический бустинг; балансировка CNN не означает балансировку downstream. Это новые базовые сравнения, а не воспроизведение ранее обученного RandomForest.

Для GPU 16 ГБ заданы консервативные batch=16 для ResNet18 и 8 для ResNet50, включая извлечение признаков; GPU-процессы последовательны. Пиковая память не измерялась; это не гарантия вместимости при других GPU-процессах. CPU лес ограничен четырьмя потоками. Полная сетка бустинга: leaves 7/15/31/63/127 × iterations 25/50/100/150/250/400. Дерево и лес: depth 5/10/20/None × min_leaf 5/20, лес 300 деревьев. Это может занять существенное время.

Успешные запуски помечаются SUCCESS и пропускаются при повторении той же команды; незавершённый запуск останавливает серию, автоматического возобновления checkpoint нет. Для нового опыта меняйте tag. При любой ошибке следующие эксперименты не стартуют. Результаты и модели находятся в runs/NAME/{train,boost,tree,forest}; код и артефакты также в MLflow. Попарные SVM в этой серии не запускаются; старый --boost-and-pairs остаётся доступен.

Сравнение tiles/squares включает различия разбиения: у squares есть общие train/val скважины. Поэтому разницу метрик нельзя приписывать только форме тайла. Проверен синтаксис скриптов, полный GPU-прогон не выполнялся.

## История MLflow в Git

В Git сохраняем `mlruns/` с отчётами, графиками и кодом запусков, а также `mlflow-history.db` со снимком параметров и метрик. Веса, numpy-массивы, pickle-модели, полные манифесты, логи исключены. Это история для просмотра, не архив для восстановления обученных моделей. Метаданные сохраняют названия скважин, локальные пути и имя пользователя; обезличивание не выполняется.

После завершения экспериментов, перед коммитом:
```bash
uv run --frozen python mlflow_history.py export
```

После клонирования (или обновления снимка), из корня проекта:
```bash
uv sync --frozen
uv run --frozen python mlflow_history.py prepare
uv run --frozen mlflow ui --backend-store-uri "sqlite:///$PWD/mlflow-view.db" --host 127.0.0.1 --port 5000
```

Открыть http://127.0.0.1:5000. `prepare` только создаёт локальную базу с исправленными путями, не запускает сервер. Перед повторным prepare остановите UI, использующий mlflow-view.db. Рабочая mlflow.db не изменяется. Снимок SQLite бинарный: не редактировать одновременно в разных ветках. Файлы артефактов текущего запуска попадают в mlruns лишь в конце, поэтому export делайте после завершения серии.
