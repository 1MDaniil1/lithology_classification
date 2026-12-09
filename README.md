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

## Основная серия: scratch × heads × datasets

`bash run_main_suite.sh main_v1` выполняет 8 обучений: прямоугльные тайлы/квадратные тайлы x resnet18/resnet50 × linear/mlp. В каждом случае отдельный backbone с нуля, CNN-only, аугментации, балансировка, seed 42 (тренер), lr .001, до 200 эпох, patience 25. После выбора backbone по val: извлечение CNN-фичей один раз; HistGradientBoosting; DecisionTree; RandomForest. Все классификаторы работают в полной размерности признаков, без PCA. Выбор параметров исключительно по val macro-F1.

Для GPU 16 ГБ заданы консервативные batch=16 для ResNet18 и 8 для ResNet50, включая извлечение признаков; GPU-процессы последовательны. Пиковая память не измерялась; это не гарантия вместимости при других GPU-процессах.
