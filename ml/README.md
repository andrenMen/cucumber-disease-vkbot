# Обучение модели

## Файл
`cucmber_ML.ipynb` – ноутбук обучения.

## Что делает
1. Собирает пути к картинкам из `cucumber_Leaf_Disease/train` и `/test`.
2. Создаёт `tf.data.Dataset` с предобработкой под MobileNetV2.
3. Применяет аугментацию (flip, brightness, contrast).
4. Загружает MobileNetV2 без верхнего слоя (weights='imagenet').
5. Добавляет GlobalAveragePooling → Dropout → Dense(128) → Dropout → Dense(5, softmax).
6. Обучает 5 эпох с EarlyStopping и ModelCheckpoint.
7. Сохраняет `class_names.json` и `cucumber_model.h5` в папку `bot/`.

## Датасет

Собственный датасет (не Kaggle).

## Структура датасета

```text
cucumber_Leaf_Disease/
├── train/
│   ├── Bacterial_Wilt/
│   ├── Downy_mildew/
│   ├── Healthy_leaves/
│   ├── Powdery_mildew/
│   └── not_leaf/
└── test/
    ├── Bacterial_Wilt/
    ├── Downy_mildew/
    ├── Healthy_leaves/
    ├── Powdery_mildew/
    └── not_leaf/
