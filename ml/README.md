## Датасет
Собственный датасет (не Kaggle).

## Структура датасета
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

## Как воспроизвести
1. Положить папку `cucumber_Leaf_Disease/` в корень проекта
   (рядом с папками `bot/`, `ml/`, `docs/`)
2. Открыть `огурцы ML.ipynb`, выполнить все ячейки
3. В папке `bot/` появятся `class_names.json` и `cucumber_model.h5`

## Требования к датасету
- Формат: JPG, JPEG, PNG, BMP
- Папки классов – **латиницей, без пробелов**
- Имена классов в `train/` и `test/` должны совпадать
- Минимум ~200 фото на класс (лучше 500+)
- Класс `not_leaf` – фото НЕ листьев огурца (руки, фон, другие растения)
