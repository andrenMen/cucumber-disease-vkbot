# Диаграммы проекта

## 1. Интеллект-карта (mind-map)
![Mind-map](diagrams/mind-map.png)

Центр: VK-бот диагностики болезней огурцов.
Ветки: данные (5 классов, Kaggle), модель (MobileNetV2, transfer learning),
бот (VK API, longpoll), технологии (Python, TensorFlow, vk_api),
документация (статья, диаграммы).

## 2. IDEF0 — контекстная диаграмма A-0
![IDEF0](diagrams/idef0.png)

- **Вход**: фото листа огурца (JPG/PNG)
- **Выход**: название болезни (рус.), уверенность (%), рекомендация
- **Управление**: правила VK API, список 5 классов, порог уверенности
- **Механизм**: Python 3.9, TensorFlow 2.13, MobileNetV2, vk_api, Pillow, NumPy

## 3. DFD — потоки данных
![DFD](diagrams/dfd.png)

Пользователь VK → VK API → бот (bot.py) → preprocess (resize 224×224,
normalize) → модель MobileNetV2 → вероятности классов → класс + % + текст →
VK API → пользователь.

## 4. BPMN — процесс обработки сообщения
![BPMN](diagrams/bpmn.png)

Дорожки: Пользователь / VK API / Бот.
Сценарий: сообщение → longpoll event → есть фото? → нет: «Прикрепите фото» →
да: скачать → preprocess → predict → сформировать ответ → отправить.

## 5. Модель данных
![Data-model](diagrams/data-model.png)

Сущности:
- **Пользователь**: vk_id, peer_id
- **Сообщение**: message_id, peer_id, text, attachments
- **Фото**: photo_url, sizes[]
- **Диагноз**: class_name, confidence, ru_name, description

Связи: Пользователь 1:N Сообщение; Сообщение 1:1 Фото; Фото 1:1 Диагноз.
