# импорт библиотек
import os
import json
import numpy as np
import requests
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
from io import BytesIO
import vk_api
from vk_api.bot_longpoll import VkBotLongPoll, VkBotEventType
from vk_api.utils import get_random_id
from vk_api.keyboard import VkKeyboard, VkKeyboardColor
from dotenv import load_dotenv

# загружаем переменные окружения из .env
load_dotenv()

# настройки бота
GROUP_TOKEN = os.environ.get('GROUP_TOKEN')
GROUP_ID = int(os.environ.get('GROUP_ID', 241504124))

if not GROUP_TOKEN:
    raise RuntimeError(
        'GROUP_TOKEN не задан. Скопируйте .env.example в .env и укажите токен VK.'
    )

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, 'cucumber_model.h5')
CLASSES_PATH = os.path.join(SCRIPT_DIR, 'class_names.json')
IMG_SIZE = 224

# русские названия болезней
russian_names = {
    'Bacterial_Wilt': 'Бактериальное увядание',
    'Downy_mildew': 'Ложная мучнистая роса (пероноспороз)',
    'Healthy_leaves': 'Здоровый лист',
    'Powdery_mildew': 'Мучнистая роса',
    'not_leaf': 'Не лист огурца'
}

# описания болезней для каждой категории
descriptions = {
    'Bacterial_Wilt': 'Листья желтеют и вянут. Удалите больные растения, обработайте медьсодержащими препаратами. Улучшите вентиляцию.',
    'Downy_mildew': 'Желтые пятна на листьях. Обработайте бордоской жидкостью или ХОМ. Снизьте влажность.',
    'Healthy_leaves': 'Продолжайте регулярный осмотр и поддерживайте оптимальные условия.',
    'Powdery_mildew': 'Белый налет на листьях. Обработайте коллоидной серой или Топазом. Увеличьте циркуляцию воздуха.',
    'not_leaf': 'Пришлите четкое фото листа для диагностики.'
}

# загружаем обученную модель и словарь классов
model = load_model(MODEL_PATH)
with open(CLASSES_PATH, 'r', encoding='utf-8') as f:
    class_names_raw = json.load(f)

# Если в json словарь, превращаем его в правильный список
if isinstance(class_names_raw, dict):
    if all(str(k).isdigit() for k in class_names_raw.keys()):
        # Если ключи это индексы ("0", "1"...)
        class_names = [class_names_raw[str(i)] for i in range(len(class_names_raw))]
    else:
        # Если ключи это названия, а значения индексы
        class_names = [k for k, v in sorted(class_names_raw.items(), key=lambda x: x[1])]
else:
    class_names = class_names_raw

# подключаемся к VK через longpoll
vk_session = vk_api.VkApi(token=GROUP_TOKEN)
vk = vk_session.get_api()
longpoll = VkBotLongPoll(vk_session, GROUP_ID)


# --- клавиатура с кнопками ---
def get_main_keyboard():
    keyboard = VkKeyboard(one_time=False)
    keyboard.add_button('Диагностика', color=VkKeyboardColor.POSITIVE)
    keyboard.add_button('О боте', color=VkKeyboardColor.SECONDARY)
    keyboard.add_line()
    keyboard.add_button('Статистика', color=VkKeyboardColor.PRIMARY)
    keyboard.add_button('Помощь', color=VkKeyboardColor.NEGATIVE)
    return keyboard.get_keyboard()


# --- текст ответов для кнопок ---
BUTTON_RESPONSES = {
    'Диагностика': '📸 Отправьте фотографию листа огурца, и я определю заболевание.',
    'О боте': '🤖 Бот для диагностики болезней огурцов.\n\n'
              'Технологии: Python, TensorFlow, MobileNetV2.\n'
              'Точность: ~93%.\n'
              'Авторы: Удовицкий А.С., Кушнерёва Я.Н., РГАУ-МСХА, 2026.',
    'Статистика': '📊 Статистика бота:\n'
                  '• Распознаётся 5 классов заболеваний\n'
                  '• Точность модели: ~93%\n'
                  '• Работает в реальном времени через VK LongPoll',
    'Помощь': '🆘 Помощь:\n'
              '1. Нажмите "Диагностика"\n'
              '2. Отправьте фото листа огурца\n'
              '3. Получите диагноз и рекомендации'
}


# --- предсказание болезни по изображению ---
def predict_disease(image_bytes: bytes):
    """Принимает байты изображения, возвращает (class_key, confidence)."""
    img = Image.open(BytesIO(image_bytes)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array, verbose=0)[0]
    predicted_idx = int(np.argmax(predictions))
    confidence = float(predictions[predicted_idx])
    class_key = class_names[predicted_idx]
    return class_key, confidence


# --- скачивание фото из VK ---
def download_photo(photo):
    """Скачивает фото максимального размера из attachment."""
    sizes = photo.get('sizes', [])
    # берём самый большой размер
    sizes_sorted = sorted(sizes, key=lambda s: s.get('width', 0), reverse=True)
    url = sizes_sorted[0]['url'] if sizes_sorted else photo.get('url')
    if not url:
        return None
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.content


# --- отправка ответа с диагнозом ---
def send_diagnosis(peer_id, image_bytes):
    try:
        class_key, confidence = predict_disease(image_bytes)
        ru_name = russian_names.get(class_key, class_key)
        description = descriptions.get(class_key, '')
        percent = round(confidence * 100, 1)

        message = (
            f'🔬 Результат диагностики:\n\n'
            f'📌 Класс: {ru_name}\n'
            f'🎯 Уверенность: {percent}%\n\n'
            f'💡 {description}'
        )
    except Exception as e:
        message = f'❌ Ошибка при анализе изображения: {e}'

    vk.messages.send(
        peer_id=peer_id,
        message=message,
        random_id=get_random_id(),
        keyboard=get_main_keyboard()
    )


# --- основной цикл бота ---
print("✅ Бот запущен и ожидает сообщений...")

for event in longpoll.listen():
    if event.type != VkBotEventType.MESSAGE_NEW:
        continue

    msg = event.obj.message
    text = msg.get('text', '').strip()
    peer_id = msg['peer_id']

    # 1. Обработка нажатий на кнопки меню
    if text in BUTTON_RESPONSES:
        vk.messages.send(
            peer_id=peer_id,
            message=BUTTON_RESPONSES[text],
            random_id=get_random_id(),
            keyboard=get_main_keyboard()
        )
        continue

    # 2. Обработка фотографий
    attachments = msg.get('attachments', [])
    photo_found = False
    for attach in attachments:
        if attach['type'] == 'photo':
            photo_found = True
            vk.messages.send(
                peer_id=peer_id,
                message='⏳ Фото получено. Анализирую...',
                random_id=get_random_id()
            )
            image_bytes = download_photo(attach['photo'])
            if image_bytes:
                send_diagnosis(peer_id, image_bytes)
            else:
                vk.messages.send(
                    peer_id=peer_id,
                    message='❌ Не удалось скачать изображение. Попробуйте ещё раз.',
                    random_id=get_random_id(),
                    keyboard=get_main_keyboard()
                )
            break

    if photo_found:
        continue

    # 3. Если прислали обычный текст — просим фото
    vk.messages.send(
        peer_id=peer_id,
        message='📷 Я понимаю только команды из меню или фотографии листа огурца. '
                'Нажмите "Диагностика" или отправьте фото.',
        random_id=get_random_id(),
        keyboard=get_main_keyboard()
    )
