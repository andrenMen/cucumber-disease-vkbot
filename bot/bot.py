#импорт библиотек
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
#настройки бота
GROUP_TOKEN = 'vk1.a.6CmiTH51g3UrAuerq4jwV-_O0BQpF6hX9ZgxbnnLr3tpDu-Gfx9U8eovjx6HZvNtLt37JAHrBRpGhXCYh2GV2jIMiGWr7R1Xk3-WabTkOSOlpa5cafc0vBARDaZtcrJ2Nfqg-kTv9hOnv623ST6-gKHYW2v096DuUc1_nMZ1aoXfH9rdK-9_KBck-xCikl2fQ7vXXy8rJ7kLTwMcD-y7Xg'
GROUP_ID = 241504124
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, 'cucumber_model.h5')
CLASSES_PATH = os.path.join(SCRIPT_DIR, 'class_names.json')
IMG_SIZE = 224
#русские названия болезней
russian_names = {
    'Bacterial_Wilt': 'Бактериальное увядание',
    'Downy_mildew': 'Ложная мучнистая роса (пероноспороз)',
    'Healthy_leaves': 'Здоровый лист',
    'Powdery_mildew': 'Мучнистая роса',
    'not_leaf': 'Не лист огурца'
}
#описания болезней для каждой категории
# описания болезней для каждой категории
descriptions = {
    'Bacterial_Wilt': 'Листья желтеют и вянут. Удалите больные растения, обработайте медьсодержащими препаратами. Улучшите вентиляцию.',
    'Downy_mildew': 'Желтые пятна на листьях. Обработайте бордоской жидкостью или ХОМ. Снизьте влажность.',
    'Healthy_leaves': 'Продолжайте регулярный осмотр и поддерживайте оптимальные условия.',
    'Powdery_mildew': 'Белый налет на листьях. Обработайте коллоидной серой или Топазом. Увеличьте циркуляцию воздуха.',
    'not_leaf': 'Пришлите четкое фото листа для диагностики.'}
#загружаем обученную модель и словарь классов
model = load_model(MODEL_PATH)
with open(CLASSES_PATH, 'r', encoding='utf-8') as f:
    class_names = json.load(f)
#подключаемся к VK через longpoll
vk_session = vk_api.VkApi(token=GROUP_TOKEN)
vk = vk_session.get_api()
longpoll = VkBotLongPoll(vk_session, GROUP_ID)
print('Бот запущен')
#основной цикл бота
for event in longpoll.listen():
    #реагируем только на новые сообщения
    if event.type != VkBotEventType.MESSAGE_NEW:
        continue
    message = event.object.message
    peer_id = message['peer_id']
    #игнорируем беседы
    if peer_id > 2000000000:
        continue
    #ищем фото во вложениях
    attachments = message.get('attachments', [])
    photo_url = None
    for att in attachments:
        if att['type'] == 'photo':
            photo_url = att['photo']['sizes'][-1]['url']
            break
    #если получено не фото,то просим прислать
    if not photo_url:
        vk.messages.send(peer_id=peer_id, message='Прикрепите фото листа', random_id=get_random_id())
        continue
    #скачиваем фото и готовим для модели
    response = requests.get(photo_url, timeout=10)
    img = Image.open(BytesIO(response.content)).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    img_array = np.array(img, dtype=np.float32)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    #получаем предсказание от модели
    preds = model.predict(img_array, verbose=0).flatten()
    predicted_idx = int(np.argmax(preds))
    confidence = float(preds[predicted_idx])
    predicted_class_name = class_names.get(str(predicted_idx), 'Неизвестно')
    #переводим название болезни на русский
    ru_name = russian_names.get(predicted_class_name, predicted_class_name)
    description = descriptions.get(predicted_class_name, 'Обратитесь к специалисту')
    #формируем ответ на русском
    text = 'Диагноз: ' + ru_name + ' (' + str(round(confidence * 100, 1)) + '%). ' + description
    #отправляем результат пользователю
    vk.messages.send(peer_id=peer_id, message=text, random_id=get_random_id())

