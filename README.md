# ML-DL_Ops

# ДЗ 1. ML-пайплайн и Docker
**Цель задания:** разработать индивидуальный ML-проект: прочитать данные из S3, обучить и сохранить sklearn
Pipeline, создать два Docker-контейнера (обучение и API), объединённых Docker Compose и
общим volume.

## Часть 1: создание и оформление репозитория, загрузка данных (Inside Airbnb).
**Цель задания:** реализовать чтение датасета, оформить репозиторий для дальнейшей работы.

### Источник данных
Данные взяты из проекта **Inside Airbnb** (Лондон):
- Тип данных: объявления аренды жилья (listing-level).
- Размер выборки: 5724 строки, 13 признаков.
- Примеры признаков: `latitude`, `longitude`, `accommodates`, `bedrooms`, `room_type`, `neighbourhood_cleansed`.

### Среда открытия ноутбука
Ноутбук `01_read_data.ipynb` открывается в **Google Colab** - это основная среда работы над проектом.
Альтернативы: Jupyter Notebook, JupyterLab. Версия Python: 3.13.

### Установка зависимостей
```bash
pip install boto3
```
## Часть 2: Обучение модели.
**Цель задания:** реализовать полный цикл обучения модели регрессии для предсказания стоимости аренды жилья в Лондоне за ночь.

### Реализованные требования: 
-  Чтение данных из S3;
-  Удаление технических колонок, фильтрация аномальных цен;
-  Разделение данных на train/validation/test;
-  Предобработка признаков;
-  Сравнение моделей, подбор гиперпараметров через GridSearchCV;
-  Расчет метрик на тестовой выборке (MAE, RMSE, R²).

## Часть 3: Воспроизводимость: sklearn Pipeline.
**Цель задания:** Объединить предобработку признаков и модель в sklearn.pipeline.Pipeline.

### Реализованные требования: 
- ColumnTransformer разделяет обработку признаков по типам: числовые — SimpleImputer (медиана) + StandardScaler, категориальные — SimpleImputer (константа) + OneHotEncoder;
- Модель — Ridge(alpha=1.0) с логарифмированием таргета через TransformedTargetRegressor;
- Обучаемые преобразования настраиваются только на тренировочных данных;
- Разделение данных на train/test, валидация не выделяется, т.к. alpha уже подобран в Части 2;
- Сохранение обученного Pipeline в model.pkl с помощью pickle;
- Загрузка Pipeline из файла и получение предсказаний без повторного обучения (выполнена проверка идентичности предсказаний).

## Часть 4: Docker Batch.
**Цель задания:** Перенесите обучение из ноутбука в обычный Python-скрипт. Контейнер должен выполнить весь процесс и завершиться.

### Реализованные требования: 
- Перенос обучения из ноутбука в Python-скрипт (чтение из S3, предобработка признаков, разбиение train/validation/test, обучение sklearn Pipeline, расчет метрик и сохранение модели).
- Сформирован Dockerfile для обучения, установка зависимостей из requirements.txt, копирование train.py внутрь образа.
- Сервис train в compose.yaml: контейнер выполняет весь цикл обучения и завершается с кодом 0.
- Модель сохраняется в artifacts/model.pkl через Docker volume.
- Параметры S3 передаются извне через переменные окружения из файла .env.

### Команды для запуска: 
* docker compose build
* docker compose up train

## Часть 5: Docker API и Docker Compose.
**Цель задания:** Добавить к проекту FastApi сервис предсказания: модель загружается из Docker volume без обучения, API принимает JSON с признаками и возвращает предсказанную стоимость аренды. 

### Реализованные требования: 
- Реализация POST /predict в Python-приложении FastAPI (predict.py): принимает JSON с признаками и возвращает предсказание (predicted_price);
- Загрузка готового Pipeline из artifacts/model.pkl при старте API, без повторного обучения;
- Сформирован отдельный Dockerfile для API (Dockerfile_api): установка зависимостей из requirements_api.txt, запуск uvicorn;
- Подключение того же Docker volume, что и у сервиса обучения;
- Сервис api в compose.yaml: проброс порта 8000:8000 и depends_on от сервиса train с condition: service_completed_successfully.

### Команды для запуска: 
* docker compose up --build (сначала запускается обучение, затем API; после строки Uvicorn running on http://0.0.0.0:8000 сервис готов принимать запросы)

### Пример запроса №1: 
```powershell
$body = @'
{
  "latitude": 51.5,
  "longitude": -0.12,
  "accommodates": 2,
  "bathrooms": 1.0,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 3,
  "neighbourhood_cleansed": "Camden",
  "property_type": "Apartment",
  "room_type": "Entire home/apt"
}
'@
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -Body $body -ContentType "application/json"
```

```text
predicted_price
---------------
        195.06
```

### Пример запроса №2: 
```powershell
$body2 = @'
{
  "latitude": 51.54,
  "longitude": -0.20,
  "accommodates": 6,
  "bathrooms": 2.0,
  "bedrooms": 3,
  "beds": 4,
  "minimum_nights": 5,
  "neighbourhood_cleansed": "Westminster",
  "property_type": "Apartment",
  "room_type": "Entire home/apt"
}
'@
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -Body $body2 -ContentType "application/json"
```

```text
predicted_price
---------------
        381.71
```

# ДЗ 2. MLflow, тесты, CI и Streamlit
**Цель задания:** выполнить регистрацию экспериментов, тесты, GitHub Actions и приложение для анализа предсказаний.

## Часть 1: MLflow.
**Цель задания:** Подключить MLflow

### Реализованные требования: 
- Переиспользуем логику из train.py;
- Запустили два эксперимента с разными значениями регуляризации (alpha 1.0 и 10.0);
- Для каждого запуска посмотрели и сохранили метрики.

### Результаты сравнения: 
| Запуск | alpha | MAE | RMSE | R² |
|--------|-------|-----|------|----|
| ridge_alpha_1.0 | 1.0 | 68.10 | 113.34 | 0.528 |
| ridge_alpha_10.0 | 10.0 | 68.13 | 112.20 | 0.538 |

## Часть 2: Тестирование.
**Цель задания:** Провести тесты, которые проверяют ключевые части пайплайна и API, без полного обучения, реального доступа к S3 и работающего Docker API.

### Реализованные требования: 
- подключен pytest и создана директория tests/ с набором тестов;
- тест чтения и подготовки данных - используется небольшой синтетический набор данных;
- тест преобразований Pipeline - проверяется корректность обработки признаков и предсказания;
- тест сохранения и загрузки Pipeline - сохраняет, загружает обратно и предсказания до и после совпадают;
- тест POST /predict - запрос принимает JSON с признаками и возвращает предсказанную цену;
- все тесты проходят локально одной командой pytest.

## Часть 3: CI: GitHub Actions.
**Цель задания:** Настроить автоматический запуск тестов в GitHub Actions при push и pull_request без использования Docker, S3, MLflow или обучения моделей.

### Реализованные требования: 
- создан workflow, настроен при выполнении `push` и `pull_request`;
- автоматизированная установка из `requirements.txt`, `requirements_api.txt`;
- выполнен успешный запуск workflow, который доступен для проверки в GitHub Actions (без Docker, S3-секретов, MLflow-сервера или полного обучения модели).

## Часть 4:  Streamlit
**Цель задания:** Создать локальный интерфейс анализа результатов инференса.

### Реализованные требования:
- подготовлено работающее Streamlit-приложение (`streamlit_app.py`);
- дашборд принимает два CSV файла: базовая выборка (с истинными ценами) и новая выборка для сравненяи;
- показывает число объектов в каждой выборке и описательные статистики предсказаний;
- подготовлены визуализации: показано распределение предсказаний по выборкам и оценка качества предсказаний;
- сравнивает базовую и новую выборки по распределению предсказаний.

### Подходы к формированию CSV файлов: 
- CSV с предсказаниями генерируются скриптом `make_predictions.py` (загружает обученную модель из `artifacts/model.pkl`, применяет к данным и сохраняет предсказания (`listing_id`, `predicted_price`, `price`);
- сами CSV файлы (`predictions_filtered.csv`, `predictions_new.csv`) в репозитории не размещены, поэтому перед запуском дашборда потребуется их сгенерировать.

### Команды для запуска:
#### 1) генерация CSV с предсказаниями (базовая выборка)
* python -c "import pandas as pd; df = pd.read_csv('train.csv'); df[df['price'] <= df['price'].quantile(0.99)].to_csv('train_filtered.csv', index=False)"
* python make_predictions.py --input train_filtered.csv --output predictions_filtered.csv

#### 2) новая выборка (район Camden)
* python -c "import pandas as pd; df = pd.read_csv('train.csv'); df[df['price'] <= df['price'].quantile(0.99)].query(\"neighbourhood_cleansed == 'Camden'\").to_csv('train_camden.csv', index=False)"
* python make_predictions.py --input train_camden.csv --output predictions_new.csv

##### 3) запуск дашборда
* streamlit run streamlit_app.py

### Демонстрация работы дашборда
[Посмотреть видео (36 сек)](dashboard_demo.mp4)
