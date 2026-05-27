# 🎬 FILM AI

Локальный AI‑сервис для поиска, оценки и рекомендаций фильмов.

FILM AI объединяет:

* интеллектуальные рекомендации;
* поиск похожих фильмов;
* AI‑поиск по описанию сюжета;
* систему пользовательских оценок;
* постеры и карточки фильмов;
* персональные рекомендации.

---

# 🚀 Возможности

## 🔍 Поиск фильмов

* живой поиск по названию;
* быстрые подсказки;
* fuzzy matching через RapidFuzz;
* постеры фильмов;
* ссылки на TMDB.

---

## 🎯 Рекомендации

### Похожие фильмы

Находит фильмы, похожие на выбранный.

Используется:

* collaborative filtering;
* cosine similarity;
* гибридная модель рекомендаций.

---

### Персональные рекомендации

FILM AI анализирует:

* оценки пользователя;
* похожесть фильмов;
* жанры;
* поведение других пользователей.

И формирует персональную подборку.

---

## 🧠 AI‑поиск по описанию

Можно искать фильм по смыслу:

Примеры:

* `space travel planet exploration`
* `magic school wizards`
* `love story in paris`

Используется semantic search.

---

## ⭐ Система оценок

Пользователь может:

* ставить оценки;
* быстро оценивать фильмы прямо из поиска;
* изменять оценки;
* удалять оценки.

Все изменения мгновенно обновляют персональные рекомендации.

---

# 🏗 Архитектура

## Frontend

* Streamlit

## Backend

* Python
* SQLite

## ML / Recommendation Engine

* Pandas
* Scikit‑learn
* Cosine Similarity
* TF‑IDF
* Hybrid Recommendation System

---

# 🧩 Используемые технологии

| Технология   | Назначение        |
| ------------ | ----------------- |
| Python       | Backend           |
| Streamlit    | UI                |
| SQLite       | База данных       |
| Pandas       | Обработка данных  |
| Scikit‑learn | ML / similarity   |
| RapidFuzz    | Умный поиск       |
| TMDB API     | Постеры и фильмы  |
| Joblib       | Сохранение модели |

---

# 📂 Структура проекта

```text
FilmAI/
│
├── app.py
├── recommender.py
├── semantic_search.py
├── storage.py
├── config.py
├── styles.css
│
├── data/
│   ├── ratings.dat
│   └── movies.dat
│
├── models/
│   └── movie_model.joblib
│
└── users.db
```

---

# ⚙ Установка

## 1. Клонировать проект

```bash
git clone <repo>
cd FilmAI
```

---

## 2. Установить зависимости

```bash
pip install -r requirements.txt
```

---

## 3. Создать `.env`

```env
TMDB_API_KEY=YOUR_TMDB_API_KEY
```

Получить ключ можно здесь:
[https://www.themoviedb.org/settings/api](https://www.themoviedb.org/settings/api)

---

# ▶ Запуск

```bash
streamlit run app.py
```

После запуска:

```text
http://localhost:8501
```

---

# 🧠 Как работает recommender

FILM AI использует гибридную систему рекомендаций.

## 1. Collaborative Filtering

Система анализирует:

* какие фильмы пользователи оценивали одинаково;
* какие фильмы нравятся похожим пользователям.

Используется:

```python
cosine_similarity(user_movie_matrix.T)
```

---

## 2. Content‑Based Filtering

Используются жанры фильмов:

```text
Action | Sci‑Fi | Adventure
```

Жанры векторизуются через TF‑IDF:

```python
TfidfVectorizer()
```

---

## 3. Hybrid Model

Финальная похожесть:

```text
70% — оценки пользователей
30% — жанры
```

---

# 🗄 База данных

SQLite хранит:

* пользователей;
* оценки;
* авторизацию.

---

# 🔐 Авторизация

Поддерживается:

* регистрация;
* логин;
* безопасное хэширование паролей;
* PBKDF2 SHA‑256.

---

# ⚡ Оптимизации

В проекте используются:

* кэширование Streamlit;
* preload постеров;
* lazy loading изображений;
* уменьшенные изображения TMDB;
* параллельная загрузка карточек.

---

# 📸 TMDB

Для постеров используется:

[https://www.themoviedb.org/](https://www.themoviedb.org/)

---

# 📈 Возможности для развития

Можно добавить:

* Telegram‑бота;
* AI‑чат по фильмам;
* рекомендации по настроению;
* трейлеры;
* watchlist;
* лайки;
* социальные функции;
* онлайн‑обновление модели.

---

# 👨‍💻 Автор

FILM AI — локальный AI‑проект для рекомендаций фильмов.

---

# 📜 License

MIT License
