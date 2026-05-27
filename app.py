from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import string
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import requests
import streamlit as st
from openai import OpenAI
from streamlit_cookies_controller import CookieController
from streamlit_searchbox import st_searchbox

from config import get_settings
from recommender import RecommenderEngine, build_engine_from_movielens
from storage import SQLiteStorage

settings = get_settings()
storage = SQLiteStorage(settings.db_path)

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

groq_client = (
    OpenAI(
        api_key=GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1",
    )
    if GROQ_API_KEY
    else None
)

# w342 грузится быстрее, чем w500. Для карточек этого обычно достаточно.
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w342"
AUTH_DB_PATH = settings.db_path

st.set_page_config(page_title="Films AI", page_icon="🎬", layout="wide")

cookies = CookieController()
AUTH_COOKIE_NAME = "films_ai_auth"


def load_css_file(filename: str) -> None:
    css_path = Path(__file__).with_name(filename)

    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


load_css_file("styles.css")


# =========================
# AUTH DB
# =========================
def get_auth_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(AUTH_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_auth_db() -> None:
    with get_auth_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                display_name TEXT,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
            """
        )

        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(users)").fetchall()
        }

        if "display_name" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN display_name TEXT")

        if "created_at" not in columns:
            conn.execute(
                "ALTER TABLE users ADD COLUMN created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP"
            )

        if "is_pro" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN is_pro INTEGER DEFAULT 0")

        if "is_admin" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER DEFAULT 0")

        if "description_search_count" not in columns:
            conn.execute(
                "ALTER TABLE users ADD COLUMN description_search_count INTEGER DEFAULT 0"
            )

        conn.execute(
            """
            UPDATE users
            SET display_name = username
            WHERE display_name IS NULL OR display_name = ''
            """
        )

        conn.execute("UPDATE users SET is_pro = 0 WHERE is_pro IS NULL")
        conn.execute("UPDATE users SET is_admin = 0 WHERE is_admin IS NULL")
        conn.execute(
            """
            UPDATE users
            SET description_search_count = 0
            WHERE description_search_count IS NULL
            """
        )

        conn.commit()


def normalize_username(username: str) -> str:
    return username.strip().lower()


def validate_username(username: str) -> tuple[bool, str]:
    username = normalize_username(username)

    if not username:
        return False, "Логин не может быть пустым."

    if len(username) < 3:
        return False, "Логин должен быть не короче 3 символов."

    if len(username) > 20:
        return False, "Логин должен быть не длиннее 20 символов."

    allowed_chars = set(string.ascii_letters + string.digits + "._")
    if any(ch not in allowed_chars for ch in username):
        return False, "Логин может содержать только буквы, цифры, точку и подчёркивание."

    if username[0] in "._" or username[-1] in "._":
        return False, "Логин не должен начинаться или заканчиваться точкой или подчёркиванием."

    return True, ""


def validate_display_name(display_name: str) -> tuple[bool, str]:
    display_name = display_name.strip()

    if not display_name:
        return False, "Имя не может быть пустым."

    if len(display_name) < 2:
        return False, "Имя должно быть не короче 2 символов."

    if len(display_name) > 30:
        return False, "Имя должно быть не длиннее 30 символов."

    return True, ""


def validate_password(password: str) -> tuple[bool, str]:
    if len(password) < 8:
        return False, "Пароль должен содержать минимум 8 символов."

    if not any(ch.isalpha() for ch in password):
        return False, "Пароль должен содержать хотя бы одну букву."

    if not any(ch.isdigit() for ch in password):
        return False, "Пароль должен содержать хотя бы одну цифру."

    return True, ""


def hash_password(password: str, salt: bytes | None = None) -> str:
    if salt is None:
        salt = secrets.token_bytes(16)

    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        100_000,
    )

    salt_b64 = base64.b64encode(salt).decode("utf-8")
    hash_b64 = base64.b64encode(pwd_hash).decode("utf-8")

    return f"{salt_b64}${hash_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_b64, hash_b64 = stored_hash.split("$", 1)
        salt = base64.b64decode(salt_b64.encode("utf-8"))
        expected_hash = base64.b64decode(hash_b64.encode("utf-8"))
    except Exception:
        return False

    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        100_000,
    )

    return hmac.compare_digest(pwd_hash, expected_hash)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_auth_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)

    with get_auth_connection() as conn:
        conn.execute(
            """
            INSERT INTO auth_sessions (token_hash, user_id)
            VALUES (?, ?)
            """,
            (hash_token(token), user_id),
        )
        conn.commit()

    return token


def delete_auth_session(token: str) -> None:
    with get_auth_connection() as conn:
        conn.execute(
            """
            DELETE FROM auth_sessions
            WHERE token_hash = ?
            """,
            (hash_token(token),),
        )
        conn.commit()


def create_user(username: str, display_name: str, password: str) -> tuple[bool, str, int | None]:
    username = normalize_username(username)
    display_name = display_name.strip()

    ok, msg = validate_username(username)
    if not ok:
        return False, msg, None

    ok, msg = validate_display_name(display_name)
    if not ok:
        return False, msg, None

    ok, msg = validate_password(password)
    if not ok:
        return False, msg, None

    password_hash = hash_password(password)

    try:
        with get_auth_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (
                    username,
                    display_name,
                    password_hash,
                    is_pro,
                    is_admin,
                    description_search_count
                )
                VALUES (?, ?, ?, 0, 0, 0)
                """,
                (username, display_name, password_hash),
            )
            conn.commit()
            user_id = cursor.lastrowid

        return True, "Пользователь создан.", int(user_id)

    except sqlite3.IntegrityError:
        return False, "Такой логин уже существует.", None


def authenticate_user(username: str, password: str) -> tuple[bool, int | None, str | None]:
    username = normalize_username(username)

    with get_auth_connection() as conn:
        row = conn.execute(
            """
            SELECT id, username, display_name, password_hash
            FROM users
            WHERE username = ?
            """,
            (username,),
        ).fetchone()

    if not row:
        return False, None, None

    if not verify_password(password, row["password_hash"]):
        return False, None, None

    display_name = row["display_name"] or row["username"]
    return True, int(row["id"]), str(display_name)


def get_current_user_id() -> int | None:
    return st.session_state.get("user_id")


def get_current_username() -> str | None:
    return st.session_state.get("display_name")


def get_user_subscription_info(user_id: int) -> tuple[bool, int]:
    with get_auth_connection() as conn:
        row = conn.execute(
            """
            SELECT is_pro, description_search_count
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()

    if not row:
        return False, 0

    return bool(row["is_pro"]), int(row["description_search_count"] or 0)


def increment_description_search_count(user_id: int) -> None:
    with get_auth_connection() as conn:
        conn.execute(
            """
            UPDATE users
            SET description_search_count = COALESCE(description_search_count, 0) + 1
            WHERE id = ?
            """,
            (user_id,),
        )
        conn.commit()


def user_is_admin(user_id: int) -> bool:
    with get_auth_connection() as conn:
        row = conn.execute(
            """
            SELECT is_admin
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()

    return bool(row and row["is_admin"])


def get_all_users() -> list[sqlite3.Row]:
    with get_auth_connection() as conn:
        return conn.execute(
            """
            SELECT
                id,
                username,
                display_name,
                is_pro,
                is_admin,
                description_search_count,
                created_at
            FROM users
            ORDER BY id DESC
            """
        ).fetchall()


def set_user_pro(user_id: int, is_pro: bool) -> None:
    with get_auth_connection() as conn:
        conn.execute(
            """
            UPDATE users
            SET is_pro = ?
            WHERE id = ?
            """,
            (1 if is_pro else 0, user_id),
        )
        conn.commit()


def set_user_admin(user_id: int, is_admin: bool) -> None:
    with get_auth_connection() as conn:
        conn.execute(
            """
            UPDATE users
            SET is_admin = ?
            WHERE id = ?
            """,
            (1 if is_admin else 0, user_id),
        )
        conn.commit()


def reset_description_search_count(user_id: int) -> None:
    with get_auth_connection() as conn:
        conn.execute(
            """
            UPDATE users
            SET description_search_count = 0
            WHERE id = ?
            """,
            (user_id,),
        )
        conn.commit()


def login_user(user_id: int, username: str, display_name: str) -> None:
    st.session_state["user_id"] = user_id
    st.session_state["username"] = username
    st.session_state["display_name"] = display_name

    token = create_auth_session(user_id)
    cookies.set(AUTH_COOKIE_NAME, token)


def logout_user() -> None:
    token = cookies.get(AUTH_COOKIE_NAME)

    if token:
        delete_auth_session(token)

    cookies.remove(AUTH_COOKIE_NAME)

    st.session_state.pop("user_id", None)
    st.session_state.pop("username", None)
    st.session_state.pop("display_name", None)


def restore_auth_from_cookie() -> None:
    if st.session_state.get("user_id") is not None:
        return

    token = cookies.get(AUTH_COOKIE_NAME)

    if not token:
        return

    with get_auth_connection() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.display_name
            FROM auth_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (hash_token(token),),
        ).fetchone()

    if not row:
        cookies.remove(AUTH_COOKIE_NAME)
        return

    st.session_state["user_id"] = int(row["id"])
    st.session_state["username"] = str(row["username"])
    st.session_state["display_name"] = str(row["display_name"] or row["username"])


def show_auth_screen() -> None:
    st.title("🎬 Films AI")
    st.caption("Вход или регистрация")

    tab_login, tab_register = st.tabs(["Вход", "Регистрация"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Логин", key="login_username")
            password = st.text_input("Пароль", type="password", key="login_password")
            submitted = st.form_submit_button("Войти")

            if submitted:
                if not username.strip() or not password:
                    st.error("Заполни логин и пароль.")
                else:
                    ok, user_id, display_name = authenticate_user(username, password)

                    if ok and user_id is not None and display_name is not None:
                        login_user(user_id, normalize_username(username), display_name)
                        st.success("Вход выполнен.")
                        st.rerun()
                    else:
                        st.error("Неверный логин или пароль.")

    with tab_register:
        st.caption("Логин: 3–20 символов, буквы, цифры, точка и подчёркивание.")
        st.caption("Пароль: минимум 8 символов, хотя бы 1 буква и 1 цифра.")

        with st.form("register_form"):
            username = st.text_input("Логин", key="register_username")
            display_name = st.text_input("Отображаемое имя", key="register_display_name")
            password = st.text_input("Пароль", type="password", key="register_password")
            password_repeat = st.text_input(
                "Повтори пароль",
                type="password",
                key="register_password_repeat",
            )
            submitted = st.form_submit_button("Зарегистрироваться")

            if submitted:
                if not username.strip() or not display_name.strip() or not password or not password_repeat:
                    st.error("Заполни все поля.")
                elif password != password_repeat:
                    st.error("Пароли не совпадают.")
                else:
                    ok, message, user_id = create_user(username, display_name, password)

                    if ok and user_id is not None:
                        login_user(user_id, normalize_username(username), display_name.strip())
                        st.success("Аккаунт создан. Выполняю вход...")
                        st.rerun()
                    else:
                        st.error(message)


# =========================
# MODEL
# =========================
@st.cache_resource
def load_engine() -> RecommenderEngine:
    engine = RecommenderEngine()
    model_path = Path(settings.model_path)

    if model_path.exists():
        engine.load_model(str(model_path))
    else:
        built_engine, _ = build_engine_from_movielens(
            ratings_path=settings.ratings_path,
            movies_path=settings.movies_path,
            min_rating_count=settings.min_rating_count,
        )
        built_engine.save_model(str(model_path))

        engine.item_similarity_df = built_engine.item_similarity_df
        engine.user_movie_matrix = built_engine.user_movie_matrix
        engine.movie_titles = built_engine.movie_titles

    return engine


engine = load_engine()


@st.cache_data
def get_titles() -> List[str]:
    mt = engine.movie_titles

    if hasattr(mt, "values"):
        return list(mt.values)

    return list(mt)


ALL_TITLES = get_titles()


def get_movie_matches(query: str, limit: int = 10) -> List[str]:
    if not query or not query.strip():
        return []

    q = query.lower().strip()

    starts = [t for t in ALL_TITLES if t.lower().startswith(q)]
    contains = [t for t in ALL_TITLES if q in t.lower() and t not in starts]

    return (starts + contains)[:limit]


def search_movies(query: str) -> List[str]:
    if not query:
        return []

    active_box = st.session_state.get("active_search_box")

    if active_box == "similar":
        st.session_state["similar_live_query"] = query
    elif active_box == "rate":
        st.session_state["rate_live_query"] = query

    return get_movie_matches(query, limit=10)


def persistent_movie_search(
        label: str,
        key: str,
        placeholder: str,
        limit: int = 10,
) -> tuple[str | None, str]:
    """
    Поиск, который не очищает введённый текст при клике вне поля.
    Ввод хранится в st.session_state, поэтому буфер не пропадает.
    """
    query_key = f"{key}_query"
    select_key = f"{key}_select"

    query = st.text_input(
        label,
        placeholder=placeholder,
        key=query_key,
    )

    matches = get_movie_matches(query, limit=limit) if query.strip() else []

    selected_movie = None

    if matches:
        selected_movie = st.selectbox(
            "Выбери фильм из найденных",
            options=[""] + matches,
            key=select_key,
            label_visibility="collapsed",
        )

        if selected_movie == "":
            selected_movie = None

    return selected_movie, query


# =========================
# GROQ AI SEARCH
# =========================
@st.cache_data(show_spinner=False)
def ai_movie_search(description: str, limit: int = 8) -> list[str]:
    if not description or not description.strip():
        return []

    if not groq_client:
        st.error("GROQ_API_KEY не найден.")
        return []

    prompt = f"""
Ты помощник по поиску фильмов.

Пользователь описывает фильм, сцену, сюжет, жанр или настроение.
Подбери до {limit} наиболее подходящих фильмов.

Правила ответа:
1. Верни только JSON-массив строк.
2. Без markdown.
3. Без пояснений.
4. Названия фильмов пиши на английском.
5. Желательно добавляй год в формате "Movie Title (1999)".
6. Не выдумывай несуществующие фильмы.

Пример ответа:
["Groundhog Day (1993)", "Palm Springs (2020)"]

Описание пользователя:
{description}
"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "Ты эксперт по фильмам. Отвечай только валидным JSON-массивом строк.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0.4,
        )

        text = response.choices[0].message.content or ""
        text = text.strip()
        text = text.replace("```json", "").replace("```", "").strip()

        try:
            titles = json.loads(text)
        except json.JSONDecodeError:
            st.error("Groq вернул не JSON. Ответ модели:")
            st.code(text)
            return []

        if not isinstance(titles, list):
            st.error("Groq вернул не список.")
            st.code(text)
            return []

        result = []

        for title in titles:
            if not isinstance(title, str):
                continue

            title = title.strip()

            if title:
                result.append(title)

        seen = set()
        unique_result = []

        for title in result:
            key = title.lower()

            if key not in seen:
                seen.add(key)
                unique_result.append(title)

        return unique_result[:limit]

    except Exception as e:
        st.error("Ошибка Groq API:")
        st.exception(e)
        return []


# =========================
# TMDB
# Оптимизация:
# 1. Убран запрос external_ids для IMDb — он делал вторую сетевую загрузку на каждую карточку.
# 2. Добавлен ttl-кэш на сутки.
# 3. Добавлен параллельный прогрев постеров перед отрисовкой списка карточек.
# 4. Размер постеров уменьшен с w500 до w342.
# =========================
def normalize_title_for_search(title: str) -> tuple[str, Optional[int]]:
    year_match = re.search(r"\((\d{4})\)\s*$", title)
    year = int(year_match.group(1)) if year_match else None

    clean_title = re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip()

    if ", The" in clean_title:
        clean_title = clean_title.replace(", The", "")
        clean_title = f"The {clean_title}"
    elif ", A" in clean_title:
        clean_title = clean_title.replace(", A", "")
        clean_title = f"A {clean_title}"
    elif ", An" in clean_title:
        clean_title = clean_title.replace(", An", "")
        clean_title = f"An {clean_title}"

    return clean_title.strip(), year


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def tmdb_search_movie(title: str) -> Optional[dict]:
    if not TMDB_API_KEY:
        return None

    search_title, year = normalize_title_for_search(title)

    params = {
        "api_key": TMDB_API_KEY,
        "query": search_title,
        "language": "en-US",
        "include_adult": "false",
    }

    if year:
        params["year"] = year

    try:
        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params=params,
            timeout=4,
        )
        response.raise_for_status()
        data = response.json()
    except Exception:
        return None

    results = data.get("results", [])

    if not results:
        return None

    return results[0]


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def get_movie_media(title: str) -> tuple[Optional[str], Optional[str]]:
    """
    Возвращает постер и ссылку.

    Важно: IMDb-ссылка специально не грузится через external_ids,
    потому что это отдельный запрос для каждой карточки и он сильно тормозит список.
    """
    if not TMDB_API_KEY:
        return None, None

    movie = tmdb_search_movie(title)

    if not movie:
        return None, None

    poster_path = movie.get("poster_path")
    poster_url = f"{TMDB_IMAGE_BASE}{poster_path}" if poster_path else None

    movie_id = movie.get("id")
    movie_link = f"https://www.themoviedb.org/movie/{movie_id}" if movie_id else None

    return poster_url, movie_link


def preload_movie_media(titles: list[str], max_workers: int = 8) -> None:
    """
    Прогревает кэш постеров параллельно.
    Без этого Streamlit рисует карточки по очереди и каждая ждёт свой TMDB-запрос.
    """
    if not TMDB_API_KEY or not titles:
        return

    unique_titles = []
    seen = set()

    for title in titles:
        clean = str(title).strip()
        key = clean.lower()

        if clean and key not in seen:
            seen.add(key)
            unique_titles.append(clean)

    if not unique_titles:
        return

    workers = min(max_workers, len(unique_titles))

    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(get_movie_media, unique_titles))
    except Exception:
        # Не ломаем интерфейс, если прогрев не удался.
        pass


# =========================
# UI HELPERS
# =========================
def render_clickable_poster(poster_url: Optional[str], movie_link: Optional[str]) -> None:
    if poster_url and movie_link:
        st.markdown(
            f"""
            <a href="{movie_link}" target="_blank" class="movie-link movie-poster-link">
                <img src="{poster_url}" class="movie-poster" loading="lazy" />
            </a>
            """,
            unsafe_allow_html=True,
        )
    elif poster_url:
        st.markdown(
            f'<img src="{poster_url}" class="movie-poster" loading="lazy" />',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="poster-fallback">Постер не найден</div>',
            unsafe_allow_html=True,
        )


def show_movie_card(title: str, score: float | None = None, label: str = "Score") -> None:
    col1, col2 = st.columns([1, 3])
    poster_url, movie_link = get_movie_media(title)

    with col1:
        render_clickable_poster(poster_url, movie_link)

    with col2:
        if movie_link:
            st.markdown(
                f'<a href="{movie_link}" target="_blank" class="movie-link movie-title-link">{title}</a>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='movie-title'>{title}</div>",
                unsafe_allow_html=True,
            )

        if score is not None:
            st.markdown(
                f"<div class='movie-score'>{label}: <span>{score:.3f}</span></div>",
                unsafe_allow_html=True,
            )


def show_recs(series, label: str) -> None:
    if series.empty:
        st.info("Ничего не найдено")
        return

    titles = [str(movie) for movie in series.index]
    preload_movie_media(titles)

    for movie, score in series.items():
        show_movie_card(str(movie), float(score), label)
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


def make_safe_key(value: str) -> str:
    return hashlib.md5(value.encode("utf-8")).hexdigest()[:12]


def bump_ratings_version() -> None:
    """Помечает, что оценки изменились, чтобы рекомендации перечитали данные."""
    st.session_state["ratings_version"] = st.session_state.get("ratings_version", 0) + 1


def _find_ratings_table() -> tuple[str, str, str, str] | None:
    """Находит таблицу оценок и названия колонок в SQLite."""
    possible_tables = ["ratings", "user_ratings", "movie_ratings"]
    possible_user_columns = ["user_id", "userId"]
    possible_title_columns = ["title", "movie_title", "movie"]
    possible_rating_columns = ["rating", "score"]

    with sqlite3.connect(settings.db_path) as conn:
        conn.row_factory = sqlite3.Row
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        for table in possible_tables:
            if table not in tables:
                continue

            columns = {
                row["name"]
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }

            user_column = next((col for col in possible_user_columns if col in columns), None)
            title_column = next((col for col in possible_title_columns if col in columns), None)
            rating_column = next((col for col in possible_rating_columns if col in columns), None)

            if user_column and title_column and rating_column:
                return table, user_column, title_column, rating_column

    return None


def get_user_ratings_direct(user_id: int) -> dict[str, float]:
    """Читает самые свежие оценки напрямую из SQLite."""
    try:
        table_info = _find_ratings_table()

        if not table_info:
            return {}

        table, user_column, title_column, rating_column = table_info

        with sqlite3.connect(settings.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"""
                SELECT {title_column} AS title, {rating_column} AS rating
                FROM {table}
                WHERE {user_column} = ?
                """,
                (user_id,),
            ).fetchall()

        ratings: dict[str, float] = {}

        for row in rows:
            title = str(row["title"]).strip()

            if not title:
                continue

            try:
                ratings[title] = float(row["rating"])
            except (TypeError, ValueError):
                continue

        return ratings

    except Exception as e:
        st.error(f"Ошибка чтения оценок из базы: {e}")
        return {}


def delete_user_rating_direct(user_id: int, title: str) -> bool:
    """Удаляет оценку напрямую из SQLite как fallback."""
    title = str(title).strip()

    if not title:
        return False

    try:
        table_info = _find_ratings_table()

        if not table_info:
            return False

        table, user_column, title_column, _rating_column = table_info

        with sqlite3.connect(settings.db_path) as conn:
            cursor = conn.execute(
                f"""
                DELETE FROM {table}
                WHERE {user_column} = ?
                AND {title_column} = ?
                """,
                (user_id, title),
            )
            conn.commit()

        return cursor.rowcount > 0

    except Exception as e:
        st.error(f"Ошибка удаления из базы: {e}")
        return False


def upsert_user_rating(title: str, rating: float) -> None:
    storage.upsert_rating(current_user_id, str(title), float(rating))
    bump_ratings_version()


def show_live_movie_cards(
        query: str,
        limit: int = 6,
        enable_rate_buttons: bool = True,
) -> None:
    if not query or not query.strip():
        st.info("Начни вводить название фильма.")
        return

    matches = get_movie_matches(query, limit=limit)

    if not matches:
        st.info("Ничего не найдено.")
        return

    preload_movie_media([str(movie) for movie in matches])

    st.markdown("### Найденные фильмы")

    for movie in matches:
        movie = str(movie)
        movie_key = make_safe_key(movie)

        col1, col2 = st.columns([1, 3])
        poster_url, movie_link = get_movie_media(movie)

        with col1:
            render_clickable_poster(poster_url, movie_link)

        with col2:
            if movie_link:
                st.markdown(
                    f'<a href="{movie_link}" target="_blank" class="movie-link movie-title-link">{movie}</a>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='movie-title'>{movie}</div>",
                    unsafe_allow_html=True,
                )

            if enable_rate_buttons:
                if st.button("⭐ Оценить", key=f"open_quick_rate_{movie_key}"):
                    st.session_state["quick_rate_movie"] = movie

                if st.session_state.get("quick_rate_movie") == movie:
                    quick_rating = st.slider(
                        "Оценка",
                        0.0,
                        5.0,
                        4.0,
                        0.5,
                        key=f"quick_rating_slider_{movie_key}",
                    )

                    col_save, col_cancel = st.columns(2)

                    with col_save:
                        if st.button(
                                "Сохранить оценку",
                                key=f"save_quick_rating_{movie_key}",
                        ):
                            storage.upsert_rating(
                                current_user_id,
                                movie,
                                quick_rating,
                            )
                            bump_ratings_version()
                            st.success(f"Оценка для {movie} сохранена")
                            st.session_state.pop("quick_rate_movie", None)
                            st.rerun()

                    with col_cancel:
                        if st.button(
                                "Отмена",
                                key=f"cancel_quick_rating_{movie_key}",
                        ):
                            st.session_state.pop("quick_rate_movie", None)
                            st.rerun()

        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


def show_selected_movie_block(title: str) -> None:
    preload_movie_media([title])
    poster, movie_link = get_movie_media(title)

    selected_col1, selected_col2 = st.columns([1, 4])

    with selected_col1:
        render_clickable_poster(poster, movie_link)

    with selected_col2:
        st.markdown("<div class='selected-spacer'></div>", unsafe_allow_html=True)

        if movie_link:
            st.markdown(
                f"""
                <div class="selected-movie-box">
                    Выбран:
                    <a href="{movie_link}" target="_blank" class="movie-link selected-movie-link">
                        {title}
                    </a>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='selected-movie-box'>Выбран: {title}</div>",
                unsafe_allow_html=True,
            )


# =========================
# ADMIN PAGE
# =========================
def show_admin_page(current_user_id: int) -> None:
    if not user_is_admin(current_user_id):
        st.error("Нет доступа.")
        st.stop()

    st.title("🛠 Админ-панель Films AI")
    st.caption("Управление пользователями, PRO-подписками и лимитами AI-поиска.")

    users = get_all_users()

    if not users:
        st.info("Пользователей пока нет.")
        return

    search_query = st.text_input(
        "Поиск пользователя",
        placeholder="Логин или имя...",
        key="admin_user_search",
    ).strip().lower()

    if search_query:
        users = [
            user
            for user in users
            if search_query in str(user["username"]).lower()
               or search_query in str(user["display_name"] or "").lower()
        ]

    st.markdown(f"### Пользователи: {len(users)}")

    for user in users:
        user_id = int(user["id"])
        username = str(user["username"])
        display_name = str(user["display_name"] or username)
        is_pro = bool(user["is_pro"])
        is_admin = bool(user["is_admin"])
        count = int(user["description_search_count"] or 0)
        created_at = str(user["created_at"])

        with st.container():
            st.markdown(
                f"""
                ### 👤 {display_name}

                **Логин:** `{username}`  
                **ID:** `{user_id}`  
                **Статус:** {"⭐ Films AI PRO" if is_pro else "🔒 Free"}  
                **Админ:** {"Да" if is_admin else "Нет"}  
                **AI-поисков использовано:** `{count}`  
                **Создан:** `{created_at}`
                """
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                if is_pro:
                    if st.button("Забрать PRO", key=f"remove_pro_{user_id}"):
                        set_user_pro(user_id, False)
                        st.success(f"PRO отключён для {username}")
                        st.rerun()
                else:
                    if st.button("Выдать PRO", key=f"give_pro_{user_id}"):
                        set_user_pro(user_id, True)
                        st.success(f"PRO выдан для {username}")
                        st.rerun()

            with col2:
                if st.button("Сбросить лимит", key=f"reset_limit_{user_id}"):
                    reset_description_search_count(user_id)
                    st.success(f"Лимит сброшен для {username}")
                    st.rerun()

            with col3:
                if user_id == current_user_id:
                    st.button(
                        "Текущий админ",
                        key=f"current_admin_{user_id}",
                        disabled=True,
                    )
                elif is_admin:
                    if st.button("Забрать админку", key=f"remove_admin_{user_id}"):
                        set_user_admin(user_id, False)
                        st.success(f"Админка отключена для {username}")
                        st.rerun()
                else:
                    if st.button("Выдать админку", key=f"give_admin_{user_id}"):
                        set_user_admin(user_id, True)
                        st.success(f"Админка выдана для {username}")
                        st.rerun()

            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


# =========================
# APP START
# =========================
init_auth_db()

all_cookies = cookies.getAll()

if all_cookies is None:
    st.info("Загружаю сессию...")
    st.stop()

restore_auth_from_cookie()

if get_current_user_id() is None:
    show_auth_screen()
    st.stop()

current_user_id = get_current_user_id()
current_username = get_current_username()

# Подписки временно отключены
# is_pro_user, description_search_count = get_user_subscription_info(current_user_id)
# free_description_searches_left = max(0, 1 - description_search_count)

# Все пользователи теперь имеют полный доступ
is_pro_user = True
description_search_count = 0
free_description_searches_left = 999999

query_params = st.query_params
is_admin_page = query_params.get("page") == "admin"

if is_admin_page:
    show_admin_page(current_user_id)
    st.stop()

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-logo">
            🎬 Films AI
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)

    selected_page = st.radio(
        "Навигация",
        ["🔍 Поиск", "🧠 По описанию", "⭐ Оценки", "🎯 Рекомендации"],
        label_visibility="collapsed",
    )

    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="sidebar-user">
            👤 {current_username}
        </div>


        """,
        unsafe_allow_html=True,
    )

    if user_is_admin(current_user_id):
        st.link_button(
            "🛠 Открыть админку",
            "?page=admin",
            use_container_width=True,
        )

    if st.button(
            "🚪 Выйти",
            key="logout_button",
            use_container_width=True,
    ):
        logout_user()
        st.rerun()

# =========================
# MAIN CONTENT
# =========================
if not TMDB_API_KEY:
    st.warning("TMDB_API_KEY не найден. Постеры временно отключены.")

if not GROQ_API_KEY:
    st.warning("GROQ_API_KEY не найден. Поиск по описанию временно отключён.")

if selected_page == "🔍 Поиск":
    st.subheader("Поиск фильма")

    st.session_state["active_search_box"] = "similar"

    selected_movie = st_searchbox(
        search_function=search_movies,
        placeholder="Начни вводить название фильма...",
        key="similar_box",
        default_searchterm=st.session_state.get("similar_live_query", ""),
        default_options=(
            get_movie_matches(
                st.session_state.get("similar_live_query", ""),
                limit=10,
            )
            if st.session_state.get("similar_live_query", "").strip()
            else None
        ),
        clear_on_submit=False,
        edit_after_submit="option",
    )

    live_query = st.session_state.get("similar_live_query", "")

    if selected_movie:
        show_selected_movie_block(selected_movie)
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

        recs = engine.get_similar_movies(selected_movie, n_recommendations=7)
        show_recs(recs, "Похожесть")
    else:
        show_live_movie_cards(live_query, limit=6)


elif selected_page == "🧠 По описанию":
    st.subheader("Поиск фильма по описанию")

    # Система подписок временно отключена

    is_description_locked = False

    description = st.text_area(
        "Опиши фильм",
        placeholder="Например: фильм, где парень застрял во времени и проживает один день снова и снова...",
        height=140,
        key="description_search_input",
        disabled=is_description_locked,
    )

    if st.button(
            "Найти фильмы",
            key="description_search_button",
            use_container_width=True,
            disabled=is_description_locked,
    ):
        if not description.strip():
            st.warning("Напиши описание фильма.")
        elif not GROQ_API_KEY:
            st.error("GROQ_API_KEY не найден. Добавь ключ в переменные окружения.")
        else:
            with st.spinner("Подбираю фильмы..."):
                titles = ai_movie_search(description, limit=8)

            if not titles:
                st.info("Ничего не найдено.")
            else:
                # Подписки отключены
                # increment_description_search_count(current_user_id)

                preload_movie_media([str(title) for title in titles])

                st.markdown("### Подходящие варианты")

                for title in titles:
                    show_movie_card(str(title))
                    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

                # Подписки отключены
# st.warning("Ты использовал бесплатный AI-поиск. Дальше нужен Films AI PRO.")

# Блок подписки отключён

elif selected_page == "⭐ Оценки":
    st.subheader("Мои оценки")

    # Всегда читаем свежие оценки после изменений.
    _ratings_version = st.session_state.get("ratings_version", 0)
    items = storage.top_user_movies(current_user_id, limit=50)

    if not items:
        st.info("Нет оценок")
    else:
        preload_movie_media([title for title, _ in items])

        for title, r in items:
            title = str(title)
            movie_key = make_safe_key(title)

            col1, col2 = st.columns([1, 3])
            poster_url, movie_link = get_movie_media(title)

            with col1:
                render_clickable_poster(poster_url, movie_link)

            with col2:
                if movie_link:
                    st.markdown(
                        f'<a href="{movie_link}" target="_blank" class="movie-link movie-title-link">{title}</a>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"<div class='movie-title'>{title}</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f"<div class='movie-score'>Оценка: <span>{float(r):.1f}</span></div>",
                    unsafe_allow_html=True,
                )

                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

                action_col1, action_col2 = st.columns(2)

                with action_col1:
                    if st.button("✏️ Изменить", key=f"edit_saved_rating_{movie_key}"):
                        st.session_state["editing_rating_movie"] = title

                with action_col2:
                    if st.button("🗑 Удалить", key=f"delete_saved_rating_{movie_key}"):
                        title_to_delete = title.strip()
                        matched_title = engine.find_title(title_to_delete) or title_to_delete

                        deleted = storage.delete_rating(current_user_id, title_to_delete)

                        if not deleted and matched_title != title_to_delete:
                            deleted = storage.delete_rating(current_user_id, matched_title)

                        if not deleted:
                            deleted = delete_user_rating_direct(current_user_id, title_to_delete)

                        if not deleted and matched_title != title_to_delete:
                            deleted = delete_user_rating_direct(current_user_id, matched_title)

                        if deleted:
                            bump_ratings_version()
                            st.success(f"Оценка для {title} удалена")
                            st.rerun()
                        else:
                            st.error(f"Не удалось удалить оценку: {title_to_delete}")

                if st.session_state.get("editing_rating_movie") == title:
                    new_rating = st.slider(
                        "Новая оценка",
                        0.0,
                        5.0,
                        float(r),
                        0.5,
                        key=f"edit_rating_slider_{movie_key}",
                    )

                    edit_col1, edit_col2 = st.columns(2)

                    with edit_col1:
                        if st.button("Сохранить", key=f"save_edited_rating_{movie_key}"):
                            storage.upsert_rating(current_user_id, title, new_rating)
                            bump_ratings_version()
                            st.session_state.pop("editing_rating_movie", None)
                            st.success(f"Оценка для {title} обновлена")
                            st.rerun()

                    with edit_col2:
                        if st.button("Отмена", key=f"cancel_edited_rating_{movie_key}"):
                            st.session_state.pop("editing_rating_movie", None)
                            st.rerun()

            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)


elif selected_page == "🎯 Рекомендации":
    st.subheader("Персональные рекомендации")

    # ratings_version заставляет этот блок перечитывать свежие оценки
    # после удаления/изменения/добавления оценки.
    _ratings_version = st.session_state.get("ratings_version", 0)
    user_ratings = get_user_ratings_direct(current_user_id)

    if not user_ratings:
        user_ratings = storage.get_user_ratings(current_user_id)

    if len(user_ratings) < 2:
        st.warning("Нужно минимум 2 оценки")
    else:
        recs = engine.get_user_recommendations(user_ratings, n_rec=10)
        show_recs(recs, "Score")
