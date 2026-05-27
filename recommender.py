from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import joblib
import pandas as pd
from rapidfuzz import fuzz, process, utils
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class BuildStats:
    users_count: int
    movies_count: int
    ratings_count: int


class RecommenderEngine:
    def __init__(self) -> None:
        self.item_similarity_df: Optional[pd.DataFrame] = None
        self.user_movie_matrix: Optional[pd.DataFrame] = None
        self.movie_titles: List[str] = []
        self.content_sim_df: Optional[pd.DataFrame] = None

    def is_ready(self) -> bool:
        return (
                self.item_similarity_df is not None
                and self.user_movie_matrix is not None
                and len(self.movie_titles) > 0
        )

    def fit(self, ratings_df: pd.DataFrame, movies_df: Optional[pd.DataFrame] = None) -> None:
        required_columns = {"userId", "title", "rating"}
        missing = required_columns - set(ratings_df.columns)
        if missing:
            raise ValueError(f"ratings_df missing columns: {sorted(missing)}")

        prepared = ratings_df[["userId", "title", "rating"]].copy()
        prepared["title"] = prepared["title"].astype(str).str.strip()
        prepared["rating"] = pd.to_numeric(prepared["rating"], errors="coerce")
        prepared = prepared.dropna(subset=["userId", "title", "rating"])

        if prepared.empty:
            raise ValueError("ratings_df is empty after cleaning")

        # Строим матрицуuser-movie для коллаборативной фильтрации
        self.user_movie_matrix = (
            prepared.pivot_table(
                index="userId",
                columns="title",
                values="rating",
                aggfunc="mean",
            )
            .fillna(0.0)
            .astype(float)
        )
        self.movie_titles = self.user_movie_matrix.columns.tolist()

        # 1. Считаем чистую коллаборативную похожесть (по оценкам)
        print("Calculating collaborative similarity matrix...")
        sim_matrix = cosine_similarity(self.user_movie_matrix.T)
        rating_sim_df = pd.DataFrame(
            sim_matrix,
            index=self.movie_titles,
            columns=self.movie_titles,
        )

        # 2. Если передана таблица с фильмами, считаем контентную похожесть (по жанрам)
        if movies_df is not None:
            print("Processing movie genres for Content-Based component...")
            movies_cleaned = movies_df.copy()
            movies_cleaned["title"] = movies_cleaned["title"].astype(str).str.strip()
            # Убираем дубликаты, чтобы мерж прошел корректно
            movies_cleaned = movies_cleaned.drop_duplicates(subset=["title"])

            # Создаем базовый датафрейм из названий, которые реально есть в нашей матрице
            content_df = pd.DataFrame({"title": self.movie_titles})
            content_df = content_df.merge(movies_cleaned[["title", "genres"]], on="title", how="left").fillna("")

            # Превращаем "Action|Sci-Fi" в "Action Sci-Fi", чтобы TF-IDF прочитал это как отдельные слова
            content_df["genres_cleaned"] = content_df["genres"].str.replace("|", " ", regex=False)

            # Векторизуем жанры
            tfidf = TfidfVectorizer(stop_words="english")
            tfidf_matrix = tfidf.fit_transform(content_df["genres_cleaned"])

            # Считаем косинусное сходство между жанрами
            content_sim = cosine_similarity(tfidf_matrix)
            self.content_sim_df = pd.DataFrame(
                content_sim,
                index=self.movie_titles,
                columns=self.movie_titles,
            )

            # 3. Гибридизация: Смешиваем матрицы 70/30
            print("Blending matrices: 70% Ratings + 30% Genres")
            self.item_similarity_df = (rating_sim_df * 0.7) + (self.content_sim_df * 0.3)
        else:
            # Фолбэк на случай, если movies_df не передали
            print("Warning: No movies_df provided. Using 100% collaborative filtering.")
            self.item_similarity_df = rating_sim_df

    def _calculate_similarity(self) -> None:
        if self.user_movie_matrix is None or self.user_movie_matrix.empty:
            raise ValueError("Cannot calculate similarity: user_movie_matrix is empty")

        sim_matrix = cosine_similarity(self.user_movie_matrix.T)
        self.item_similarity_df = pd.DataFrame(
            sim_matrix,
            index=self.user_movie_matrix.columns,
            columns=self.user_movie_matrix.columns,
        )

    def _ensure_ready(self) -> None:
        if not self.is_ready():
            raise ValueError("Model is not ready. Fit or load the model first")

    def _normalize_query(self, query: str) -> str:
        return str(query).strip()

    def update_model(self, ratings_list: Iterable[Sequence]) -> None:
        """
        ratings_list example:
        [
            [1, "Toy Story (1995)", 5.0],
            [1, "Jumanji (1995)", 4.0],
            [2, "Toy Story (1995)", 4.5],
        ]
        """
        self._ensure_ready()

        new_data_df = pd.DataFrame(ratings_list, columns=["userId", "title", "rating"])
        if new_data_df.empty:
            return

        new_data_df["title"] = new_data_df["title"].astype(str).str.strip()
        new_data_df["rating"] = pd.to_numeric(new_data_df["rating"], errors="coerce")
        new_data_df = new_data_df.dropna(subset=["userId", "title", "rating"])

        if new_data_df.empty:
            return

        new_pivot = (
            new_data_df.pivot_table(
                index="userId",
                columns="title",
                values="rating",
                aggfunc="mean",
            )
            .fillna(0.0)
            .astype(float)
        )

        old_matrix = self.user_movie_matrix.copy()
        all_users = old_matrix.index.union(new_pivot.index)
        all_movies = old_matrix.columns.union(new_pivot.columns)

        old_matrix = old_matrix.reindex(index=all_users, columns=all_movies, fill_value=0.0)
        new_pivot = new_pivot.reindex(index=all_users, columns=all_movies, fill_value=0.0)

        updated_matrix = old_matrix.copy()

        non_zero_mask = new_pivot != 0
        updated_matrix = updated_matrix.mask(non_zero_mask, new_pivot)

        self.user_movie_matrix = updated_matrix.astype(float)
        self.movie_titles = self.user_movie_matrix.columns.tolist()
        print("Recalculating similarity after incremental update...")
        new_sim_matrix = cosine_similarity(self.user_movie_matrix.T)
        rating_sim_df = pd.DataFrame(
            new_sim_matrix, index=self.movie_titles, columns=self.movie_titles
        )

        if self.content_sim_df is not None:
            # Выравниваем контентную матрицу под новые размеры, если появились новые фильмы
            # (заполняем нулями сходство по жанрам для неизвестных ранее фильмов)
            aligned_content_sim = self.content_sim_df.reindex(
                index=self.movie_titles, columns=self.movie_titles, fill_value=0.0
            )
            self.item_similarity_df = (rating_sim_df * 0.7) + (aligned_content_sim * 0.3)
        else:
            self.item_similarity_df = rating_sim_df

        print("Incremental update of similarity matrix complete.")

    def save_model(self, path: str = "models/movie_model.joblib") -> None:
        self._ensure_ready()
        model_data = {
            "matrix": self.item_similarity_df,
            "source": self.user_movie_matrix,
            "titles": self.movie_titles,
            "content_sim": self.content_sim_df,  # Обязательно сохраняем контентную матрицу
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_data, path)

    def load_model(self, path: str = "models/movie_model.joblib") -> None:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Model file not found: {file_path}")

        data = joblib.load(file_path)
        self.item_similarity_df = data.get("matrix")
        self.user_movie_matrix = data.get("source")
        self.movie_titles = data.get("titles", [])
        self.content_sim_df = data.get("content_sim")  # Восстанавливаем контентную матрицу

        if not isinstance(self.movie_titles, list):
            self.movie_titles = list(self.movie_titles)

        self._ensure_ready()

    def find_title(self, query: str, score_cutoff: int = 65) -> Optional[str]:
        if not self.movie_titles:
            return None

        clean_query = self._normalize_query(query)
        if not clean_query:
            return None

        if clean_query in self.movie_titles:
            return clean_query

        match = process.extractOne(
            clean_query,
            self.movie_titles,
            processor=utils.default_process,
            scorer=fuzz.token_set_ratio,
            score_cutoff=score_cutoff,
        )
        return match[0] if match else None

    def matched_user_ratings(self, user_ratings: Dict[str, float]) -> Dict[str, float]:
        matched: Dict[str, float] = {}
        for movie, rating in user_ratings.items():
            clean_title = self.find_title(movie)
            if clean_title is None:
                continue

            try:
                numeric_rating = float(rating)
            except (TypeError, ValueError):
                continue

            matched[clean_title] = numeric_rating

        return matched

    def get_similar_movies(self, movie_title: str, n_recommendations: int = 5) -> pd.Series:
        self._ensure_ready()

        if n_recommendations <= 0:
            return pd.Series(dtype="float64")

        clean_title = self.find_title(movie_title) or self._normalize_query(movie_title)
        if clean_title not in self.item_similarity_df.columns:
            return pd.Series(dtype="float64")

        recs = self.item_similarity_df[clean_title].drop(labels=[clean_title], errors="ignore")
        return recs.sort_values(ascending=False).head(n_recommendations)

    def get_user_recommendations(
            self,
            user_ratings: Dict[str, float],
            n_rec: int = 5,
    ) -> pd.Series:
        self._ensure_ready()

        if n_rec <= 0:
            return pd.Series(dtype="float64")

        matched_ratings = self.matched_user_ratings(user_ratings)
        if not matched_ratings:
            return pd.Series(dtype="float64")

        sim_scores = pd.Series(dtype="float64")

        for movie, rating in matched_ratings.items():
            if movie not in self.item_similarity_df.columns:
                continue

            weight = float(rating) - 2.5
            if weight == 0:
                continue

            similar_movies = self.item_similarity_df[movie] * weight
            sim_scores = sim_scores.add(similar_movies, fill_value=0.0)

        if sim_scores.empty:
            return pd.Series(dtype="float64")

        sim_scores = sim_scores.drop(labels=list(matched_ratings.keys()), errors="ignore")
        sim_scores = sim_scores.sort_values(ascending=False)

        sim_scores = sim_scores[sim_scores > 0]
        return sim_scores.head(n_rec)


def build_engine_from_movielens(
        ratings_path: str = "data/ratings.dat",
        movies_path: str = "data/movies.dat",
        min_rating_count: int = 100,
) -> tuple[RecommenderEngine, BuildStats]:
    ratings_file = Path(ratings_path)
    movies_file = Path(movies_path)

    if not ratings_file.exists():
        raise FileNotFoundError(f"Ratings file not found: {ratings_file}")
    if not movies_file.exists():
        raise FileNotFoundError(f"Movies file not found: {movies_file}")

    ratings = pd.read_csv(
        ratings_file,
        sep="::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"],
    )
    movies = pd.read_csv(
        movies_file,
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["movieId", "title", "genres"],
    )

    df = pd.merge(ratings, movies, how="left", on="movieId")
    df["title"] = df["title"].astype(str).str.strip()

    movie_stats = df.groupby("title").agg({"rating": ["mean", "count"]})
    movie_stats.columns = ["avg_rating", "rating_counts"]

    popular_movies = movie_stats[movie_stats["rating_counts"] >= min_rating_count]

    filtered = df[df["title"].isin(popular_movies.index)][["userId", "title", "rating"]].copy()

    if filtered.empty:
        raise ValueError(
            "Filtered dataset is empty. Try lowering min_rating_count "
            f"(current value: {min_rating_count})"
        )

    engine = RecommenderEngine()
    engine.fit(filtered, movies_df=movies)

    stats = BuildStats(
        users_count=int(filtered["userId"].nunique()),
        movies_count=int(filtered["title"].nunique()),
        ratings_count=int(filtered.shape[0]),
    )
    return engine, stats
