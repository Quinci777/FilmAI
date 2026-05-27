from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    model_path: str
    db_path: str
    ratings_path: str
    movies_path: str
    min_rating_count: int


def get_settings() -> Settings:

    return Settings(
        model_path=os.getenv("MODEL_PATH", "models/movie_model.joblib"),
        db_path=os.getenv("DB_PATH", "bot.db"),
        ratings_path=os.getenv("RATINGS_PATH", "data/ratings.dat"),
        movies_path=os.getenv("MOVIES_PATH", "data/movies.dat"),
        min_rating_count=int(os.getenv("MIN_RATING_COUNT", "100")),
    )
