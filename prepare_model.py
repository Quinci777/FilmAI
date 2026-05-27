from __future__ import annotations

from config import get_settings
from recommender import build_engine_from_movielens


def main() -> None:
    settings = get_settings()
    engine, stats = build_engine_from_movielens(
        ratings_path=settings.ratings_path,
        movies_path=settings.movies_path,
        min_rating_count=settings.min_rating_count,
    )
    engine.save_model(settings.model_path)
    print(
        f"Model saved to {settings.model_path}. "
        f"Users: {stats.users_count}, movies: {stats.movies_count}, ratings: {stats.ratings_count}"
    )


if __name__ == "__main__":
    main()
