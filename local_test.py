from config import get_settings
from recommender import RecommenderEngine
from storage import SQLiteStorage

settings = get_settings()
engine = RecommenderEngine()
storage = SQLiteStorage(settings.db_path)

engine.load_model(settings.model_path)

print("Модель загружена")

title = engine.find_title("Matrix")
print("Найден фильм:", title)

if title:
    recs = engine.get_similar_movies(title, n_recommendations=5)
    print("\nПохожие фильмы:")
    for i, (movie, score) in enumerate(recs.items(), start=1):
        print(f"{i}. {movie} — {score:.3f}")

user_id = 123456
storage.upsert_rating(user_id, "Toy Story (1995)", 5.0)
storage.upsert_rating(user_id, "Batman Forever (1995)", 2.0)

ratings = storage.get_user_ratings(user_id)
print("\nОценки пользователя:")
print(ratings)

recs = engine.get_user_recommendations(ratings, n_rec=5)
print("\nПерсональные рекомендации:")
for i, (movie, score) in enumerate(recs.items(), start=1):
    print(f"{i}. {movie} — {score:.3f}")