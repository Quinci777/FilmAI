import sqlite3

DB_PATH = "bot.db"  # или путь из settings.db_path
USERNAME = "12w3"

conn = sqlite3.connect(DB_PATH)
conn.execute(
    "UPDATE users SET is_admin = 1 WHERE username = ?",
    (USERNAME,),
)
conn.commit()
conn.close()

print("Админка выдана")