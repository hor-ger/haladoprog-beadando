from pathlib import Path
import time
import pandas as pd
import requests

API_KEY = "1d60800f171cee9ca38c5e7b4a941d3b"
BASE_URL = "https://api.themoviedb.org/3"


OUTPUT_FILE = Path(r"C:\git\haladoprog-beadando\tmdb_movies.csv")


def fetch_genre_map(api_key: str, language: str = "en-US") -> dict[int, str]:
    url = f"{BASE_URL}/genre/movie/list"
    params = {"api_key": api_key, "language": language}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    genres = resp.json().get("genres", [])
    return {g["id"]: g["name"] for g in genres}


def fetch_movies(api_key: str, pages: int = 50, language: str = "en-US") -> pd.DataFrame:
    genre_map = fetch_genre_map(api_key, language=language)
    rows: list[dict] = []

    for page in range(1, pages + 1):
        url = f"{BASE_URL}/discover/movie"
        params = {
            "api_key": api_key,
            "language": language,
            "sort_by": "vote_average.desc",
            "vote_count.gte": 100,
            "page": page,
        }
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        for m in data.get("results", []):
            g_ids = m.get("genre_ids", [])
            genre_names = [genre_map[gid] for gid in g_ids if gid in genre_map]
            rows.append({
                "id": m.get("id"),
                "title": m.get("title"),
                "genres": "|".join(genre_names),
                "vote_average": m.get("vote_average"),
                "vote_count": m.get("vote_count"),
                "popularity": m.get("popularity"),
                "release_date": m.get("release_date"),
            })

        if page >= data.get("total_pages", 1):
            break

        time.sleep(0.15)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df_movies = fetch_movies(API_KEY, pages=50, language="en-US")
    print(f"Lekért filmek száma: {len(df_movies)}")
    print(df_movies.head(10).to_string(index=False))

    # Létrehozza a mappát, ha még nem létezik
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_movies.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Mentve: {OUTPUT_FILE.resolve()}")