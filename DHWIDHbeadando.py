from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

app = Flask(__name__)

CSV_PATH = Path(r"C:\git\haladoprog-beadando\tmdb_movies.csv")


def load_movies_df(csv_path: Path) -> pd.DataFrame:
    """Beolvassa és tisztítja a filmeket tartalmazó CSV fájlt."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["title"] = df["title"].fillna("Ismeretlen cím").astype(str)
    df["genres"] = df["genres"].fillna("").astype(str)
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce")
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0)
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0)
    df = df.dropna(subset=["vote_average"]).reset_index(drop=True)
    return df


def get_available_genres(df: pd.DataFrame) -> list[str]:
    """Kigyűjti az egyedi műfajokat ABC-sorrendben."""
    genres_set = set()
    for raw in df["genres"]:
        for g in raw.split("|"):
            name = g.strip()
            if name:
                genres_set.add(name)
    return sorted(genres_set)


def build_features(df: pd.DataFrame, selected_genres: list[str]) -> np.ndarray:
    """
    Jellemzőmátrix (X) előállítása NumPy tömbökkel:
    1. Súlyozott műfaj-egyezési pontszám (1. hely: 5, 2.: 4, 3.: 3, 4.: 2, 5.: 1)
    2. Hány kiválasztott műfaj található a filmben
    3. log1p(vote_count)
    4. popularity
    """
    top5 = [g.strip().lower() for g in selected_genres[:5] if g.strip()]
    weights = {genre: float(5 - idx) for idx, genre in enumerate(top5)}

    weighted_scores = []
    match_counts = []

    for raw in df["genres"]:
        movie_genres = {part.strip().lower() for part in raw.split("|") if part.strip()}
        w_score = sum(w for g, w in weights.items() if g in movie_genres)
        m_count = sum(1 for g in top5 if g in movie_genres)
        weighted_scores.append(w_score)
        match_counts.append(m_count)

    f_weighted = np.array(weighted_scores, dtype=float).reshape(-1, 1)
    f_matches = np.array(match_counts, dtype=float).reshape(-1, 1)
    f_log_votes = np.log1p(df["vote_count"].to_numpy(dtype=float)).reshape(-1, 1)
    f_pop = df["popularity"].to_numpy(dtype=float).reshape(-1, 1)

    return np.hstack([f_weighted, f_matches, f_log_votes, f_pop])


def run_linear_regression_top20(
    df: pd.DataFrame, selected_genres: list[str], top_n: int = 20
) -> tuple[list[dict], dict]:
    """
    Lineáris regresszió tanítása és predikciója, majd a kiválasztott műfajokra
    szűrt Top 20 film visszaadása.
    """
    clean_selected = [g.strip() for g in selected_genres[:5] if g.strip()]
    if not clean_selected:
        return [], {"mse": 0.0, "r2": 0.0, "candidates_count": 0}

    data = df.copy()
    X = build_features(data, clean_selected)
    y = data["vote_average"].to_numpy(dtype=float)

    # Kiértékelés train/test bontáson (ha elég sor van)
    if len(data) >= 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        eval_model = LinearRegression()
        eval_model.fit(X_train, y_train)
        y_pred_test = eval_model.predict(X_test)
        mse = float(mean_squared_error(y_test, y_pred_test))
        r2 = float(r2_score(y_test, y_pred_test))
    else:
        mse, r2 = 0.0, 0.0

    # Teljes adathalmazon betanított modell a rangsoroláshoz
    model = LinearRegression()
    model.fit(X, y)
    data["predicted_score"] = model.predict(X)

    # Szűrés: legalább az egyik kiválasztott műfaj szerepeljen a filmben
    selected_lower = {g.lower() for g in clean_selected}
    mask = data["genres"].apply(
        lambda s: any(part.strip().lower() in selected_lower for part in s.split("|"))
    )
    filtered = data[mask].copy()

    # Műfaj-egyezési arány + regressziós becslés alapú végső pontszám
    filtered["match_count"] = filtered["genres"].apply(
        lambda s: sum(1 for part in s.split("|") if part.strip().lower() in selected_lower)
    )
    filtered["rank_score"] = (
        0.75 * filtered["predicted_score"] + 0.25 * (filtered["match_count"] * 2.0)
    )

    top_df = filtered.sort_values(
        by=["rank_score", "vote_average"], ascending=[False, False]
    ).head(top_n)

    results = []
    for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
        results.append({
            "rank": rank,
            "title": row["title"],
            "genres": row["genres"].replace("|", ", "),
            "vote_average": round(float(row["vote_average"]), 2),
            "vote_count": int(row["vote_count"]),
            "predicted_score": round(float(row["predicted_score"]), 2),
            "rank_score": round(float(row["rank_score"]), 2),
        })

    metrics = {
        "mse": round(mse, 4),
        "r2": round(r2, 4),
        "candidates_count": int(len(filtered)),
    }
    return results, metrics


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="hu">
<head>
    <meta charset="UTF-8">
    <title>Filmajánló – Lineáris regresszió (Top 20)</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background-color: #181a1b;
            color: #e8e6e3;
            max-width: 980px;
            margin: 36px auto;
            padding: 0 20px;
        }
        .container {
            display: flex;
            gap: 28px;
            align-items: flex-start;
            background: #222526;
            padding: 22px;
            border-radius: 10px;
            border: 1px solid #333;
        }
        .left, .right {
            flex: 1;
        }
        select, button {
            padding: 10px 14px;
            font-size: 15px;
            border-radius: 6px;
            border: 1px solid #444;
            background: #2b2f31;
            color: #fff;
        }
        select {
            width: 100%;
            margin-top: 8px;
        }
        button {
            margin-top: 12px;
            cursor: pointer;
            background: #2e7d32;
            border-color: #2e7d32;
        }
        .btn-secondary {
            background: #454a4d;
            border-color: #454a4d;
            margin-left: 8px;
        }
        .tag {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: #2f3538;
            border: 1px solid #4a5256;
            padding: 6px 12px;
            border-radius: 20px;
            margin: 6px 6px 0 0;
            font-size: 14px;
        }
        .tag button {
            margin: 0;
            padding: 0 6px;
            background: transparent;
            border: none;
            color: #ff6b6b;
            font-weight: bold;
        }
        .info {
            font-size: 13px;
            color: #b0b3b8;
            margin-top: 8px;
        }
        .metrics {
            margin-top: 20px;
            background: #222526;
            padding: 14px 20px;
            border-radius: 8px;
            border: 1px solid #333;
            font-size: 14px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 18px;
            background: #222526;
            border-radius: 8px;
            overflow: hidden;
        }
        th, td {
            padding: 10px 12px;
            text-align: left;
            border-bottom: 1px solid #323638;
            font-size: 14px;
        }
        th {
            background: #2b2f31;
            color: #90caf9;
        }
        tr:hover {
            background: #282c2e;
        }
    </style>
</head>
<body>
    <h2>Filmajánló rendszer – Lineáris regresszió (Top 20)</h2>

    <form id="recommendForm" method="POST" action="/">
        <input type="hidden" name="selected_genres_json" id="selectedGenresInput" value='{{ initial_genres | tojson }}'>
        <div class="container">
            <div class="left">
                <label for="genreSelect"><strong>Válassz műfajt (max. 5 db):</strong></label>
                <select id="genreSelect">
                    <option value="">-- Válassz a listából --</option>
                    {% for genre in genres %}
                        <option value="{{ genre }}">{{ genre }}</option>
                    {% endfor %}
                </select>
                <div class="info" id="statusText">0 / 5 műfaj kiválasztva</div>
                <div>
                    <button type="submit" id="submitBtn">Top 20 ajánlás (Lineáris regresszió)</button>
                    <button type="button" id="clearBtn" class="btn-secondary">Összes törlése</button>
                </div>
            </div>

            <div class="right">
                <strong>Eddig kiválasztott műfajok:</strong>
                <div id="selectedList" style="margin-top: 10px;"></div>
            </div>
        </div>
    </form>

    {% if submitted %}
        <div class="metrics">
            <strong>Modell és szűrési adatok:</strong>
            Kiválasztott műfajok: <strong>{{ initial_genres | join(", ") if initial_genres else "nincs" }}</strong> |
            Talált jelölt filmek: <strong>{{ metrics.candidates_count }}</strong> |
            Teszt MSE: <strong>{{ metrics.mse }}</strong> |
            Teszt R²: <strong>{{ metrics.r2 }}</strong>
        </div>

        {% if recommendations %}
            <table>
                <thead>
                    <tr>
                        <th>#</th>
                        <th>Cím</th>
                        <th>Műfajok</th>
                        <th>Eredeti átlag</th>
                        <th>Szavazat</th>
                        <th>Regressziós becslés</th>
                        <th>Rangsorpont</th>
                    </tr>
                </thead>
                <tbody>
                    {% for item in recommendations %}
                        <tr>
                            <td>{{ item.rank }}</td>
                            <td><strong>{{ item.title }}</strong></td>
                            <td>{{ item.genres }}</td>
                            <td>{{ item.vote_average }}</td>
                            <td>{{ item.vote_count }}</td>
                            <td>{{ item.predicted_score }}</td>
                            <td><strong>{{ item.rank_score }}</strong></td>
                        </tr>
                    {% endfor %}
                </tbody>
            </table>
        {% else %}
            <p class="info">Válassz ki legalább egy műfajt a Top 20 ajánláshoz!</p>
        {% endif %}
    {% endif %}

    <script>
        importJson = {{ initial_genres | tojson }};
        const MAX_GENRES = 5;
        const selectedGenres = Array.isArray(importJson) ? [...importJson].slice(0, MAX_GENRES) : [];

        const selectEl = document.getElementById("genreSelect");
        const listEl = document.getElementById("selectedList");
        const statusEl = document.getElementById("statusText");
        const clearBtn = document.getElementById("clearBtn");
        const hiddenInput = document.getElementById("selectedGenresInput");

        function syncHidden() {
            hiddenInput.value = JSON.stringify(selectedGenres);
        }

        function renderSelected() {
            statusEl.textContent = `${selectedGenres.length} / ${MAX_GENRES} műfaj kiválasztva`;
            selectEl.disabled = selectedGenres.length >= MAX_GENRES;
            syncHidden();

            if (selectedGenres.length === 0) {
                listEl.innerHTML = '<span class="info">Még nem választottál műfajt.</span>';
                return;
            }

            listEl.innerHTML = "";
            selectedGenres.forEach((genre, index) => {
                const tag = document.createElement("span");
                tag.className = "tag";
                tag.innerHTML = `${index + 1}. ${genre} <button type="button" title="Eltávolítás">&times;</button>`;
                tag.querySelector("button").addEventListener("click", () => {
                    selectedGenres.splice(index, 1);
                    renderSelected();
                });
                listEl.appendChild(tag);
            });
        }

        selectEl.addEventListener("change", () => {
            const chosen = selectEl.value;
            if (!chosen) return;
            if (selectedGenres.length < MAX_GENRES && !selectedGenres.includes(chosen)) {
                selectedGenres.push(chosen);
                renderSelected();
            }
            selectEl.value = "";
        });

        clearBtn.addEventListener("click", () => {
            selectedGenres.length = 0;
            renderSelected();
        });

        renderSelected();
    </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    import json

    df = load_movies_df(CSV_PATH)
    genres = get_available_genres(df)

    initial_genres: list[str] = []
    recommendations: list[dict] = []
    metrics = {"mse": 0.0, "r2": 0.0, "candidates_count": 0}
    submitted = False

    if request.method == "POST":
        submitted = True
        raw_json = request.form.get("selected_genres_json", "[]")
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                initial_genres = [str(g).strip() for g in parsed[:5] if str(g).strip()]
        except json.JSONDecodeError:
            initial_genres = []

        recommendations, metrics = run_linear_regression_top20(df, initial_genres, top_n=20)

    return render_template_string(
        HTML_TEMPLATE,
        genres=genres,
        initial_genres=initial_genres,
        recommendations=recommendations,
        metrics=metrics,
        submitted=submitted,
    )


if __name__ == "__main__":
    app.run(debug=True)