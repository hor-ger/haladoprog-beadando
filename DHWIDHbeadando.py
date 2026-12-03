from pathlib import Path
import pandas as pd
from flask import Flask, render_template_string

app = Flask(__name__)

CSV_PATH = Path(r"C:\git\haladoprog-beadando\tmdb_movies.csv")


def load_available_genres(csv_path: Path) -> list[str]:
    """Kigyűjti az összes egyedi műfajt a CSV-ből ABC-sorrendben."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    unique_genres = set()
    for raw in df["genres"].dropna():
        for g in str(raw).split("|"):
            name = g.strip()
            if name:
                unique_genres.add(name)
    return sorted(unique_genres)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="hu">
<head>
    <meta charset="UTF-8">
    <title>Filmajánló – Műfajválasztó</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background-color: #181a1b;
            color: #e8e6e3;
            max-width: 820px;
            margin: 40px auto;
            padding: 0 20px;
        }
        .container {
            display: flex;
            gap: 32px;
            align-items: flex-start;
            background: #222526;
            padding: 24px;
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
        button:disabled {
            background: #444;
            border-color: #444;
            cursor: not-allowed;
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
            color: #aaa;
            margin-top: 8px;
        }
    </style>
</head>
<body>
    <h2>Filmajánló rendszer – Preferenciák</h2>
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
            <button id="clearBtn" type="button" style="background:#555; border-color:#555;">Összes törlése</button>
        </div>

        <div class="right">
            <strong>Eddig kiválasztott műfajok:</strong>
            <div id="selectedList" style="margin-top: 10px;">
                <span class="info">Még nem választottál műfajt.</span>
            </div>
        </div>
    </div>

    <script>
        const MAX_GENRES = 5;
        const selectedGenres = [];

        const selectEl = document.getElementById("genreSelect");
        const listEl = document.getElementById("selectedList");
        const statusEl = document.getElementById("statusText");
        const clearBtn = document.getElementById("clearBtn");

        function renderSelected() {
            statusEl.textContent = `${selectedGenres.length} / ${MAX_GENRES} műfaj kiválasztva`;
            selectEl.disabled = selectedGenres.length >= MAX_GENRES;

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
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    genres = load_available_genres(CSV_PATH)
    return render_template_string(HTML_TEMPLATE, genres=genres)


if __name__ == "__main__":
    app.run(debug=True)