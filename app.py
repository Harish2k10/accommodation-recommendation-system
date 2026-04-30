from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import pandas as pd
import joblib
import bcrypt
import os
import json

app = Flask(__name__)
app.secret_key = "accommodation_secret_2024"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USER_FILE = os.path.join(BASE_DIR, "users.csv")
DATA_FILE = os.path.join(BASE_DIR, "accommodation_dataset.csv")

# Load models
model = joblib.load(os.path.join(BASE_DIR, "price_model.pkl"))
le_city = joblib.load(os.path.join(BASE_DIR, "le_city.pkl"))
le_area = joblib.load(os.path.join(BASE_DIR, "le_area.pkl"))
le_type = joblib.load(os.path.join(BASE_DIR, "le_type.pkl"))
df = pd.read_csv(DATA_FILE)

if not os.path.exists(USER_FILE):
    pd.DataFrame(columns=["username", "password"]).to_csv(USER_FILE, index=False)


@app.route("/")
def index():
    return render_template("index.html", logged_in="user" in session, user=session.get("user", ""))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        if os.path.exists(USER_FILE):
            udf = pd.read_csv(USER_FILE)
            if username in udf["username"].values:
                stored_hash = udf[udf["username"] == username]["password"].values[0]
                if bcrypt.checkpw(password.encode(), stored_hash.encode()):
                    session["user"] = username
                    return redirect(url_for("index"))
                else:
                    error = "Wrong password!"
            else:
                error = "Username not found!"
        else:
            error = "No users registered yet."
    return render_template("login.html", error=error)


@app.route("/register", methods=["GET", "POST"])
def register():
    error = None
    success = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        if not username or not password:
            error = "All fields required."
        else:
            udf = pd.read_csv(USER_FILE) if os.path.exists(USER_FILE) else pd.DataFrame(columns=["username", "password"])
            if username in udf["username"].values:
                error = "Username already exists!"
            else:
                hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
                new_row = pd.DataFrame([[username, hashed]], columns=["username", "password"])
                udf = pd.concat([udf, new_row], ignore_index=True)
                udf.to_csv(USER_FILE, index=False)
                success = "Registered successfully! Please login."
    return render_template("register.html", error=error, success=success)


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("index"))


@app.route("/recommendation", methods=["GET", "POST"])
def recommendation():
    if "user" not in session:
        return redirect(url_for("login"))
    results = []
    map_markers = []
    search_done = False
    city_input = ""
    if request.method == "POST":
        city_input = request.form.get("city", "").strip()
        acc_type = request.form.get("acc_type", "All")
        max_budget = int(request.form.get("max_budget", 20000))
        min_rating = float(request.form.get("min_rating", 3.5))
        search_done = True

        filtered = df[df["city"].str.lower() == city_input.lower()]
        filtered = filtered[filtered["monthly_rent"] <= max_budget]
        filtered = filtered[filtered["rating"] >= min_rating]
        if acc_type != "All":
            filtered = filtered[filtered["accommodation_type"] == acc_type]
        filtered = filtered.sort_values(by=["rating", "safety_score"], ascending=False).head(10)
        results = filtered.to_dict(orient="records")
        for r in results:
            map_markers.append({
                "lat": r["latitude"], "lon": r["longitude"],
                "type": r["accommodation_type"], "area": r["area"],
                "rent": r["monthly_rent"], "rating": r["rating"],
                "safety": r["safety_score"]
            })

    return render_template("recommendation.html", results=results,
                           map_markers=json.dumps(map_markers),
                           search_done=search_done, city_input=city_input)


@app.route("/eda")
def eda():
    if "user" not in session:
        return redirect(url_for("login"))
    city_counts = df["city"].value_counts().head(10)
    avg_rent = df.groupby("accommodation_type")["monthly_rent"].mean().round(0)
    rating_hist = pd.cut(df["rating"], bins=[2, 2.5, 3, 3.5, 4, 4.5, 5]).value_counts().sort_index()
    safety_hist = pd.cut(df["safety_score"], bins=5).value_counts().sort_index()

    eda_data = {
        "city_labels": city_counts.index.tolist(),
        "city_values": city_counts.values.tolist(),
        "type_labels": avg_rent.index.tolist(),
        "type_values": avg_rent.values.tolist(),
        "rating_labels": [str(i) for i in rating_hist.index],
        "rating_values": rating_hist.values.tolist(),
        "safety_labels": [str(i) for i in safety_hist.index],
        "safety_values": safety_hist.values.tolist(),
        "total": len(df),
        "cities": df["city"].nunique(),
        "avg_rent": int(df["monthly_rent"].mean()),
        "avg_rating": round(df["rating"].mean(), 2),
    }
    return render_template("eda.html", eda_data=json.dumps(eda_data))


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    if "user" not in session:
        return redirect(url_for("login"))
    cities = sorted(df["city"].unique().tolist())
    predicted = None
    form_data = {}
    selected_city = cities[0]

    if request.method == "POST":
        form_data = request.form.to_dict()
        selected_city = form_data.get("city", cities[0])
        area = form_data.get("area", "")
        acc_type = form_data.get("acc_type", "Hotel")
        rooms = int(form_data.get("rooms", 2))
        rating = float(form_data.get("rating", 3.5))
        distance = float(form_data.get("distance", 5.0))
        furnished = form_data.get("furnished", "No")
        wifi = form_data.get("wifi", "No")
        metro = form_data.get("metro", "No")
        hospital = form_data.get("hospital", "No")
        supermarket = form_data.get("supermarket", "No")
        safety = int(form_data.get("safety", 7))
        immigrant_score = int(form_data.get("immigrant_score", 8))

        yesno = {"Yes": 1, "No": 0}
        try:
            city_enc = le_city.transform([selected_city])[0]
            area_enc = le_area.transform([area])[0]
            type_enc = le_type.transform([acc_type])[0]
            inp = [[city_enc, area_enc, 0, 0, type_enc, rooms,
                    yesno[furnished], yesno[wifi], yesno[metro],
                    yesno[hospital], yesno[supermarket],
                    safety, immigrant_score, distance, rating]]
            predicted = int(model.predict(inp)[0])
        except Exception as e:
            predicted = None

    areas = sorted(df[df["city"] == selected_city]["area"].unique().tolist())
    return render_template("prediction.html", cities=cities, areas=areas,
                           predicted=predicted, form_data=form_data,
                           selected_city=selected_city)


@app.route("/api/areas/<city>")
def get_areas(city):
    areas = sorted(df[df["city"] == city]["area"].unique().tolist())
    return jsonify(areas)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
