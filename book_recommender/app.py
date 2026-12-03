from flask import Flask, jsonify, render_template, request

from .db import BASE_DIR
from .etl import seed_database
from .recommenders import get_available_users, get_dataset_summary, get_recommendation_summary


def create_app():
    app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
    seed_database()

    @app.get("/")
    def index():
        dataset = get_dataset_summary()
        return render_template("index.html", users=get_available_users(), dataset=dataset)

    @app.get("/api/users")
    def api_users():
        return jsonify({"users": get_available_users()})

    @app.get("/api/recommendations")
    def api_recommendations():
        user_id = request.args.get("user_id", default=1, type=int)
        payload = get_recommendation_summary(user_id)
        return jsonify(payload)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    return app


app = create_app()
