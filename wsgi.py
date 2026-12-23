"""WSGI entry point: `gunicorn wsgi:app` (production) or `python wsgi.py` (local dev)."""

import os

from healthpredict.web import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")),
            debug=os.getenv("FLASK_DEBUG") == "1")
