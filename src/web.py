import argparse
import json
import logging
from functools import cache
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs
from wsgiref.simple_server import make_server

from src.prediction import MatchPredictor

PAGE = Path(__file__).with_name("predictor.html")
LOGGER = logging.getLogger(__name__)


@cache
def get_predictor():
    return MatchPredictor()


def prediction_response(predictor, query):
    params = parse_qs(query)
    home = params.get("home", [""])[0]
    away = params.get("away", [""])[0]
    if home not in predictor.teams or away not in predictor.teams:
        return HTTPStatus.BAD_REQUEST, {"error": "Choose a home and an away team."}
    if home == away:
        return HTTPStatus.BAD_REQUEST, {"error": "Choose two different teams."}
    return HTTPStatus.OK, predictor.predict(home, away)


def application(environ, start_response):
    path = environ["PATH_INFO"]
    content_type = "application/json"
    headers = [("Cache-Control", "no-store")]

    if environ["REQUEST_METHOD"] != "GET":
        status = HTTPStatus.METHOD_NOT_ALLOWED
        headers.append(("Allow", "GET"))
        body = b'{"error": "Method not allowed."}'
    elif path == "/":
        status = HTTPStatus.OK
        content_type = "text/html; charset=utf-8"
        body = PAGE.read_bytes()
    elif path in ("/api/teams", "/api/predict"):
        try:
            predictor = get_predictor()
            if path == "/api/teams":
                status, payload = HTTPStatus.OK, {"teams": predictor.teams}
            else:
                status, payload = prediction_response(predictor, environ.get("QUERY_STRING", ""))
            body = json.dumps(payload, allow_nan=False).encode()
        except Exception:
            LOGGER.exception("Request failed for %s", path)
            status = HTTPStatus.INTERNAL_SERVER_ERROR
            body = b'{"error": "Prediction unavailable. Try again."}'
    else:
        status = HTTPStatus.NOT_FOUND
        body = b'{"error": "Page not found."}'

    headers.extend([
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
    ])
    start_response(f"{status.value} {status.phrase}", headers)
    return [body]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the local match predictor.")
    parser.add_argument("--port", type=int, default=8000, help="Local port (default: 8000)")
    args = parser.parse_args()
    with make_server("127.0.0.1", args.port, application) as server:
        print(f"Open http://127.0.0.1:{server.server_port} to predict a match.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
