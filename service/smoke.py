"""Check a running service against known answers. Used by the tests and on the Docker image in CI.

    python -m service.smoke http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CASES = json.loads(Path(__file__).with_name("examples.json").read_text())


def call(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def wait_until_up(base: str, seconds: int = 60) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            if call(f"{base}/health")[0] == 200:
                return
        except OSError:
            pass
        if time.monotonic() > deadline:
            sys.exit(f"{base} did not start within {seconds} seconds")
        time.sleep(0.5)


def main(base: str) -> None:
    wait_until_up(base)
    for case in CASES:
        status, answer = call(f"{base}/predict", case["request"])
        print(case["name"], status, answer)
        assert status == 200, answer
        assert abs(answer["risk"] - case["expected_risk"]) < 1e-4, case["expected_risk"]
        assert "synthetic" in answer["notice"]
    for bad in [{"age": -1}, {"bmi": float("nan")}, {"diagnoses": []}]:
        status, answer = call(f"{base}/predict", {**CASES[0]["request"], **bad})
        assert status == 422 and "input" not in answer["detail"][0], (status, answer)
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"))
