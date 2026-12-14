import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from dotenv import load_dotenv
except Exception as error:
    print(type(error).__name__)
    raise SystemExit(1)


ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemini-4-hydrogen"
ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL}:generateContent"
)
RATE_LIMIT_HEADERS = {"retry-after"}


def print_rate_limits(headers):
    if not headers:
        return

    limits = []
    for name, value in headers.items():
        normalized_name = name.lower()
        if (
            normalized_name in RATE_LIMIT_HEADERS
            or "ratelimit" in normalized_name
            or "rate-limit" in normalized_name
        ):
            limits.append(f"{normalized_name}={value}")

    if limits:
        print("rate limits: " + ", ".join(limits))


def main():
    load_dotenv(ROOT / ".env", override=False)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("MissingAPIKeyError")
        return 1

    payload = {
        "contents": [{"parts": [{"text": "Reply only OK."}]}],
        "generationConfig": {"maxOutputTokens": 2, "temperature": 0},
    }
    request = Request(
        ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=20) as response:
            response.read()
            print("key works")
            print_rate_limits(response.headers)
        return 0
    except HTTPError as error:
        print(type(error).__name__)
        print_rate_limits(error.headers)
    except URLError as error:
        print(type(error).__name__)
    except Exception as error:
        print(type(error).__name__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
