"""List models available via the LiteLLM proxy.

Usage:
    python scripts/list_available_models.py
"""

import os

import requests
from dotenv import load_dotenv

load_dotenv()

base_url = os.environ["LITELLM_BASE_URL"]
api_key = os.environ["LITELLM_API_KEY"]

response = requests.get(
    f"{base_url}/models",
    headers={"Authorization": f"Bearer {api_key}"},
)
response.raise_for_status()

for model in response.json().get("data", []):
    print(model["id"])
