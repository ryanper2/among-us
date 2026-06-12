"""
Load in your API Key from your .env file and store it in a variable called OPENROUTER_API_KEY. 
This code assumes you've #called the key 'OPENROUTER_API_KEY' in your .env file.
"""

import os
from dotenv import load_dotenv 
load_dotenv(dotenv_path=".env")

#load_dotenv(dotenv_path=exercises_dir / ".env")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

#If you want to check your balance, run this code below
#Read the 'limit_remaining' field in the output
import requests


if __name__ == "__main__":

    response = requests.get(
    "https://openrouter.ai/api/v1/auth/key",
    headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"})
    #print(f"\nOpen Router: {response.json()}")

    print(f"\n\nYour OpenRouter Limit is: US $ {response.json().get('data', {}).get('limit_remaining', 'Unknown')}\n\n")

