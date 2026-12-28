
import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Read API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found. Check your .env file.")

# Connect to Gemini
client = genai.Client(api_key=api_key)

# List available models
print("Successfully connected to Gemini!")
print("\nAvailable models supporting text generation:\n")

for model in client.models.list():
    if "generateContent" in (model.supported_actions or []):
        print(model.name)
