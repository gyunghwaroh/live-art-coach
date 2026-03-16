from google import genai

PROJECT_ID = "live-art-coach"
LOCATION = "us-central1"

client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

resp = client.models.generate_content(
    model="gemini-2.0-flash",
    contents="You are a warm art teacher. Give 3 short composition tips."
)

print(resp.text)