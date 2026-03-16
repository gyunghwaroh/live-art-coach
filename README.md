# live-art-coach-backend

FastAPI backend for Live Art Coach on Cloud Run.

## Setup

Clone the repository:

```bash
git clone https://github.com/your-repository-url
cd your-repository-folder
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Authenticate for Vertex AI access:

```bash
gcloud auth application-default login
```

Set environment variables:

```bash
export PROJECT_ID=your-gcp-project-id
export LOCATION=us-central1
```

Run the application:

```bash
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

Open the live demo page:

```text
http://127.0.0.1:8080/static/live.html
```

## Endpoints
- `GET /health`
- `POST /coach`
- `GET /live/ws` (WebSocket)
- `GET /static/live.html`

## `/coach` request body
```json
{
  "user_utterance": "My gesture drawings feel stiff and flat.",
  "context": [
    "I practiced 20 minutes yesterday.",
    "I keep overworking outlines."
  ]
}
```

`context` is optional and supports up to 6 utterances.
Use `X-Client-Id` if you want cross-request level stabilization.

## `/coach` curl
```bash
curl -X POST "$CLOUD_RUN_URL/coach" \
  -H "Content-Type: application/json" \
  -H "X-Client-Id: user-123" \
  -d '{
    "user_utterance":"My paintings look muddy when I blend.",
    "context":["I keep adding colors without planning values."]
  }'
```

## Notes
- Allow microphone and camera access in the browser.
- For the most stable demo flow, desktop Safari or desktop Chrome is recommended.
- All Gemini calls run server-side. The browser never receives Vertex credentials.
