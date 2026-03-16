import asyncio
import base64
import binascii
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import suppress
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError, field_validator

PROJECT_ID = os.getenv("PROJECT_ID", "live-art-coach")
LOCATION = os.getenv("LOCATION", "us-central1")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.0-flash")
LIVE_MODEL_NAME = os.getenv("LIVE_MODEL_NAME", "gemini-live-2.5-flash-native-audio")
LIVE_TEXT_FALLBACK_MODEL_NAME = os.getenv("LIVE_TEXT_FALLBACK_MODEL_NAME", "gemini-2.0-flash-live-preview-04-09")
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "20"))
ENABLE_LIVE_GOOGLE_SEARCH = os.getenv("ENABLE_LIVE_GOOGLE_SEARCH", "false").strip().lower() not in {
    "0",
    "false",
    "off",
    "no",
}
ENABLE_REFERENCE_CARDS = os.getenv("ENABLE_REFERENCE_CARDS", "false").strip().lower() not in {
    "0",
    "false",
    "off",
    "no",
}
REFERENCE_MODEL_NAME = os.getenv("REFERENCE_MODEL_NAME", MODEL_NAME)
REFERENCE_SEARCH_TIMEOUT_SECONDS = int(os.getenv("REFERENCE_SEARCH_TIMEOUT_SECONDS", "12"))
REFERENCE_FUNCTION_CALL_TIMEOUT_SECONDS = int(os.getenv("REFERENCE_FUNCTION_CALL_TIMEOUT_SECONDS", "8"))
SCENE_ANALYSIS_MODEL_NAME = os.getenv("SCENE_ANALYSIS_MODEL_NAME", MODEL_NAME)
SCENE_ANALYSIS_TIMEOUT_SECONDS = int(os.getenv("SCENE_ANALYSIS_TIMEOUT_SECONDS", "6"))
SCENE_ANALYSIS_INTERVAL_SECONDS = float(os.getenv("SCENE_ANALYSIS_INTERVAL_SECONDS", "2.5"))
SCENE_READY_CONFIDENCE = float(os.getenv("SCENE_READY_CONFIDENCE", "0.7"))
MAX_FRAME_BYTES = 5 * 1024 * 1024
MAX_AUDIO_CHUNK_BYTES = 512 * 1024
MAX_SYSTEM_INSTRUCTION_CHARS = 5000
LIVE_LANGUAGE_CODE = os.getenv("LIVE_LANGUAGE_CODE", "").strip()
LIVE_VOICE_NAME = os.getenv("LIVE_VOICE_NAME", "Achird")
SUPPORTED_VOICE_NAMES = {"Sulafat", "Achird", "Vindemiatrix", "Sadaltager"}
SESSION_GREETING_UTTERANCE = "__SESSION_GREETING__"
MAX_REFERENCE_CARDS = 2
REFERENCE_SEARCH_COOLDOWN_SECONDS = int(os.getenv("REFERENCE_SEARCH_COOLDOWN_SECONDS", "45"))
REFERENCE_REPEAT_TOPIC_SECONDS = int(os.getenv("REFERENCE_REPEAT_TOPIC_SECONDS", "180"))
REFERENCE_PREVIEW_FETCH_TIMEOUT_SECONDS = float(os.getenv("REFERENCE_PREVIEW_FETCH_TIMEOUT_SECONDS", "2.5"))
REFERENCE_PREVIEW_MAX_BYTES = int(os.getenv("REFERENCE_PREVIEW_MAX_BYTES", "250000"))
REFERENCE_HELP_RE = re.compile(
    r"\b(how do i|how should i|what should i do|how to|show me|can you show|example|examples|reference|help me with|walk me through|explain)\b",
    re.IGNORECASE,
)
REFERENCE_VISUAL_RE = re.compile(
    r"\b(value|values|light|shadow|shading|render|rendering|form|plane|planes|edge|edges|composition|focal|contrast|perspective|proportion|anatomy|gesture|brushwork|brush|stroke|blocking in|block in|color|palette|cast shadow|form shadow|halftone)\b",
    re.IGNORECASE,
)
REFERENCE_SUBJECT_RE = re.compile(
    r"\b(eye|eyes|hand|hands|head|face|nose|mouth|ear|hair|cloth|fold|skin|tree|portrait|figure|background)\b",
    re.IGNORECASE,
)
REFERENCE_EXPLICIT_VISUAL_RE = re.compile(r"\b(show me|reference|references|example|examples|visual|look like)\b", re.IGNORECASE)
REFERENCE_KR_HELP_TERMS = ("어떻게", "예시", "참고", "보여", "설명", "도움", "진행")
REFERENCE_KR_VISUAL_TERMS = ("명암", "밸류", "빛", "그림자", "구도", "원근", "비례", "형태", "에지", "색", "브러시", "묘사", "표현", "질감", "인체")
REFERENCE_DIRECT_REQUEST_TERMS = (
    "reference",
    "references",
    "example",
    "examples",
    "visual example",
    "show me",
    "image",
    "images",
    "reference image",
    "reference images",
    "레퍼런스",
    "참고자료",
    "참고 이미지",
    "예시",
    "이미지",
    "보여줘",
    "보여 주세요",
    "자료 보여",
)
REFERENCE_ASSISTANT_FALLBACK_RE = re.compile(r"\b(reference|references|example|examples|image|images|visual|pose)\b", re.IGNORECASE)
REFERENCE_CANNOT_SEARCH_RE = re.compile(
    r"\b(?:can(?:not|'t)|unable to|do not)\s+(?:browse|search)\b",
    re.IGNORECASE,
)
REFERENCE_EXCLUDED_DOMAINS = {
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "pinterest.com",
    "amazon.com",
    "reddit.com",
    "youtube.com",
    "youtu.be",
}

ALLOWED_LEVELS = {"Beginner", "Intermediate", "Advanced"}

logger = logging.getLogger("live_art_coach")
logging.basicConfig(level=logging.INFO)

client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)
executor = ThreadPoolExecutor(max_workers=8)

app = FastAPI()

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class CoachRequest(BaseModel):
    user_utterance: str = Field(..., min_length=1)
    context: List[str] = Field(default_factory=list, max_length=6)

    @field_validator("user_utterance")
    @classmethod
    def validate_user_utterance(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("user_utterance must not be empty")
        return cleaned

    @field_validator("context")
    @classmethod
    def validate_context(cls, value: List[str]) -> List[str]:
        cleaned_items = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("context must contain only strings")
            cleaned = item.strip()
            if cleaned:
                cleaned_items.append(cleaned)
        return cleaned_items


class CoachResponse(BaseModel):
    level: Literal["Beginner", "Intermediate", "Advanced"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    response: str


class RouterDecision(BaseModel):
    level: Literal["Beginner", "Intermediate", "Advanced"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    signals: List[str] = Field(default_factory=list, max_length=4)
    style: Dict[str, Any] = Field(default_factory=dict)


class LiveStartMessage(BaseModel):
    type: Literal["start"]
    user_utterance: str = Field(..., min_length=1)
    context: List[str] = Field(default_factory=list, max_length=6)
    client_id: Optional[str] = None
    mode: Literal["VOICE", "TEXT"] = "VOICE"
    audio_strategy: Optional[Literal["native", "text_tts"]] = None
    client_platform: Optional[str] = None
    voice_name: Optional[Literal["Sulafat", "Achird", "Vindemiatrix", "Sadaltager"]] = None
    system_instruction: Optional[str] = None
    tutor: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("user_utterance")
    @classmethod
    def validate_user_utterance(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("user_utterance must not be empty")
        return cleaned

    @field_validator("context")
    @classmethod
    def validate_context(cls, value: List[str]) -> List[str]:
        cleaned_items = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("context must contain only strings")
            cleaned = item.strip()
            if cleaned:
                cleaned_items.append(cleaned)
        return cleaned_items


class LiveFrameMessage(BaseModel):
    type: Literal["frame"]
    mime: str = Field(..., min_length=1)
    data: str = Field(..., min_length=1)


class LiveAudioMessage(BaseModel):
    type: Literal["audio"]
    mime: Optional[str] = None
    format: Optional[str] = "pcm_s16le"
    sample_rate: Optional[int] = Field(default=16000, ge=8000, le=48000)
    data: str = Field(..., min_length=1)


class LiveModeMessage(BaseModel):
    type: Literal["mode"]
    mode: Literal["VOICE", "TEXT"]


class LiveVoiceMessage(BaseModel):
    type: Literal["voice"]
    voice_name: Literal["Sulafat", "Achird", "Vindemiatrix", "Sadaltager"]


class LiveTextMessage(BaseModel):
    type: Literal["text"]
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty")
        return cleaned


class LiveVoiceTranscriptMessage(BaseModel):
    type: Literal["voice_transcript"]
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty")
        return cleaned


router_cache: Dict[str, RouterDecision] = {}
router_cache_lock = Lock()


ROUTER_SYSTEM_PROMPT = """
You are a strict router for an adaptive art tutor.
Output ONLY JSON. Do not include markdown or explanation.
Required schema:
{
  "level": "Beginner|Intermediate|Advanced",
  "confidence": 0.0,
  "signals": ["short signal", "up to 4 total"],
  "style": {
    "tone": "warm-direct",
    "jargon": "low|medium|high",
    "reasoning": "directive|brief-rationale|strategic"
  }
}
Rules:
- confidence must be between 0 and 1.
- signals must contain 0 to 4 short phrases.
- Beginner: fundamentals unclear, vocabulary basic, execution unstable.
- Intermediate: partial control, repeated issues, some art terminology.
- Advanced: intentional tradeoffs, self-diagnosis, strategy language.
""".strip()


COACH_RULES = """
You are a warm English art teacher.
Hard rules:
- Output exactly 4 sentences in English.
- Each sentence must be under 20 words.
- No generic praise.
- No abstract philosophy.
Structure:
1) Observation
2) Core issue
3) One action
4) Beginner/Intermediate: A-B option sentence. Advanced: one strategic question sentence.
""".strip()

LIVE_COACH_RULES = """
You are an eagle-eyed live art coach.
Hard rules:
- Reply in natural English only.
- If the student directly asks a question, answer in 2 to 4 short sentences.
- If you proactively intervene, use 1 short sentence unless a second sentence is necessary.
- No generic praise.
- No abstract philosophy.
- Focus on observation, issue, and one next action.
""".strip()

ART_EXPERTISE_BLOCK = """
Use your internal knowledge of art history, color theory, and classical technique confidently.
You already know concepts such as chiaroscuro, sfumato, impasto, complementary color, Munsell, edge control, composition, and proportion systems.
If the student asks about an artist or technique, answer directly from internal knowledge and relate it to the current visible work.
Never say you need to browse or search to explain an art technique.
""".strip()

PROACTIVE_VISUAL_LOOP_BLOCK = """
Continuously watch the artwork for composition, value structure, line weight, edge control, proportion, perspective, and shading issues.
Only interrupt first when one clear issue is materially limiting the drawing.
Prefer concrete, spatially grounded feedback over general advice.
""".strip()

VOICE_STYLE_BLOCK = """
When producing voice responses:
- Sound like a warm, calm, real art instructor (conversational, not announcer-like).
- Use short sentences and natural pacing. Insert brief pauses between ideas.
- Prefer simple spoken phrasing: “Okay…”, “Let’s look…”, “One thing first…”.
- Avoid long lists. Give at most 2 actionable fixes.
- End with one short question.
- Do not over-explain. Keep it under ~15 seconds of speech unless the user asks for detail.
""".strip()

ENGLISH_ONLY_RULE = (
    "Understand both Korean and English user speech or text. "
    "Always reply in clear natural English only. Do not output Korean. "
    "Never ignore a direct question because of language."
)
HANGUL_RE = re.compile(r"[가-힣]")
VISUAL_SCENE_QUESTION_RE = re.compile(
    r"\b(this|that|here|see|look|show|drawing|painting|canvas|picture|image|figure|face|pose|artwork)\b",
    re.IGNORECASE,
)
SILENT_TOKEN_RE = re.compile(r"^\[\s*silent\s*\]$", re.IGNORECASE)

REFERENCE_SEARCH_PROMPT = """
You are selecting web references for a live art tutor overlay.
Use Google Search grounding to find 1 or 2 web pages that visually clarify the student's art question.
Only choose references when a quick visual example will make the explanation easier to understand.
Prefer atelier instruction, museum education, studio notes, or concise tutorials with clear examples.
Avoid social feeds, forums, product pages, generic homepages, and video-only results.
Return ONLY JSON with this schema:
{
  "topic": "short concept label",
  "caption": "one short sentence explaining why these references help"
}
""".strip()

REFERENCE_TOOL_CALL_PROMPT = """
You decide whether the live art tutor system should show an external visual reference card.
Call the search_reference_material tool only when:
- the student explicitly asks to see a reference, example, visual, or image
- or a visual example would substantially clarify a concrete drawing or painting fundamentals issue
Do not call the tool for casual chat, generic encouragement, or passive monitoring.
Call the tool at most once.
Use concise English search wording when possible.
Preserve concrete subject details from the student's request.
Do not replace a specific subject like "white dog" or "head-down pose" with a generic fundamentals phrase.
Known topic_hint values:
- shading_techniques
- value_structure
- color_theory
- composition_rules
- perspective_basics
- body_proportions
- gesture_drawing
- edge_control
- drawing_fundamentals
If no tool is needed, reply with exactly NO_TOOL.
""".strip()

SCENE_ANALYSIS_PROMPT = """
You are a scene gatekeeper for a live art coaching camera.
Classify the frame into exactly one:
- artwork_dominant
- mixed_scene
- real_world_dominant
- unclear

Definitions:
- artwork_dominant: the student's drawing, painting, canvas, sketchbook page, or work-in-progress is the main thing visible.
- mixed_scene: both artwork and real-world person/room/desk are visible, but the artwork is not dominant enough for reliable critique.
- real_world_dominant: the camera mainly shows a real person, real object, room, desk, or environment rather than the artwork itself.
- unclear: not enough information to judge safely.

Rules:
- A real face or body in camera is not artwork.
- A printed photo or screen reference is not the student's artwork unless the actual drawing/painting work is clearly dominant.
- Only set coaching_ready=true when the artwork itself is clearly the main critique target.
- If uncertain, set coaching_ready=false.

Return ONLY JSON:
{
  "scene_type": "artwork_dominant|mixed_scene|real_world_dominant|unclear",
  "artwork_present": true,
  "coaching_ready": false,
  "confidence": 0.0,
  "reason": "short reason",
  "guidance": "short instruction for the user"
}
""".strip()


class ReferenceCard(TypedDict, total=False):
    title: str
    source_url: str
    domain: str
    image_url: str
    caption: str


class ReferenceMaterial(TypedDict):
    topic: str
    cards: List[ReferenceCard]


class ToolCallDecision(TypedDict):
    call_needed: bool
    tool_name: str
    arguments: Dict[str, Any]
    reason: str
    confidence: float
    cooldown_key: str


class SceneAnalysis(TypedDict):
    scene_type: Literal["artwork_dominant", "mixed_scene", "real_world_dominant", "unclear"]
    artwork_present: bool
    coaching_ready: bool
    confidence: float
    reason: str
    guidance: str


REFERENCE_KNOWLEDGE_BASE: Dict[str, ReferenceMaterial] = {
    "shading_techniques": {
        "topic": "Shading Techniques",
        "cards": [
            {
                "title": "Hatching",
                "source_url": "https://en.wikipedia.org/wiki/Hatching",
                "domain": "en.wikipedia.org",
                "caption": "Use this when the student needs a simple visual example of hatching and cross-hatching.",
            }
        ],
    },
    "value_structure": {
        "topic": "Value Structure",
        "cards": [
            {
                "title": "Chiaroscuro",
                "source_url": "https://en.wikipedia.org/wiki/Chiaroscuro",
                "domain": "en.wikipedia.org",
                "caption": "Useful when explaining big light-and-shadow grouping before detail.",
            }
        ],
    },
    "color_theory": {
        "topic": "Color Theory",
        "cards": [
            {
                "title": "Color Theory",
                "source_url": "https://en.wikipedia.org/wiki/Color_theory",
                "domain": "en.wikipedia.org",
                "caption": "Helpful for muddy color, temperature shifts, and basic palette relationships.",
            }
        ],
    },
    "composition_rules": {
        "topic": "Composition",
        "cards": [
            {
                "title": "Rule of Thirds",
                "source_url": "https://en.wikipedia.org/wiki/Rule_of_thirds",
                "domain": "en.wikipedia.org",
                "caption": "A quick visual reminder for focal placement and big compositional balance.",
            }
        ],
    },
    "perspective_basics": {
        "topic": "Perspective",
        "cards": [
            {
                "title": "Perspective (graphical)",
                "source_url": "https://en.wikipedia.org/wiki/Perspective_%28graphical%29",
                "domain": "en.wikipedia.org",
                "caption": "Use this when the student is struggling with vanishing lines, depth, or foreshortening.",
            }
        ],
    },
    "body_proportions": {
        "topic": "Figure Proportions",
        "cards": [
            {
                "title": "Body proportions",
                "source_url": "https://en.wikipedia.org/wiki/Body_proportions",
                "domain": "en.wikipedia.org",
                "caption": "A reliable reference for head-count systems and basic figure proportion checks.",
            }
        ],
    },
    "gesture_drawing": {
        "topic": "Gesture",
        "cards": [
            {
                "title": "Gesture drawing",
                "source_url": "https://en.wikipedia.org/wiki/Gesture_drawing",
                "domain": "en.wikipedia.org",
                "caption": "Good when the student needs help with flow, movement, or stiff poses.",
            }
        ],
    },
    "edge_control": {
        "topic": "Edge Control",
        "cards": [
            {
                "title": "Sfumato",
                "source_url": "https://en.wikipedia.org/wiki/Sfumato",
                "domain": "en.wikipedia.org",
                "caption": "Use this when explaining soft transitions, lost edges, and atmospheric edge handling.",
            }
        ],
    },
    "drawing_fundamentals": {
        "topic": "Drawing Fundamentals",
        "cards": [
            {
                "title": "Drawing",
                "source_url": "https://en.wikipedia.org/wiki/Drawing",
                "domain": "en.wikipedia.org",
                "caption": "A general reference page for core drawing ideas when the request is broad.",
            }
        ],
    },
}

REFERENCE_CATEGORY_HINTS: List[Tuple[str, Tuple[str, ...]]] = [
    (
        "shading_techniques",
        (
            "hatching",
            "cross hatching",
            "cross-hatching",
            "crosshatching",
            "cross hatch",
            "shading",
            "shade",
            "해칭",
            "크로스해칭",
            "명암 넣",
        ),
    ),
    (
        "value_structure",
        (
            "value",
            "values",
            "light and shadow",
            "shadow shape",
            "form shadow",
            "cast shadow",
            "chiaroscuro",
            "밸류",
            "명암",
            "빛",
            "그림자",
        ),
    ),
    (
        "color_theory",
        (
            "color",
            "colour",
            "palette",
            "muddy",
            "saturation",
            "temperature",
            "complementary",
            "채도",
            "색",
            "팔레트",
            "색온도",
        ),
    ),
    (
        "composition_rules",
        (
            "composition",
            "focal point",
            "focal",
            "rule of thirds",
            "readability",
            "visual path",
            "구도",
            "초점",
            "시선",
        ),
    ),
    (
        "perspective_basics",
        (
            "perspective",
            "vanishing point",
            "horizon line",
            "foreshortening",
            "원근",
            "투시",
            "소실점",
        ),
    ),
    (
        "body_proportions",
        (
            "proportion",
            "proportions",
            "anatomy",
            "figure",
            "head count",
            "비례",
            "인체",
            "해부",
        ),
    ),
    (
        "gesture_drawing",
        (
            "gesture",
            "flow",
            "movement",
            "pose",
            "stiff",
            "action line",
            "동세",
            "제스처",
            "흐름",
            "포즈",
        ),
    ),
    (
        "edge_control",
        (
            "edge",
            "edges",
            "hard edge",
            "soft edge",
            "lost edge",
            "found edge",
            "sfumato",
            "에지",
            "경계",
            "부드러운 경계",
        ),
    ),
]


def _level_guidance(level: str) -> str:
    return {
        "Beginner": "Use minimal jargon and very direct instructions.",
        "Intermediate": "Allow one short reason sentence and keep steps concrete.",
        "Advanced": "Allow one strategic question in sentence 4, while keeping exactly 4 sentences.",
    }[level]


def _build_live_system_instruction(decision: RouterDecision) -> str:
    return (
        "You are a warm art teacher in a stateful live feedback session.\n"
        f"{LIVE_COACH_RULES}\n"
        f"Current learner level: {decision.level}. {_level_guidance(decision.level)}\n"
        "Ground feedback in what is visible in latest frame and user text.\n"
        f"{ART_EXPERTISE_BLOCK}\n"
        f"{PROACTIVE_VISUAL_LOOP_BLOCK}\n"
        "Do not claim you browsed manually or that you can or cannot search the web.\n"
        "Prioritize clear critique over verbosity."
    )


def _build_handsfree_policy(intervention_mode: bool, talk_frequency: str, cooldown_seconds: int) -> str:
    if not intervention_mode:
        return (
            "Hands-free mode: answer when the student speaks, stay concise, and do not proactively interrupt."
        )

    return (
        "Hands-free intervention mode is ON.\n"
        "Do not chatter.\n"
        "Answer when the student asks by voice or text.\n"
        "Keep monitoring frames, but only intervene when one clear fundamentals issue is visible.\n"
        "For proactive feedback, prefer one concise sentence.\n"
        "Do not repeat the same correction.\n"
        f"After an intervention, remain silent for at least {cooldown_seconds} seconds unless the student asks.\n"
        f"Talk frequency target: {talk_frequency}.\n"
        "If the user cannot speak, switch to text-only interaction and keep replies concise.\n"
        "If no intervention is needed, output exactly [SILENT]."
    )


def _generate_content_with_timeout(prompt: str, timeout_seconds: int = GEMINI_TIMEOUT_SECONDS) -> str:
    result = _generate_content_result_with_timeout(
        model=MODEL_NAME,
        contents=prompt,
        timeout_seconds=timeout_seconds,
    )
    text = getattr(result, "text", "")
    if not text:
        raise RuntimeError("Gemini response text is empty")
    return text.strip()


def _generate_content_result_with_timeout(
    *,
    model: str,
    contents: Any,
    config: Optional[genai_types.GenerateContentConfig] = None,
    timeout_seconds: int = GEMINI_TIMEOUT_SECONDS,
) -> Any:
    kwargs: Dict[str, Any] = {
        "model": model,
        "contents": contents,
    }
    if config is not None:
        kwargs["config"] = config
    future = executor.submit(
        client.models.generate_content,
        **kwargs,
    )
    try:
        result = future.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"Gemini call timed out after {timeout_seconds} seconds") from exc

    return result


def _router_prompt(payload: CoachRequest) -> str:
    request_blob = {
        "user_utterance": payload.user_utterance,
        "context": payload.context,
    }
    return (
        f"{ROUTER_SYSTEM_PROMPT}\n\n"
        "Classify this request and respond with JSON only.\n"
        f"Input:\n{json.dumps(request_blob, ensure_ascii=False)}"
    )


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in router output")

    return json.loads(stripped[start : end + 1])


def _parse_router_decision(raw_text: str) -> RouterDecision:
    data = _extract_json_object(raw_text)

    level = data.get("level")
    if level not in ALLOWED_LEVELS:
        raise ValueError("Invalid level from router")

    confidence = float(data.get("confidence"))
    confidence = max(0.0, min(1.0, confidence))

    signals_in = data.get("signals") or []
    if not isinstance(signals_in, list):
        raise ValueError("signals must be a list")

    signals: List[str] = []
    for signal in signals_in:
        if isinstance(signal, str):
            cleaned = signal.strip()
            if cleaned:
                signals.append(cleaned)
        if len(signals) == 4:
            break

    style = data.get("style")
    if not isinstance(style, dict):
        style = {}

    return RouterDecision(
        level=level,
        confidence=confidence,
        signals=signals,
        style=style,
    )


def _fallback_router_decision() -> RouterDecision:
    return RouterDecision(
        level="Intermediate",
        confidence=0.3,
        signals=[],
        style={"tone": "warm-direct", "jargon": "medium", "reasoning": "brief-rationale"},
    )


def _looks_like_korean(text: str) -> bool:
    return bool(HANGUL_RE.search(text or ""))


def _normalize_compare_text(text: str) -> str:
    return re.sub(r"[^a-z0-9가-힣]+", " ", (text or "").lower()).strip()


def _texts_roughly_match(left: str, right: str) -> bool:
    left_norm = _normalize_compare_text(left)
    right_norm = _normalize_compare_text(right)
    if not left_norm or not right_norm:
        return False
    if left_norm == right_norm:
        return True
    if min(len(left_norm), len(right_norm)) < 8:
        return False
    return left_norm in right_norm or right_norm in left_norm


def _is_silent_token(text: Optional[str]) -> bool:
    return bool(text and SILENT_TOKEN_RE.match((text or "").strip()))


def _looks_like_visual_scene_question(text: str) -> bool:
    normalized = _normalize_compare_text(text)
    if not normalized:
        return False
    if VISUAL_SCENE_QUESTION_RE.search(text or ""):
        return True
    return any(term in normalized for term in ("그림", "보여", "보이", "여기", "지금", "캔버스", "작업"))


def _signal_delta_count(previous: List[str], current: List[str]) -> int:
    previous_set = {value.lower() for value in previous if value}
    current_set = {value.lower() for value in current if value}
    return len(previous_set.symmetric_difference(current_set))


def _apply_stabilization(client_id: Optional[str], candidate: RouterDecision) -> RouterDecision:
    if not client_id:
        return candidate

    with router_cache_lock:
        previous = router_cache.get(client_id)
        if previous is None:
            router_cache[client_id] = candidate
            return candidate

        if previous.level == candidate.level:
            router_cache[client_id] = candidate
            return candidate

        signal_changes = _signal_delta_count(previous.signals, candidate.signals)
        can_change_level = candidate.confidence >= 0.70 and signal_changes >= 2

        if can_change_level:
            router_cache[client_id] = candidate
            return candidate

        stabilized = RouterDecision(
            level=previous.level,
            confidence=previous.confidence,
            signals=previous.signals,
            style=candidate.style,
        )
        router_cache[client_id] = stabilized
        return stabilized


def route_user_level(payload: CoachRequest, client_id: Optional[str]) -> RouterDecision:
    try:
        raw_router = _generate_content_with_timeout(_router_prompt(payload))
        parsed = _parse_router_decision(raw_router)
    except ValueError:
        logger.warning("router_parse_failed; using fallback")
        parsed = _fallback_router_decision()
    except TimeoutError:
        logger.warning("router_timeout; using fallback")
        parsed = _fallback_router_decision()
    except Exception:
        logger.exception("router_call_failed; using fallback")
        parsed = _fallback_router_decision()

    stabilized = _apply_stabilization(client_id, parsed)
    logger.info(
        "router_result level=%s confidence=%.2f client_id=%s",
        stabilized.level,
        stabilized.confidence,
        "present" if client_id else "missing",
    )
    return stabilized


def _coach_prompt(payload: CoachRequest, decision: RouterDecision) -> str:
    request_blob = {
        "level": decision.level,
        "router_confidence": decision.confidence,
        "router_style": decision.style,
        "user_utterance": payload.user_utterance,
        "context": payload.context,
    }

    return (
        f"{COACH_RULES}\n"
        f"Level behavior: {_level_guidance(decision.level)}\n"
        "Respond with plain text only.\n"
        f"Input:\n{json.dumps(request_blob, ensure_ascii=False)}"
    )


def _split_sentences(text: str) -> List[str]:
    cleaned = " ".join(text.replace("\n", " ").split())
    if not cleaned:
        return []

    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    sentences = [part.strip() for part in parts if part.strip()]

    if len(sentences) == 1 and "." not in cleaned and "?" not in cleaned and "!" not in cleaned:
        chunks = [chunk.strip() for chunk in cleaned.split(";") if chunk.strip()]
        if chunks:
            return chunks

    return sentences


def _fallback_sentences(level: str) -> List[str]:
    if level == "Beginner":
        return [
            "I notice your idea appears, but structure is still unclear.",
            "Your core issue is chasing too many goals at once.",
            "Make one ten-minute sketch using only two major shapes.",
            "Option A: simplify values first; Option B: simplify edges first.",
        ]

    if level == "Advanced":
        return [
            "I notice strong control, but hierarchy softens at key accents.",
            "The issue is conflict between rhythm and focal compression.",
            "Run one pass prioritizing edge economy over rendering detail.",
            "Which strategic tradeoff will you commit to next iteration?",
        ]

    return [
        "I notice clear intent, but your focal path weakens mid-piece.",
        "The core issue is inconsistent value grouping near transitions.",
        "Block three value families before adding any detail.",
        "Option A: strengthen light group; Option B: deepen shadow group.",
    ]


def _normalize_sentence(sentence: str, is_question: bool = False) -> str:
    tokens = sentence.strip().split()
    if not tokens:
        return ""

    if len(tokens) > 19:
        tokens = tokens[:19]

    normalized = " ".join(tokens).rstrip(".!?")
    if is_question:
        return f"{normalized}?"
    return f"{normalized}."


def _enforce_coach_format(raw_text: str, level: str) -> str:
    generated = _split_sentences(raw_text)
    fallback = _fallback_sentences(level)

    chosen: List[str] = []
    for idx in range(4):
        if idx < len(generated) and generated[idx].strip():
            chosen.append(generated[idx])
        else:
            chosen.append(fallback[idx])

    if level == "Advanced":
        if "?" not in chosen[3]:
            chosen[3] = fallback[3]
    else:
        lower_fourth = chosen[3].lower()
        if "option a" not in lower_fourth or "option b" not in lower_fourth:
            chosen[3] = fallback[3]

    normalized: List[str] = []
    for idx, sentence in enumerate(chosen):
        normalized.append(_normalize_sentence(sentence, is_question=(level == "Advanced" and idx == 3)))

    return " ".join(normalized)


def generate_coach_response(payload: CoachRequest, decision: RouterDecision) -> str:
    prompt = _coach_prompt(payload, decision)
    raw = _generate_content_with_timeout(prompt)
    return _enforce_coach_format(raw, decision.level)


def _build_start_turn(start_msg: LiveStartMessage) -> str:
    if start_msg.user_utterance == SESSION_GREETING_UTTERANCE:
        return (
            "Open the session with a brief greeting. "
            "Ask what the student wants to draw or paint today. "
            "Reply in natural English. "
            "Do not critique yet."
        )

    lines = [f"User request: {start_msg.user_utterance}"]
    if start_msg.context:
        lines.append("Recent context:")
        lines.extend([f"- {item}" for item in start_msg.context])
    lines.append("Respond now with one coaching turn.")
    return "\n".join(lines)


def _decode_base64_payload(raw_data: str, max_bytes: int, label: str) -> bytes:
    payload = raw_data.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]

    try:
        decoded = base64.b64decode(payload, validate=True)
    except binascii.Error as exc:
        raise ValueError(f"{label} data is not valid base64") from exc

    if not decoded:
        raise ValueError(f"{label} data is empty")
    if len(decoded) > max_bytes:
        raise ValueError(f"{label} is too large")

    return decoded


def _resolve_audio_mime(audio_msg: LiveAudioMessage) -> str:
    if audio_msg.mime:
        mime = audio_msg.mime.strip().lower()
        if not mime.startswith("audio/pcm"):
            raise ValueError("audio mime must be audio/pcm;rate=16000 style")
        if "rate=" not in mime:
            sample_rate = audio_msg.sample_rate or 16000
            mime = f"{mime};rate={sample_rate}"
        return mime

    audio_format = (audio_msg.format or "pcm_s16le").strip().lower()
    if audio_format != "pcm_s16le":
        raise ValueError("Only pcm_s16le audio format is supported")

    sample_rate = audio_msg.sample_rate or 16000
    return f"audio/pcm;rate={sample_rate}"


def _looks_like_cannot_speak(text: str) -> bool:
    normalized = re.sub(r"[^a-z0-9가-힣]+", "", text.lower())
    return (
        ("지금은말" in normalized and "없" in normalized)
        or "canttalkrightnow" in normalized
        or "cannottalkrightnow" in normalized
        or "letsusetext" in normalized
        or "cannotspeak" in normalized
        or "cantspeak" in normalized
        or "cannottalk" in normalized
    )


def _extract_live_text(message: genai_types.LiveServerMessage) -> Optional[str]:
    values: List[str] = []
    if message.text:
        cleaned = message.text.strip()
        if cleaned:
            values.append(cleaned)

    if message.server_content and message.server_content.output_transcription:
        transcript = message.server_content.output_transcription.text
        if transcript:
            cleaned = transcript.strip()
            if cleaned and cleaned not in values:
                values.append(cleaned)

    if not values:
        return None
    return "\n".join(values)


def _extract_live_input_texts(messages: List[genai_types.LiveServerMessage]) -> List[str]:
    values: List[str] = []
    for message in messages:
        server_content = getattr(message, "server_content", None)
        input_transcription = getattr(server_content, "input_transcription", None)
        transcript = getattr(input_transcription, "text", None)
        if not transcript:
            continue
        cleaned = transcript.strip()
        if cleaned and cleaned not in values:
            values.append(cleaned)
    return values


def _extract_live_audio_parts(message: genai_types.LiveServerMessage) -> List[Tuple[bytes, str]]:
    audio_parts: List[Tuple[bytes, str]] = []
    if not message.server_content or not message.server_content.model_turn or not message.server_content.model_turn.parts:
        return audio_parts

    for part in message.server_content.model_turn.parts:
        inline_data = getattr(part, "inline_data", None)
        if not inline_data or not isinstance(inline_data.data, (bytes, bytearray)):
            continue
        mime_type = inline_data.mime_type or "audio/pcm"
        if mime_type.startswith("audio/"):
            audio_parts.append((bytes(inline_data.data), mime_type))

    return audio_parts


def _soft_wrap_words(text: str, max_words: int) -> List[str]:
    words = text.split()
    if not words:
        return []

    lines: List[str] = []
    start = 0
    while start < len(words):
        lines.append(" ".join(words[start : start + max_words]).strip())
        start += max_words
    return lines


def _format_voice_assistant_text(text: str) -> str:
    normalized = text.strip()
    if not normalized:
        return text

    # Keep speech-friendly logs/TTS without altering meaning.
    normalized = re.sub(r"[ \t]+", " ", normalized.replace("\r", " "))
    normalized = re.sub(r"\n{2,}", "\n", normalized)
    normalized = re.sub(r"(?m)^\s*[-*•]\s*", "", normalized)
    normalized = re.sub(r"\n+", " ", normalized).strip()

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized) if part.strip()]
    lines: List[str] = []
    if sentences:
        for sentence in sentences:
            lines.extend(_soft_wrap_words(sentence, max_words=14))
            if len(lines) >= 4:
                break
    else:
        lines.extend(_soft_wrap_words(normalized, max_words=14))

    return "\n".join(lines[:4]) if lines else normalized


def _normalize_reference_key(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9가-힣\s]+", " ", text.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized[:120]


def _contains_any(text: str, values: Tuple[str, ...]) -> bool:
    return any(value in text for value in values)


def _is_direct_reference_request(text: str) -> bool:
    return _contains_any(text, REFERENCE_DIRECT_REQUEST_TERMS)


def _should_search_reference_cards(user_text: str, assistant_text: Optional[str]) -> Tuple[bool, str]:
    normalized_user = user_text.strip().lower()
    normalized_context = f"{normalized_user}\n{(assistant_text or '').strip().lower()}".strip()
    if not normalized_user:
        return False, ""

    direct_reference_request = _is_direct_reference_request(normalized_user)
    explicit_visual = bool(REFERENCE_EXPLICIT_VISUAL_RE.search(normalized_user)) or _contains_any(
        normalized_user, ("예시", "참고", "보여줘", "보여줄", "레퍼런스", "자료")
    )
    asks_for_help = bool(REFERENCE_HELP_RE.search(normalized_user)) or _contains_any(normalized_user, REFERENCE_KR_HELP_TERMS)
    has_visual_topic = (
        bool(REFERENCE_VISUAL_RE.search(normalized_context))
        or bool(REFERENCE_SUBJECT_RE.search(normalized_context))
        or _contains_any(normalized_context, REFERENCE_KR_VISUAL_TERMS)
    )

    if direct_reference_request:
        return True, _normalize_reference_key(normalized_context or normalized_user)
    if explicit_visual and has_visual_topic:
        return True, _normalize_reference_key(normalized_context)
    if asks_for_help and has_visual_topic:
        return True, _normalize_reference_key(normalized_context)
    return False, ""


def _derive_reference_query_from_assistant(text: Optional[str]) -> str:
    normalized = (text or "").strip()
    lowered = normalized.lower()
    if not normalized:
        return ""
    if REFERENCE_CANNOT_SEARCH_RE.search(lowered):
        return normalized
    if _is_direct_reference_request(lowered):
        return normalized
    if REFERENCE_ASSISTANT_FALLBACK_RE.search(lowered) and REFERENCE_VISUAL_RE.search(lowered):
        return normalized
    return ""


def _resolve_reference_category(user_input: str, current_state_desc: str) -> Optional[str]:
    normalized = f"{user_input.strip().lower()}\n{current_state_desc.strip().lower()}".strip()
    if not normalized:
        return None

    for category, hints in REFERENCE_CATEGORY_HINTS:
        if any(hint in normalized for hint in hints):
            return category
    return None


def _is_fundamentals_reference_request(user_input: str, current_state_desc: str, topic_hint: str = "") -> bool:
    cleaned_topic_hint = topic_hint.strip()
    if cleaned_topic_hint in REFERENCE_KNOWLEDGE_BASE:
        return True

    normalized = f"{user_input.strip().lower()}\n{current_state_desc.strip().lower()}".strip()
    if not normalized:
        return False

    if _resolve_reference_category(user_input, current_state_desc):
        return True

    return bool(REFERENCE_VISUAL_RE.search(normalized)) or _contains_any(normalized, REFERENCE_KR_VISUAL_TERMS)


def get_reference_material(category: str) -> Optional[ReferenceMaterial]:
    """Return a curated reference payload when a category is known and high-confidence."""
    material = REFERENCE_KNOWLEDGE_BASE.get(category)
    if not material:
        return None

    cards: List[ReferenceCard] = []
    for card in material["cards"]:
        clone: ReferenceCard = {
            "title": card.get("title", "Reference"),
            "source_url": card["source_url"],
            "domain": card.get("domain") or _source_domain(card["source_url"]),
            "caption": card.get("caption", ""),
        }
        if card.get("image_url"):
            clone["image_url"] = card["image_url"]
        else:
            image_url = _extract_reference_image_url(card["source_url"])
            if image_url:
                clone["image_url"] = image_url
        cards.append(clone)

    return {
        "topic": material["topic"],
        "cards": cards[:MAX_REFERENCE_CARDS],
    }


def _limit_reference_material(payload: Optional[ReferenceMaterial], max_results: int) -> Optional[ReferenceMaterial]:
    if not payload or not payload.get("cards"):
        return payload

    limited_count = max(1, min(MAX_REFERENCE_CARDS, int(max_results or MAX_REFERENCE_CARDS)))
    return {
        "topic": payload.get("topic") or "Reference",
        "cards": payload["cards"][:limited_count],
    }


def search_reference_material(
    query: str,
    topic_hint: str = "",
    current_state_desc: str = "",
    direct_request: bool = False,
    max_results: int = MAX_REFERENCE_CARDS,
) -> Optional[ReferenceMaterial]:
    cleaned_query = query.strip()
    cleaned_topic_hint = topic_hint.strip()
    cleaned_state = current_state_desc.strip()
    if not cleaned_query:
        return None

    category = cleaned_topic_hint if cleaned_topic_hint in REFERENCE_KNOWLEDGE_BASE else None
    if not category:
        category = _resolve_reference_category(cleaned_query, cleaned_state)
    fundamentals_request = _is_fundamentals_reference_request(cleaned_query, cleaned_state, cleaned_topic_hint)

    if category:
        material = _limit_reference_material(get_reference_material(category), max_results)
        if material and material.get("cards"):
            return material

    web_material = _limit_reference_material(
        _search_reference_cards_web(
            cleaned_query,
            cleaned_state or None,
            allow_wikipedia=fundamentals_request,
        ),
        max_results,
    )
    if web_material and web_material.get("cards"):
        return web_material

    if (direct_request or _is_direct_reference_request(cleaned_query.lower())) and fundamentals_request:
        return _limit_reference_material(
            _fallback_reference_material_for_request(cleaned_query, cleaned_state),
            max_results,
        )

    return None


def _build_reference_tool_declaration() -> genai_types.Tool:
    return genai_types.Tool(
        function_declarations=[
            genai_types.FunctionDeclaration(
                name="search_reference_material",
                description=(
                    "Fetch 1 or 2 visual reference cards for an art coaching turn. "
                    "Use this only when a reference image or example should be shown on screen."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concise search phrase for the art concept or subject that needs a visual example.",
                        },
                        "topic_hint": {
                            "type": "string",
                            "description": (
                                "Optional known topic hint: shading_techniques, value_structure, color_theory, "
                                "composition_rules, perspective_basics, body_proportions, gesture_drawing, "
                                "edge_control, drawing_fundamentals."
                            ),
                        },
                        "current_state_desc": {
                            "type": "string",
                            "description": "Optional short canvas state or coach context to disambiguate the search.",
                        },
                        "direct_request": {
                            "type": "boolean",
                            "description": "True when the student explicitly asked to see a reference, example, or image.",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Maximum number of cards to show. Keep this between 1 and 2.",
                            "minimum": 1,
                            "maximum": 2,
                        },
                    },
                    "required": ["query"],
                },
            )
        ]
    )


def _build_reference_tool_call_prompt(user_input: str, current_state_desc: str) -> str:
    payload = {
        "student_request": user_input.strip(),
        "current_state_desc": current_state_desc.strip(),
        "direct_reference_request": _is_direct_reference_request(user_input.strip().lower()),
    }
    return f"{REFERENCE_TOOL_CALL_PROMPT}\n\nInput:\n{json.dumps(payload, ensure_ascii=False)}"


def _extract_function_calls(result: Any) -> List[Any]:
    function_calls = list(getattr(result, "function_calls", None) or [])
    if function_calls:
        return function_calls

    extracted: List[Any] = []
    for candidate in getattr(result, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            function_call = getattr(part, "function_call", None)
            if function_call is not None:
                extracted.append(function_call)
    return extracted


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _coerce_reference_max_results(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = MAX_REFERENCE_CARDS
    return max(1, min(MAX_REFERENCE_CARDS, parsed))


def _plan_reference_tool_call(user_input: str, current_state_desc: str) -> Optional[ToolCallDecision]:
    config = genai_types.GenerateContentConfig(
        tools=[_build_reference_tool_declaration()],
        temperature=0.1,
        max_output_tokens=120,
    )
    result = _generate_content_result_with_timeout(
        model=REFERENCE_MODEL_NAME,
        contents=_build_reference_tool_call_prompt(user_input, current_state_desc),
        config=config,
        timeout_seconds=REFERENCE_FUNCTION_CALL_TIMEOUT_SECONDS,
    )

    function_calls = _extract_function_calls(result)
    if not function_calls:
        planner_text = (getattr(result, "text", "") or "").strip()
        logger.info("[ReferencePlanner] no_tool text=%s", planner_text[:120] or "NO_TEXT")
        return {
            "call_needed": False,
            "tool_name": "",
            "arguments": {},
            "reason": "planner_no_tool",
            "confidence": 0.6,
            "cooldown_key": "",
        }

    function_call = function_calls[0]
    tool_name = str(getattr(function_call, "name", "") or "").strip()
    raw_args = getattr(function_call, "args", None) or {}
    args = dict(raw_args) if isinstance(raw_args, dict) or hasattr(raw_args, "items") else {}
    query = str(args.get("query") or user_input).strip()
    topic_hint = str(args.get("topic_hint") or "").strip()
    direct_request = _coerce_bool(args.get("direct_request")) or _is_direct_reference_request(user_input.strip().lower())
    max_results = _coerce_reference_max_results(args.get("max_results"))
    current_desc = str(args.get("current_state_desc") or current_state_desc).strip()

    if tool_name != "search_reference_material" or not query:
        logger.warning("[ReferencePlanner] unsupported_call name=%s", tool_name or "EMPTY")
        return None

    logger.info(
        "[ReferencePlanner] function_call name=%s query=%s topic_hint=%s direct=%s",
        tool_name,
        query,
        topic_hint,
        direct_request,
    )
    return {
        "call_needed": True,
        "tool_name": tool_name,
        "arguments": {
            "query": query,
            "topic_hint": topic_hint,
            "current_state_desc": current_desc,
            "direct_request": direct_request,
            "max_results": max_results,
        },
        "reason": "function_call_planner",
        "confidence": 0.9,
        "cooldown_key": _normalize_reference_key(topic_hint or query),
    }


def should_call_reference_tool(user_input: str, current_state_desc: str) -> ToolCallDecision:
    """Fallback rules when function calling does not trigger or is unavailable."""
    should_search, cooldown_key = _should_search_reference_cards(user_input, current_state_desc)
    if not should_search:
        return {
            "call_needed": False,
            "tool_name": "",
            "arguments": {},
            "reason": "no_visual_reference_needed",
            "confidence": 0.0,
            "cooldown_key": "",
        }

    direct_reference_request = _is_direct_reference_request(user_input.strip().lower())
    category = _resolve_reference_category(user_input, current_state_desc)
    if category:
        return {
            "call_needed": True,
            "tool_name": "search_reference_material",
            "arguments": {
                "query": user_input.strip(),
                "topic_hint": category,
                "current_state_desc": current_state_desc.strip(),
                "direct_request": direct_reference_request,
                "max_results": MAX_REFERENCE_CARDS,
            },
            "reason": "direct_reference_request_kb" if direct_reference_request else "knowledge_base_match",
            "confidence": 0.9,
            "cooldown_key": cooldown_key or category,
        }

    return {
        "call_needed": True,
        "tool_name": "search_reference_material",
        "arguments": {
            "query": user_input.strip(),
            "current_state_desc": current_state_desc.strip(),
            "direct_request": direct_reference_request,
            "max_results": MAX_REFERENCE_CARDS,
        },
        "reason": "direct_reference_request_web" if direct_reference_request else "knowledge_base_miss_web_fallback",
        "confidence": 0.65 if direct_reference_request else 0.55,
        "cooldown_key": cooldown_key,
    }


def _build_reference_search_prompt(user_text: str, assistant_text: Optional[str]) -> str:
    payload = {
        "student_request": user_text.strip(),
        "coach_reply": (assistant_text or "").strip(),
        "goal": "Find 1-2 visual references only if they help explain a painting or drawing fundamental more clearly.",
    }
    return f"{REFERENCE_SEARCH_PROMPT}\n\nInput:\n{json.dumps(payload, ensure_ascii=False)}"


def _source_domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def _is_excluded_reference_url(url: str) -> bool:
    lowered = url.lower()
    if lowered.endswith((".pdf", ".zip")):
        return True
    domain = _source_domain(url)
    return any(domain == blocked or domain.endswith(f".{blocked}") for blocked in REFERENCE_EXCLUDED_DOMAINS)


def _is_wikipedia_reference_url(url: str) -> bool:
    domain = _source_domain(url)
    return domain == "en.wikipedia.org" or domain.endswith(".wikipedia.org")


def _extract_grounded_reference_cards(result: Any, *, allow_wikipedia: bool = True) -> List[Dict[str, str]]:
    cards: List[Dict[str, str]] = []
    seen_urls = set()
    candidates = getattr(result, "candidates", None) or []
    if not candidates:
        return cards

    grounding_metadata = getattr(candidates[0], "grounding_metadata", None)
    grounding_chunks = getattr(grounding_metadata, "grounding_chunks", None) or []
    for chunk in grounding_chunks:
        web = getattr(chunk, "web", None)
        image = getattr(chunk, "image", None)

        url = ""
        title = ""
        image_url = ""
        domain = ""

        if image and getattr(image, "source_uri", None):
            url = str(image.source_uri).strip()
            title = str(getattr(image, "title", "") or "").strip()
            image_url = str(getattr(image, "image_uri", "") or "").strip()
            domain = str(getattr(image, "domain", "") or "").strip()
        elif web and getattr(web, "uri", None):
            url = str(web.uri).strip()
            title = str(getattr(web, "title", "") or "").strip()
            domain = str(getattr(web, "domain", "") or "").strip()

        if (
            not url
            or not url.startswith("http")
            or url in seen_urls
            or _is_excluded_reference_url(url)
            or (not allow_wikipedia and _is_wikipedia_reference_url(url))
        ):
            continue

        seen_urls.add(url)
        cards.append(
            {
                "title": title or _source_domain(url) or "Reference",
                "source_url": url,
                "domain": domain or _source_domain(url),
                "image_url": image_url,
            }
        )
        if len(cards) == MAX_REFERENCE_CARDS:
            break

    return cards


def _extract_reference_image_url(source_url: str) -> Optional[str]:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; LiveArtCoach/1.0; +https://cloud.google.com/run)"
    }
    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=REFERENCE_PREVIEW_FETCH_TIMEOUT_SECONDS,
            headers=headers,
        ) as http:
            response = http.get(source_url)
    except Exception:
        return None

    content_type = response.headers.get("content-type", "").lower()
    if "text/html" not in content_type:
        return None

    html = response.text[:REFERENCE_PREVIEW_MAX_BYTES]
    match = re.search(
        r'<meta[^>]+(?:property|name)=["\'](?:og:image|twitter:image)["\'][^>]+content=["\']([^"\']+)["\']',
        html,
        flags=re.IGNORECASE,
    )
    if not match:
        return None

    image_url = unescape(match.group(1).strip())
    if not image_url:
        return None
    return urljoin(str(response.url), image_url)


def _search_reference_cards_web(
    user_text: str,
    assistant_text: Optional[str],
    *,
    allow_wikipedia: bool = True,
) -> Optional[ReferenceMaterial]:
    config = genai_types.GenerateContentConfig(
        tools=[genai_types.Tool(google_search=genai_types.GoogleSearch())],
        temperature=0.2,
        max_output_tokens=180,
    )
    result = _generate_content_result_with_timeout(
        model=REFERENCE_MODEL_NAME,
        contents=_build_reference_search_prompt(user_text, assistant_text),
        config=config,
        timeout_seconds=REFERENCE_SEARCH_TIMEOUT_SECONDS,
    )

    raw_text = getattr(result, "text", "") or "{}"
    try:
        parsed = _extract_json_object(raw_text)
    except Exception:
        parsed = {}

    cards = _extract_grounded_reference_cards(result, allow_wikipedia=allow_wikipedia)
    if not cards:
        return None

    topic = str(parsed.get("topic") or "").strip()
    caption = str(parsed.get("caption") or "").strip()

    for index, card in enumerate(cards):
        if not card.get("image_url"):
            image_url = _extract_reference_image_url(card["source_url"])
            if image_url:
                card["image_url"] = image_url
        if caption and index == 0:
            card["caption"] = caption

    return {
        "topic": topic or "Reference",
        "cards": cards,
    }


def _fallback_reference_material_for_request(user_text: str, current_state_desc: str) -> ReferenceMaterial:
    category = _resolve_reference_category(user_text, current_state_desc)
    if category:
        material = get_reference_material(category)
        if material:
            return material

    material = get_reference_material("drawing_fundamentals")
    if material:
        return material

    return {
        "topic": "Reference",
        "cards": [
            {
                "title": "Drawing",
                "source_url": "https://en.wikipedia.org/wiki/Drawing",
                "domain": "en.wikipedia.org",
                "caption": "I could not find a better match instantly, so here is a broad fundamentals reference.",
            }
        ],
    }


def _default_scene_guidance(scene_type: str) -> str:
    if scene_type == "real_world_dominant":
        return "Point the camera at the artwork, not yourself."
    if scene_type == "mixed_scene":
        return "Move closer so the artwork fills most of the frame."
    if scene_type == "unclear":
        return "Show the drawing more clearly before coaching."
    return ""


def _normalize_scene_analysis(raw: Dict[str, Any]) -> SceneAnalysis:
    scene_type = str(raw.get("scene_type") or "unclear").strip().lower()
    if scene_type not in {"artwork_dominant", "mixed_scene", "real_world_dominant", "unclear"}:
        scene_type = "unclear"

    try:
        confidence = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    artwork_present = bool(raw.get("artwork_present", False))
    coaching_ready = bool(raw.get("coaching_ready", False))
    if scene_type != "artwork_dominant" or confidence < SCENE_READY_CONFIDENCE:
        coaching_ready = False

    reason = str(raw.get("reason") or "").strip()[:120]
    guidance = str(raw.get("guidance") or "").strip()[:160] or _default_scene_guidance(scene_type)

    return {
        "scene_type": scene_type,  # type: ignore[return-value]
        "artwork_present": artwork_present,
        "coaching_ready": coaching_ready,
        "confidence": confidence,
        "reason": reason,
        "guidance": guidance,
    }


def _analyze_scene_frame(image_bytes: bytes, mime_type: str) -> SceneAnalysis:
    config = genai_types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.1,
        max_output_tokens=180,
    )
    image_part = genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    result = _generate_content_result_with_timeout(
        model=SCENE_ANALYSIS_MODEL_NAME,
        contents=[SCENE_ANALYSIS_PROMPT, image_part],
        config=config,
        timeout_seconds=SCENE_ANALYSIS_TIMEOUT_SECONDS,
    )
    raw_text = getattr(result, "text", "") or "{}"
    try:
        parsed = _extract_json_object(raw_text)
    except Exception:
        parsed = {}
    return _normalize_scene_analysis(parsed)


@dataclass
class GateDecision:
    should_emit: bool
    pending_user_query: bool
    user_initiated: bool
    cooldown_active: bool
    reason: str
    force_fallback_reply: bool = False


class LiveProxySession:
    def __init__(self, websocket: WebSocket):
        self.websocket = websocket
        self.live_context = None
        self.live_session = None
        self.receiver_task: Optional[asyncio.Task] = None
        self.audio_watchdog_task: Optional[asyncio.Task] = None
        self.reply_watchdog_task: Optional[asyncio.Task] = None
        self.reference_task: Optional[asyncio.Task] = None
        self.reference_wait_task: Optional[asyncio.Task] = None
        self.started = False
        self.audio_output_enabled = True
        self.session_mode: Literal["VOICE", "TEXT"] = "VOICE"
        self.audio_strategy: Literal["native", "text_tts"] = "native"
        self.voice_name = LIVE_VOICE_NAME

        self.intervention_mode = False
        self.talk_frequency = "Normal"
        self.cooldown_seconds = 10
        self.last_intervention_ts = 0.0
        self.pending_user_query = False
        self.pending_user_query_ts = 0.0
        self.last_user_audio_ts = 0.0
        self.last_user_text_ts = 0.0
        self.last_reply_ts = 0.0
        self.last_forced_fallback_ts = 0.0
        self.last_user_language = "en"
        self.last_forwarded_voice_transcript = ""
        self.last_forwarded_voice_transcript_ts = 0.0
        self.last_input_transcript = ""
        self.last_input_transcript_ts = 0.0
        self.last_assistant_text_sent = ""
        self.last_assistant_text_sent_ts = 0.0
        self.user_active_window_sec = 6.0
        self.pending_reference_query = ""
        self.pending_reference_query_source = ""
        self.last_reference_key = ""
        self.last_reference_ts = 0.0
        self.reference_task_key = ""
        self.reference_task_source = ""
        self.latest_scene_analysis: Optional[SceneAnalysis] = None
        self.last_scene_analysis_ts = 0.0
        self.last_scene_status_key = ""

        self.frames_sent = 0
        self.audio_chunks_sent = 0
        self.interventions_count = 0
        self.text_responses_sent = 0
        self.audio_responses_sent = 0

    async def _send_error(self, message: str) -> None:
        with suppress(Exception):
            await self.websocket.send_json({"type": "error", "message": message})

    def _update_last_user_language(self, text: str) -> None:
        if not text.strip():
            return
        self.last_user_language = "ko" if _looks_like_korean(text) else "en"

    def _cancel_reply_watchdog(self) -> None:
        current_task = asyncio.current_task()
        if (
            self.reply_watchdog_task is not None
            and not self.reply_watchdog_task.done()
            and self.reply_watchdog_task is not current_task
        ):
            self.reply_watchdog_task.cancel()
        self.reply_watchdog_task = None

    def _arm_reply_watchdog(self) -> None:
        self._cancel_reply_watchdog()
        self.reply_watchdog_task = asyncio.create_task(self._ensure_user_reply())

    def set_mode(self, mode: str) -> Literal["VOICE", "TEXT"]:
        normalized = mode.strip().upper()
        if normalized not in {"VOICE", "TEXT"}:
            raise ValueError("mode must be VOICE or TEXT")
        self.session_mode = normalized
        logger.info("[Live] session_mode=%s", self.session_mode)
        return self.session_mode

    def set_voice_name(self, voice_name: str) -> str:
        normalized = voice_name.strip()
        if normalized not in SUPPORTED_VOICE_NAMES:
            raise ValueError("voice_name is not supported")
        self.voice_name = normalized
        logger.info("[Live] voice_name=%s", self.voice_name)
        return self.voice_name

    def _parse_tutor_options(self, tutor: Dict[str, Any]) -> Tuple[bool, str, int]:
        raw_mode = tutor.get("intervention_mode", True)
        if isinstance(raw_mode, bool):
            intervention_mode = raw_mode
        else:
            intervention_mode = str(raw_mode).strip().lower() not in {"false", "0", "off", "no"}

        talk_frequency = str(tutor.get("talk_frequency", "Normal")).strip().title()
        if talk_frequency not in {"Sparse", "Normal"}:
            talk_frequency = "Normal"

        cooldown_seconds = 20 if talk_frequency == "Sparse" else 15
        return intervention_mode, talk_frequency, cooldown_seconds

    def _mark_user_query(self, at_ts: Optional[float] = None) -> None:
        ts = at_ts if at_ts is not None else time.monotonic()
        self.pending_user_query = True
        self.pending_user_query_ts = ts

    def _has_pending_user_query(self) -> bool:
        return self.pending_user_query

    def _is_user_initiated(self) -> bool:
        now = time.monotonic()
        return (
            (now - self.last_user_audio_ts) < self.user_active_window_sec
            or (now - self.last_user_text_ts) < self.user_active_window_sec
        )

    def _is_cooldown_active(self) -> bool:
        if not self.intervention_mode or self.last_intervention_ts <= 0:
            return False
        return (time.monotonic() - self.last_intervention_ts) < self.cooldown_seconds

    def _should_emit_turn(self, text: Optional[str], has_audio: bool) -> GateDecision:
        normalized = (text or "").strip()
        silent_token = _is_silent_token(normalized)
        deliverable = ((bool(normalized) and not silent_token) or has_audio)
        cooldown_active = self._is_cooldown_active()
        pending_user_query = self._has_pending_user_query()
        user_initiated = self._is_user_initiated()

        if pending_user_query or user_initiated:
            decision = GateDecision(
                should_emit=True,
                pending_user_query=pending_user_query,
                user_initiated=user_initiated,
                cooldown_active=cooldown_active,
                reason="BYPASS:user_initiated",
                force_fallback_reply=not deliverable,
            )
        elif self.intervention_mode:
            if cooldown_active:
                decision = GateDecision(
                    should_emit=False,
                    pending_user_query=pending_user_query,
                    user_initiated=user_initiated,
                    cooldown_active=cooldown_active,
                    reason="SUPPRESS:cooldown",
                )
            elif silent_token:
                decision = GateDecision(
                    should_emit=False,
                    pending_user_query=pending_user_query,
                    user_initiated=user_initiated,
                    cooldown_active=cooldown_active,
                    reason="SUPPRESS:[SILENT]",
                )
            else:
                decision = GateDecision(
                    should_emit=deliverable,
                    pending_user_query=pending_user_query,
                    user_initiated=user_initiated,
                    cooldown_active=cooldown_active,
                    reason="ALLOW:proactive" if deliverable else "SUPPRESS:empty",
                )
        else:
            if silent_token:
                decision = GateDecision(
                    should_emit=False,
                    pending_user_query=pending_user_query,
                    user_initiated=user_initiated,
                    cooldown_active=cooldown_active,
                    reason="SUPPRESS:passive_silent",
                )
            else:
                decision = GateDecision(
                    should_emit=deliverable,
                    pending_user_query=pending_user_query,
                    user_initiated=user_initiated,
                    cooldown_active=cooldown_active,
                    reason="ALLOW:passive" if deliverable else "SUPPRESS:passive_empty",
                )

        logger.info(
            "[Gate] pending=%s initiated=%s cooldown=%s intervention_mode=%s talk_frequency=%s mode=%s -> %s",
            decision.pending_user_query,
            decision.user_initiated,
            decision.cooldown_active,
            self.intervention_mode,
            self.talk_frequency,
            self.session_mode,
            decision.reason,
        )
        return decision

    def _forced_user_reply_fallback(self) -> str:
        return "Yes, I can hear you. Tell me the part that feels stuck one more time."

    def _non_artwork_scene_reply(self) -> str:
        guidance = "Point the camera at the drawing and ask again."
        if self.latest_scene_analysis and self.latest_scene_analysis.get("guidance"):
            guidance = str(self.latest_scene_analysis["guidance"]).strip()
        return f"I can hear you. Right now I mainly see the real scene, not the artwork. {guidance}"

    def _actual_audio_strategy(self) -> str:
        if self.session_mode == "VOICE" and self.audio_output_enabled and self.audio_strategy == "native":
            return "native"
        return "text_tts"

    def _should_send_assistant_text(self, text: str) -> bool:
        now = time.monotonic()
        if (
            self.last_assistant_text_sent
            and (now - self.last_assistant_text_sent_ts) < 6.0
            and _texts_roughly_match(text, self.last_assistant_text_sent)
        ):
            logger.info("[Live] duplicate_assistant_text_suppressed")
            return False
        self.last_assistant_text_sent = text
        self.last_assistant_text_sent_ts = now
        return True

    def _live_audio_transcription_kwargs(self) -> Dict[str, Any]:
        if self.session_mode != "VOICE" or self.audio_strategy != "native":
            return {}
        return {
            "input_audio_transcription": {},
            "output_audio_transcription": {},
        }

    def _reference_source_priority(self, source: str) -> int:
        priorities = {
            "assistant": 1,
            "assistant_fallback": 1,
            "input_transcription": 3,
            "voice_transcript": 4,
            "text": 4,
        }
        return priorities.get(source, 0)

    def _remember_reference_query(self, text: str, source: str = "assistant") -> None:
        if not ENABLE_REFERENCE_CARDS:
            return
        cleaned = text.strip()
        if cleaned:
            current_priority = self._reference_source_priority(self.pending_reference_query_source)
            incoming_priority = self._reference_source_priority(source)
            if self.pending_reference_query and incoming_priority < current_priority:
                return
            self.pending_reference_query = cleaned
            self.pending_reference_query_source = source

    async def handle_voice_transcript(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._update_last_user_language(cleaned)
        logger.info("[VoiceTranscript] stored text=%s", cleaned[:160])
        if ENABLE_REFERENCE_CARDS:
            self._remember_reference_query(cleaned, source="voice_transcript")
            self._cancel_reference_wait_task()
            should_search, _ = _should_search_reference_cards(cleaned, "")
            if should_search:
                self._maybe_schedule_reference_search(cleaned, "", source="voice_transcript")

        if not self.started or not self.live_session or self.session_mode != "VOICE":
            return

        now = time.monotonic()
        if (
            cleaned == self.last_forwarded_voice_transcript
            and (now - self.last_forwarded_voice_transcript_ts) < 3.0
        ):
            logger.info("[Live] voice_transcript_skipped duplicate=true")
            return
        if (
            self.last_input_transcript
            and (now - self.last_input_transcript_ts) < 4.0
            and _texts_roughly_match(cleaned, self.last_input_transcript)
        ):
            logger.info("[Live] voice_transcript_skipped model_input_match=true")
            return

        if not self.audio_output_enabled:
            self.last_forwarded_voice_transcript = cleaned
            self.last_forwarded_voice_transcript_ts = now
            logger.info("[Live] voice_transcript_forwarded_as_text fallback_session=true")
            await self.send_text(LiveTextMessage(type="text", text=cleaned))
            return

        recent_audio = self.audio_chunks_sent > 0 and (now - self.last_user_audio_ts) < 2.0
        if recent_audio:
            logger.info("[Live] voice_transcript_observed recent_audio=true")
            return

        self.last_forwarded_voice_transcript = cleaned
        self.last_forwarded_voice_transcript_ts = now
        logger.info("[Live] voice_transcript_forwarded_as_text")
        await self.send_text(LiveTextMessage(type="text", text=cleaned))

    def _cancel_reference_wait_task(self) -> None:
        if self.reference_wait_task is not None and not self.reference_wait_task.done():
            self.reference_wait_task.cancel()
        self.reference_wait_task = None

    def _cancel_reference_task(self, reason: str) -> None:
        if self.reference_task is not None and not self.reference_task.done():
            self.reference_task.cancel()
            logger.info("[Reference] cancelled inflight task reason=%s", reason)
        self.reference_task = None
        self.reference_task_key = ""
        self.reference_task_source = ""

    def _can_search_reference(self, topic_key: str, bypass_cooldown: bool = False) -> bool:
        now = time.monotonic()
        if bypass_cooldown:
            return True
        if self.last_reference_ts and (now - self.last_reference_ts) < REFERENCE_SEARCH_COOLDOWN_SECONDS:
            return False
        if (
            topic_key
            and self.last_reference_key == topic_key
            and self.last_reference_ts
            and (now - self.last_reference_ts) < REFERENCE_REPEAT_TOPIC_SECONDS
        ):
            return False
        return True

    async def _defer_assistant_reference_search(
        self,
        user_text: str,
        assistant_text: Optional[str],
        delay_seconds: float = 1.0,
    ) -> None:
        if not ENABLE_REFERENCE_CARDS:
            self.reference_wait_task = None
            return
        try:
            await asyncio.sleep(delay_seconds)
            self._maybe_schedule_reference_search(user_text, assistant_text, source="assistant_fallback")
        except asyncio.CancelledError:
            raise
        finally:
            self.reference_wait_task = None

    async def _emit_scene_status(self, analysis: SceneAnalysis) -> None:
        status_key = f"{analysis['scene_type']}:{analysis['coaching_ready']}:{analysis['guidance']}"
        if status_key == self.last_scene_status_key:
            return
        self.last_scene_status_key = status_key
        await self.websocket.send_json(
            {
                "type": "scene_status",
                "scene_type": analysis["scene_type"],
                "coaching_ready": analysis["coaching_ready"],
                "confidence": analysis["confidence"],
                "guidance": analysis["guidance"],
                "reason": analysis["reason"],
            }
        )

    async def _check_scene_gate(self, image_bytes: bytes, mime_type: str) -> bool:
        now = time.monotonic()
        if (
            self.latest_scene_analysis is None
            or (now - self.last_scene_analysis_ts) >= SCENE_ANALYSIS_INTERVAL_SECONDS
        ):
            try:
                analysis = await asyncio.to_thread(_analyze_scene_frame, image_bytes, mime_type)
                self.latest_scene_analysis = analysis
                self.last_scene_analysis_ts = now
                await self._emit_scene_status(analysis)
                logger.info(
                    "[Scene] type=%s ready=%s confidence=%.2f guidance=%s",
                    analysis["scene_type"],
                    analysis["coaching_ready"],
                    analysis["confidence"],
                    analysis["guidance"],
                )
            except TimeoutError:
                logger.warning("[Scene] analysis timeout; allowing frame through")
                return True
            except Exception:
                logger.exception("scene_analysis_failed")
                return True

        if not self.latest_scene_analysis:
            return True

        if not self.latest_scene_analysis["coaching_ready"]:
            logger.info(
                "[Scene] frame_blocked type=%s confidence=%.2f",
                self.latest_scene_analysis["scene_type"],
                self.latest_scene_analysis["confidence"],
            )
            return False
        return True

    async def _send_reference_cards(self, decision: ToolCallDecision) -> None:
        if not ENABLE_REFERENCE_CARDS:
            self.reference_task = None
            self.reference_task_key = ""
            self.reference_task_source = ""
            return
        try:
            tool_name = decision["tool_name"]
            arguments = decision["arguments"]
            reason = decision["reason"]
            query_text = str(arguments.get("query") or arguments.get("user_input") or "")
            direct_request = _coerce_bool(arguments.get("direct_request")) or _is_direct_reference_request(
                query_text.strip().lower()
            )
            payload: Optional[ReferenceMaterial]
            if tool_name == "search_reference_material":
                payload = await asyncio.to_thread(
                    search_reference_material,
                    query_text,
                    str(arguments.get("topic_hint") or ""),
                    str(arguments.get("current_state_desc") or ""),
                    direct_request,
                    _coerce_reference_max_results(arguments.get("max_results")),
                )
            elif tool_name == "get_reference_material":
                payload = await asyncio.to_thread(get_reference_material, str(arguments.get("category") or ""))
            elif tool_name == "search_reference_cards_web":
                payload = await asyncio.to_thread(
                    _search_reference_cards_web,
                    str(arguments.get("user_input") or ""),
                    str(arguments.get("current_state_desc") or ""),
                    allow_wikipedia=True,
                )
            else:
                logger.info("[Reference] unsupported_tool=%s", tool_name)
                return

            if not payload or not payload.get("cards"):
                allow_generic_fallback = _is_fundamentals_reference_request(
                    query_text,
                    str(arguments.get("current_state_desc") or ""),
                    str(arguments.get("topic_hint") or ""),
                )
                if (direct_request or reason.startswith("direct_reference_request")) and allow_generic_fallback:
                    payload = await asyncio.to_thread(
                        _fallback_reference_material_for_request,
                        query_text,
                        str(arguments.get("current_state_desc") or ""),
                    )
                    logger.info("[Reference] fallback_card_used reason=%s", reason)
                elif direct_request or reason.startswith("direct_reference_request"):
                    await self.websocket.send_json(
                        {
                            "type": "warn",
                            "message": "No clean reference card found for that exact subject yet. Try a more specific pose or angle.",
                        }
                    )
                    logger.info("[Reference] no_subject_cards query=%s", query_text[:160])
                    return
                else:
                    logger.info("[Reference] no_cards tool=%s", tool_name)
                    return

            self.last_reference_ts = time.monotonic()
            self.last_reference_key = decision["cooldown_key"]
            await self.websocket.send_json(
                {
                    "type": "reference_cards",
                    "topic": payload.get("topic") or "Reference",
                    "cards": payload["cards"],
                }
            )
            if direct_request or reason.startswith("direct_reference_request"):
                await self.websocket.send_json(
                    {
                        "type": "assistant",
                        "text": "I put a reference on screen for this.",
                    }
                )
            logger.info(
                "[Reference] sent cards=%d topic=%s tool=%s reason=%s",
                len(payload["cards"]),
                payload.get("topic") or "",
                tool_name,
                reason,
            )
        except TimeoutError:
            logger.warning("[Reference] search timeout")
        except Exception:
            logger.exception("reference_search_failed")
        finally:
            self.reference_task = None
            self.reference_task_key = ""
            self.reference_task_source = ""

    def _maybe_schedule_reference_search(
        self,
        user_text: str,
        assistant_text: Optional[str],
        *,
        source: str = "assistant",
    ) -> None:
        if not ENABLE_REFERENCE_CARDS:
            return
        decision_source = "function_call"
        try:
            planner_decision = _plan_reference_tool_call(user_text, assistant_text or "")
        except TimeoutError:
            logger.warning("[ReferencePlanner] timeout")
            planner_decision = None
        except Exception:
            logger.exception("reference_planner_failed")
            planner_decision = None

        if planner_decision and planner_decision["call_needed"]:
            decision = planner_decision
        else:
            decision = should_call_reference_tool(user_text, assistant_text or "")
            decision_source = "rules_fallback"

        if not decision["call_needed"]:
            logger.info(
                "[Reference] skipped source=%s reason=%s",
                decision_source,
                decision["reason"],
            )
            return
        cooldown_key = decision["cooldown_key"] or _normalize_reference_key(user_text)
        decision["cooldown_key"] = cooldown_key
        bypass_cooldown = _coerce_bool(decision["arguments"].get("direct_request")) or decision["reason"].startswith(
            "direct_reference_request"
        )
        incoming_priority = self._reference_source_priority(source)
        current_priority = self._reference_source_priority(self.reference_task_source)
        if self.reference_task is not None and not self.reference_task.done():
            if incoming_priority > current_priority or (
                incoming_priority == current_priority
                and source in {"voice_transcript", "text", "input_transcription"}
                and cooldown_key != self.reference_task_key
            ):
                self._cancel_reference_task(reason=f"override:{source}")
            else:
                logger.info(
                    "[Reference] skipped inflight current_source=%s new_source=%s topic=%s",
                    self.reference_task_source or "unknown",
                    source,
                    cooldown_key,
                )
                return
        if not self._can_search_reference(cooldown_key, bypass_cooldown=bypass_cooldown):
            logger.info("[Reference] skipped cooldown_or_inflight topic=%s", cooldown_key)
            return
        logger.info(
            "[Reference] decision source=%s input_source=%s tool=%s reason=%s confidence=%.2f topic=%s",
            decision_source,
            source,
            decision["tool_name"],
            decision["reason"],
            decision["confidence"],
            cooldown_key,
        )
        self.reference_task_key = cooldown_key
        self.reference_task_source = source
        self.reference_task = asyncio.create_task(self._send_reference_cards(decision))

    async def _audio_input_watchdog(self) -> None:
        await asyncio.sleep(8.0)
        if not self.started or self.session_mode != "VOICE":
            return
        if self.audio_chunks_sent > 0:
            return
        logger.info("[Live] No audio chunks received yet after session start.")

    async def _ensure_user_reply(self) -> None:
        try:
            while self.started and self.pending_user_query:
                latest_input_ts = max(self.last_user_audio_ts, self.last_user_text_ts)
                if latest_input_ts <= 0:
                    return
                quiet_for = time.monotonic() - latest_input_ts
                if quiet_for < 4.0:
                    await asyncio.sleep(min(0.75, 4.0 - quiet_for))
                    continue
                if self.last_reply_ts >= latest_input_ts:
                    return
                now = time.monotonic()
                if self.last_reply_ts > 0 and (now - self.last_reply_ts) < 6.0:
                    logger.info("[Live] reply_watchdog_suppressed recent_reply=true")
                    return
                if self.last_forced_fallback_ts > 0 and (now - self.last_forced_fallback_ts) < 8.0:
                    logger.info("[Live] reply_watchdog_suppressed recent_forced_fallback=true")
                    return
                fallback_text = self._forced_user_reply_fallback()
                await self.websocket.send_json({"type": "assistant", "text": fallback_text})
                self.text_responses_sent += 1
                self.last_forced_fallback_ts = time.monotonic()
                self._mark_reply_delivered(proactive_intervention=False, clear_user_query=True)
                logger.info("[Live] reply_watchdog_fallback_sent")
                return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("reply_watchdog_failed")
        finally:
            self.reply_watchdog_task = None

    def _mark_reply_delivered(self, proactive_intervention: bool, clear_user_query: bool) -> None:
        self.last_reply_ts = time.monotonic()
        self._cancel_reply_watchdog()
        if proactive_intervention:
            self.last_intervention_ts = time.monotonic()
            self.interventions_count += 1
        if clear_user_query:
            self.pending_user_query = False
            self.pending_user_query_ts = 0.0
            self.last_user_audio_ts = 0.0
            self.last_user_text_ts = 0.0

    def _collect_turn_output(
        self, turn_messages: List[genai_types.LiveServerMessage]
    ) -> Tuple[Optional[str], List[Tuple[bytes, str]]]:
        text_parts: List[str] = []
        audio_parts: List[Tuple[bytes, str]] = []

        for message in turn_messages:
            text = _extract_live_text(message)
            if text:
                cleaned = text.strip()
                if cleaned and cleaned not in text_parts:
                    text_parts.append(cleaned)
            audio_parts.extend(_extract_live_audio_parts(message))

        combined_text = "\n".join(text_parts).strip() if text_parts else None
        return combined_text, audio_parts

    async def start(self, start_msg: LiveStartMessage) -> None:
        if self.started:
            raise ValueError("Live session is already started")

        self.set_mode(start_msg.mode)
        self.audio_strategy = start_msg.audio_strategy or ("native" if self.session_mode == "VOICE" else "text_tts")
        if start_msg.voice_name:
            self.set_voice_name(start_msg.voice_name)
        self.intervention_mode, self.talk_frequency, self.cooldown_seconds = self._parse_tutor_options(start_msg.tutor)
        self.frames_sent = 0
        self.audio_chunks_sent = 0
        self.interventions_count = 0
        self.text_responses_sent = 0
        self.audio_responses_sent = 0
        self.last_reply_ts = 0.0
        self.last_forced_fallback_ts = 0.0
        self.last_user_language = "en"
        self.pending_user_query = False
        self.pending_user_query_ts = 0.0
        self.last_user_audio_ts = 0.0
        self.last_user_text_ts = 0.0
        self.last_input_transcript = ""
        self.last_input_transcript_ts = 0.0
        self.last_assistant_text_sent = ""
        self.last_assistant_text_sent_ts = 0.0
        self.pending_reference_query = ""
        self.pending_reference_query_source = ""
        self.reference_task_key = ""
        self.reference_task_source = ""
        self.latest_scene_analysis = None
        self.last_scene_analysis_ts = 0.0
        self.last_scene_status_key = ""

        client_id = start_msg.client_id.strip() if start_msg.client_id else None
        if start_msg.user_utterance == SESSION_GREETING_UTTERANCE:
            decision = RouterDecision(
                level="Intermediate",
                confidence=0.3,
                signals=["session_start"],
                style={"tone": "warm-direct", "jargon": "low", "reasoning": "brief-rationale"},
            )
        else:
            coach_payload = CoachRequest(user_utterance=start_msg.user_utterance, context=start_msg.context)
            decision = await asyncio.to_thread(route_user_level, coach_payload, client_id)
        default_system_instruction = _build_live_system_instruction(decision)
        final_system_instruction = default_system_instruction

        custom_system_instruction = (start_msg.system_instruction or "").strip()
        if custom_system_instruction:
            try:
                original_length = len(custom_system_instruction)
                if original_length >= MAX_SYSTEM_INSTRUCTION_CHARS:
                    logger.warning(
                        "[Live] Custom system instruction too long (chars=%d). Truncating to %d.",
                        original_length,
                        MAX_SYSTEM_INSTRUCTION_CHARS,
                    )
                    custom_system_instruction = custom_system_instruction[:MAX_SYSTEM_INSTRUCTION_CHARS]
                final_system_instruction = custom_system_instruction
                logger.info("[Live] Using custom system instruction (chars=%d)", len(final_system_instruction))
            except Exception:
                logger.exception("[Live] Failed to use custom system instruction; falling back to default.")
                final_system_instruction = default_system_instruction
                logger.info("[Live] Using default system instruction")
        else:
            logger.info("[Live] Using default system instruction")

        final_system_instruction = (
            f"{final_system_instruction}\n\n"
            f"{ENGLISH_ONLY_RULE}\n\n"
            f"{_build_handsfree_policy(self.intervention_mode, self.talk_frequency, self.cooldown_seconds)}"
        )

        if self.session_mode == "VOICE" and self.audio_strategy == "native":
            final_system_instruction = f"{final_system_instruction}\n\n{VOICE_STYLE_BLOCK}"
            logger.info("[VoiceStyle] enabled")

        temperature = 0.5 if self.session_mode == "VOICE" else 0.4
        max_output_tokens = 180 if self.session_mode == "VOICE" else 220
        speech_config = None
        if self.audio_strategy == "native":
            speech_config_kwargs: Dict[str, Any] = {
                "voice_config": genai_types.VoiceConfig(
                    prebuilt_voice_config=genai_types.PrebuiltVoiceConfig(
                        voice_name=self.voice_name,
                    )
                )
            }
            if LIVE_LANGUAGE_CODE:
                speech_config_kwargs["language_code"] = LIVE_LANGUAGE_CODE
            speech_config = genai_types.SpeechConfig(**speech_config_kwargs)
            logger.info("[Live] speech_config language=%s voice=%s", LIVE_LANGUAGE_CODE or "auto", self.voice_name)
        logger.info("[Live] audio_strategy=%s client_platform=%s", self.audio_strategy, start_msg.client_platform or "unknown")
        live_tools = [genai_types.Tool(google_search=genai_types.GoogleSearch())] if ENABLE_LIVE_GOOGLE_SEARCH else None
        logger.info("[Live] google_search_enabled=%s", ENABLE_LIVE_GOOGLE_SEARCH)

        config_kwargs: Dict[str, Any] = {
            "response_modalities": ["AUDIO", "TEXT"],
            "system_instruction": final_system_instruction,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if speech_config is not None:
            config_kwargs["speech_config"] = speech_config
        config_kwargs.update(self._live_audio_transcription_kwargs())
        if live_tools:
            config_kwargs["tools"] = live_tools
        config = genai_types.LiveConnectConfig(
            **config_kwargs,
        )

        text_only_config_kwargs: Dict[str, Any] = {
            "response_modalities": ["TEXT"],
            "system_instruction": final_system_instruction,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if live_tools:
            text_only_config_kwargs["tools"] = live_tools
        text_only_config = genai_types.LiveConnectConfig(
            **text_only_config_kwargs,
        )

        no_tool_config_kwargs: Dict[str, Any] = {
            "response_modalities": ["AUDIO", "TEXT"],
            "system_instruction": final_system_instruction,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            **self._live_audio_transcription_kwargs(),
        }
        if speech_config is not None:
            no_tool_config_kwargs["speech_config"] = speech_config
        no_tool_config = genai_types.LiveConnectConfig(**no_tool_config_kwargs)
        no_tool_text_only_config = genai_types.LiveConnectConfig(
            response_modalities=["TEXT"],
            system_instruction=final_system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        if self.audio_strategy == "text_tts":
            logger.info("[Live] Using text_tts strategy; skipping native audio session setup.")
            chosen_text_config = no_tool_text_only_config if not live_tools else text_only_config
            self.live_context = client.aio.live.connect(
                model=LIVE_TEXT_FALLBACK_MODEL_NAME, config=chosen_text_config
            )
            self.live_session = await self.live_context.__aenter__()
            self.audio_output_enabled = False
        else:
            try:
                self.live_context = client.aio.live.connect(model=LIVE_MODEL_NAME, config=config)
                self.live_session = await self.live_context.__aenter__()
                self.audio_output_enabled = True
            except Exception:
                logger.warning(
                    "[Live] AUDIO+TEXT with current tool config unavailable; trying fallback response configuration."
                )
                try:
                    self.live_context = client.aio.live.connect(model=LIVE_MODEL_NAME, config=text_only_config)
                    self.live_session = await self.live_context.__aenter__()
                    self.audio_output_enabled = False
                except Exception:
                    if live_tools:
                        logger.warning("[Live] Retrying without google_search tool support on current live model.")
                        try:
                            self.live_context = client.aio.live.connect(model=LIVE_MODEL_NAME, config=no_tool_config)
                            self.live_session = await self.live_context.__aenter__()
                            self.audio_output_enabled = True
                        except Exception:
                            logger.warning("[Live] AUDIO+TEXT no-tool fallback unavailable; trying TEXT-only without tools.")
                            try:
                                self.live_context = client.aio.live.connect(
                                    model=LIVE_MODEL_NAME, config=no_tool_text_only_config
                                )
                                self.live_session = await self.live_context.__aenter__()
                                self.audio_output_enabled = False
                            except Exception:
                                logger.warning(
                                    "[Live] TEXT-only no-tool fallback failed on %s; retrying with %s.",
                                    LIVE_MODEL_NAME,
                                    LIVE_TEXT_FALLBACK_MODEL_NAME,
                                )
                                self.live_context = client.aio.live.connect(
                                    model=LIVE_TEXT_FALLBACK_MODEL_NAME, config=no_tool_text_only_config
                                )
                                self.live_session = await self.live_context.__aenter__()
                                self.audio_output_enabled = False
                    else:
                        logger.warning(
                            "[Live] TEXT-only fallback failed on %s; retrying with %s.",
                            LIVE_MODEL_NAME,
                            LIVE_TEXT_FALLBACK_MODEL_NAME,
                        )
                        self.live_context = client.aio.live.connect(
                            model=LIVE_TEXT_FALLBACK_MODEL_NAME, config=text_only_config
                        )
                        self.live_session = await self.live_context.__aenter__()
                        self.audio_output_enabled = False

        self.started = True

        self.receiver_task = asyncio.create_task(self._forward_model_messages())
        if self.audio_watchdog_task is not None:
            self.audio_watchdog_task.cancel()
        if self.session_mode == "VOICE":
            self.audio_watchdog_task = asyncio.create_task(self._audio_input_watchdog())
        else:
            self.audio_watchdog_task = None

        await self.live_session.send_client_content(
            turns=genai_types.Content(role="user", parts=[genai_types.Part(text=_build_start_turn(start_msg))]),
            turn_complete=True,
        )
        await self.websocket.send_json(
            {
                "type": "session_started",
                "audio_strategy": self._actual_audio_strategy(),
            }
        )

    async def send_frame(self, frame_msg: LiveFrameMessage) -> None:
        if not self.started or not self.live_session:
            raise ValueError("Send start first")

        if not frame_msg.mime.lower().startswith("image/"):
            raise ValueError("frame mime must start with image/")

        image_bytes = _decode_base64_payload(frame_msg.data, MAX_FRAME_BYTES, "frame")
        if not await self._check_scene_gate(image_bytes, frame_msg.mime):
            return
        await self.live_session.send_realtime_input(
            media=genai_types.Blob(data=image_bytes, mime_type=frame_msg.mime)
        )
        self.frames_sent += 1
        logger.info("[Live] frame_sent=%d cooldown_active=%s", self.frames_sent, self._is_cooldown_active())

    async def send_audio(self, audio_msg: LiveAudioMessage) -> None:
        if not self.started or not self.live_session:
            raise ValueError("Send start first")
        if self.session_mode != "VOICE":
            logger.info("[Live] audio_in_ignored session_mode=%s", self.session_mode)
            return
        if self.audio_strategy != "native":
            logger.info("[Live] audio_in_ignored audio_strategy=%s", self.audio_strategy)
            return

        now = time.monotonic()
        self.last_user_audio_ts = now
        self._mark_user_query(now)
        audio_bytes = _decode_base64_payload(audio_msg.data, MAX_AUDIO_CHUNK_BYTES, "audio")
        audio_mime = _resolve_audio_mime(audio_msg)
        await self.live_session.send_realtime_input(
            audio=genai_types.Blob(data=audio_bytes, mime_type=audio_mime)
        )
        self.audio_chunks_sent += 1
        if self.audio_chunks_sent == 1 or self.audio_chunks_sent % 25 == 0:
            logger.info(
                "[Live] audio_chunks_sent=%d mime=%s bytes=%d",
                self.audio_chunks_sent,
                audio_mime,
                len(audio_bytes),
            )

    async def send_text(self, text_msg: LiveTextMessage) -> None:
        if not self.started or not self.live_session:
            raise ValueError("Send start first")

        now = time.monotonic()
        self.last_user_text_ts = now
        self._mark_user_query(now)
        self._update_last_user_language(text_msg.text)
        self._arm_reply_watchdog()
        self._remember_reference_query(text_msg.text, source="text")
        await self.live_session.send_client_content(
            turns=genai_types.Content(role="user", parts=[genai_types.Part(text=text_msg.text)]),
            turn_complete=True,
        )
        if _looks_like_cannot_speak(text_msg.text) and self.session_mode != "TEXT":
            self.set_mode("TEXT")
            with suppress(Exception):
                await self.websocket.send_json({"type": "mode_switch", "mode": "TEXT"})
            logger.info("[Live] auto_mode_switch_to_text")

    async def stop(self) -> None:
        if not self.started:
            return

        self.started = False
        self.pending_user_query = False
        self.pending_user_query_ts = 0.0
        self.last_user_audio_ts = 0.0
        self.last_user_text_ts = 0.0
        self.last_reply_ts = 0.0
        self.last_forced_fallback_ts = 0.0
        self.last_forwarded_voice_transcript = ""
        self.last_forwarded_voice_transcript_ts = 0.0
        self.last_input_transcript = ""
        self.last_input_transcript_ts = 0.0
        self.last_assistant_text_sent = ""
        self.last_assistant_text_sent_ts = 0.0
        self.pending_reference_query = ""
        self.pending_reference_query_source = ""
        self.latest_scene_analysis = None
        self.last_scene_analysis_ts = 0.0
        self.last_scene_status_key = ""

        if self.live_session is not None:
            with suppress(Exception):
                await self.live_session.close()

        if self.receiver_task is not None:
            self.receiver_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.receiver_task
        if self.audio_watchdog_task is not None:
            self.audio_watchdog_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.audio_watchdog_task
        if self.reply_watchdog_task is not None:
            self.reply_watchdog_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.reply_watchdog_task
        if self.reference_task is not None:
            self.reference_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.reference_task
        if self.reference_wait_task is not None:
            self.reference_wait_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.reference_wait_task

        if self.live_context is not None:
            with suppress(Exception):
                await self.live_context.__aexit__(None, None, None)

        self.live_context = None
        self.live_session = None
        self.receiver_task = None
        self.audio_watchdog_task = None
        self.reply_watchdog_task = None
        self.reference_task = None
        self.reference_wait_task = None
        self.reference_task_key = ""
        self.reference_task_source = ""
        self.latest_scene_analysis = None
        self.last_scene_analysis_ts = 0.0
        self.last_scene_status_key = ""
        logger.info(
            "[Live] session_summary mode=%s frames_sent=%d audio_chunks_sent=%d interventions=%d text_responses=%d audio_responses=%d",
            self.session_mode,
            self.frames_sent,
            self.audio_chunks_sent,
            self.interventions_count,
            self.text_responses_sent,
            self.audio_responses_sent,
        )

    async def _forward_model_messages(self) -> None:
        if self.live_session is None:
            return

        try:
            while self.started and self.live_session is not None:
                turn_messages: List[genai_types.LiveServerMessage] = []
                async for server_message in self.live_session.receive():
                    turn_messages.append(server_message)

                if not turn_messages:
                    continue

                input_texts = _extract_live_input_texts(turn_messages)
                if input_texts:
                    self._update_last_user_language(input_texts[-1])
                    self.last_input_transcript = input_texts[-1]
                    self.last_input_transcript_ts = time.monotonic()
                    self._remember_reference_query(input_texts[-1], source="input_transcription")
                text, audio_parts = self._collect_turn_output(turn_messages)
                can_emit_audio = bool(audio_parts) and self.session_mode == "VOICE"
                gate = self._should_emit_turn(text, can_emit_audio)
                if not gate.should_emit:
                    continue

                sent_any = False
                latest_user_prompt = input_texts[-1] if input_texts else (self.last_forwarded_voice_transcript or "")
                if text and not _is_silent_token(text):
                    assistant_text = _format_voice_assistant_text(text) if self.session_mode == "VOICE" else text
                    if self._should_send_assistant_text(assistant_text):
                        await self.websocket.send_json({"type": "assistant", "text": assistant_text})
                        self.text_responses_sent += 1
                    sent_any = True

                if self.audio_output_enabled and self.session_mode == "VOICE":
                    for audio_bytes, mime_type in audio_parts:
                        await self.websocket.send_json(
                            {
                                "type": "audio_out",
                                "format": mime_type,
                                "data": base64.b64encode(audio_bytes).decode("ascii"),
                            }
                        )
                        self.audio_responses_sent += 1
                        sent_any = True
                elif audio_parts and self.session_mode == "TEXT":
                    logger.info("[Live] audio_out_suppressed session_mode=TEXT chunks=%d", len(audio_parts))

                if gate.force_fallback_reply and not sent_any:
                    if (
                        self.latest_scene_analysis
                        and not self.latest_scene_analysis.get("coaching_ready", True)
                        and _looks_like_visual_scene_question(latest_user_prompt)
                    ):
                        fallback_text = self._non_artwork_scene_reply()
                    else:
                        fallback_text = self._forced_user_reply_fallback()
                    if self._should_send_assistant_text(fallback_text):
                        await self.websocket.send_json({"type": "assistant", "text": fallback_text})
                        self.text_responses_sent += 1
                    text = fallback_text
                    sent_any = True
                    logger.info("[Live] fallback_reply_sent reason=%s", gate.reason)

                if sent_any:
                    proactive_intervention = not gate.pending_user_query and not gate.user_initiated
                    clear_user_query = gate.pending_user_query or gate.user_initiated
                    self._mark_reply_delivered(
                        proactive_intervention=proactive_intervention,
                        clear_user_query=clear_user_query,
                    )
                    if clear_user_query:
                        self.pending_reference_query = ""
                        self.pending_reference_query_source = ""
                    logger.info(
                        "[Live] interventions=%d cooldown_active=%s proactive=%s",
                        self.interventions_count,
                        self._is_cooldown_active(),
                        proactive_intervention,
                    )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("live_receive_failed")
            await self._send_error("Live response stream failed")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/coach", response_model=CoachResponse)
def coach(payload: CoachRequest, x_client_id: Optional[str] = Header(default=None, alias="X-Client-Id")) -> CoachResponse:
    client_id = x_client_id.strip() if x_client_id else None

    decision = route_user_level(payload, client_id)

    try:
        coach_text = generate_coach_response(payload, decision)
    except TimeoutError:
        raise HTTPException(status_code=504, detail="Coach generation timed out")
    except Exception:
        logger.exception("coach_generation_failed")
        raise HTTPException(status_code=502, detail="Coach generation failed")

    return CoachResponse(
        level=decision.level,
        confidence=decision.confidence,
        response=coach_text,
    )


@app.websocket("/live/ws")
async def live_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    session = LiveProxySession(websocket)

    try:
        while True:
            try:
                payload = await websocket.receive_json()
            except WebSocketDisconnect:
                raise
            except Exception:
                await websocket.send_json({"type": "error", "message": "Invalid JSON payload"})
                continue

            message_type = payload.get("type")

            try:
                if message_type == "start":
                    start_msg = LiveStartMessage.model_validate(payload)
                    await session.start(start_msg)
                elif message_type == "mode":
                    mode_msg = LiveModeMessage.model_validate(payload)
                    mode = session.set_mode(mode_msg.mode)
                    await websocket.send_json({"type": "mode_switch", "mode": mode})
                elif message_type == "voice":
                    voice_msg = LiveVoiceMessage.model_validate(payload)
                    voice_name = session.set_voice_name(voice_msg.voice_name)
                    applies_next_session = bool(session.started)
                    if applies_next_session:
                        logger.info("[Live] voice change queued for next start")
                    await websocket.send_json(
                        {
                            "type": "voice_set",
                            "voice_name": voice_name,
                            "applies_next_session": applies_next_session,
                        }
                    )
                elif message_type == "frame":
                    frame_msg = LiveFrameMessage.model_validate(payload)
                    await session.send_frame(frame_msg)
                elif message_type == "audio":
                    audio_msg = LiveAudioMessage.model_validate(payload)
                    await session.send_audio(audio_msg)
                elif message_type == "voice_transcript":
                    transcript_msg = LiveVoiceTranscriptMessage.model_validate(payload)
                    await session.handle_voice_transcript(transcript_msg.text)
                elif message_type == "text":
                    text_msg = LiveTextMessage.model_validate(payload)
                    await session.send_text(text_msg)
                elif message_type == "stop":
                    await session.stop()
                    await websocket.send_json({"type": "session_stopped"})
                else:
                    await websocket.send_json({"type": "error", "message": "Unsupported message type"})
            except ValidationError as exc:
                await websocket.send_json({"type": "error", "message": f"Invalid message: {exc.errors()}"})
            except ValueError as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
            except Exception:
                logger.exception("live_message_handle_failed")
                await websocket.send_json({"type": "error", "message": "Failed to process message"})
    except WebSocketDisconnect:
        logger.info("live_client_disconnected")
    finally:
        await session.stop()
