import os
import json
import base64
import asyncio
import websockets
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.websockets import WebSocketDisconnect
from twilio.twiml.voice_response import VoiceResponse, Connect
from dotenv import load_dotenv

load_dotenv()

# Configuration
OPENAI_API_KEY = ""
PORT = 7500
TEMPERATURE = 0.8
SYSTEM_MESSAGE = (
    "You talk in english. "
    "You are a helpful and friendly AI assistant. "
    "Keep your responses concise and conversational. "
    "Speak naturally and be engaging with the caller."
)
VOICE = "alloy"
LOG_EVENT_TYPES = [
    "error", "response.content_part.added", "response.content_part.done",
    "response.text.delta", "response.text.done",
    "response.output_audio.delta", "response.output_audio.done",
    "response.output_item.added", "response.output_item.done",
    "rate_limits.updated", "response.done",
    "input_audio_buffer.committed", "input_audio_buffer.speech_started",
    "input_audio_buffer.speech_stopped", "session.created", "session.updated"
]
SHOW_TIMING_MATH = False

app = FastAPI()

if not OPENAI_API_KEY:
    raise ValueError("Missing the OpenAI API key. Please set it in the .env file.")

@app.get("/", response_class=JSONResponse)
async def index_page():
    return {"message": "Twilio Media Stream Server is running!"}

@app.api_route("/incoming-call", methods=["GET", "POST"])
async def handle_incoming_call(request: Request):
    response = VoiceResponse()
    response.say("Hello! Connecting you now.", voice="Google.en-US-Chirp3-HD-Aoede")
    response.pause(length=1)
    host = request.url.hostname
    connect = Connect()
    connect.stream(url=f"wss://{host}/media-stream")
    response.append(connect)
    return HTMLResponse(content=str(response), media_type="application/xml")

@app.websocket("/media-stream")
async def handle_media_stream(websocket: WebSocket):
    print("Client connected")
    await websocket.accept()

    async with websockets.connect(
        f"wss://api.openai.com/v1/realtime?model=gpt-realtime&temperature={TEMPERATURE}",
        extra_headers={"Authorization": f"Bearer {OPENAI_API_KEY}"}
    ) as openai_ws:
        await initialize_session(openai_ws)
        await send_initial_conversation_item(openai_ws)

        stream_sid = None
        latest_media_timestamp = 0
        last_assistant_item = None
        mark_queue = []
        response_start_timestamp_twilio = None

        async def receive_from_twilio():
            nonlocal stream_sid, latest_media_timestamp, last_assistant_item, response_start_timestamp_twilio
            try:
                async for message in websocket.iter_text():
                    data = json.loads(message)
                    if data["event"] == "media" and getattr(openai_ws, "open", False):
                        latest_media_timestamp = int(data["media"]["timestamp"])
                        audio_append = {"type": "input_audio_buffer.append", "audio": data["media"]["payload"]}
                        await openai_ws.send(json.dumps(audio_append))
                    elif data["event"] == "start":
                        stream_sid = data["start"]["streamSid"]
                        print(f"Incoming stream has started {stream_sid}")
                        response_start_timestamp_twilio = None
                        latest_media_timestamp = 0
                        last_assistant_item = None
                    elif data["event"] == "mark":
                        if mark_queue:
                            mark_queue.pop(0)
            except WebSocketDisconnect:
                print("Client disconnected.")
                if getattr(openai_ws, "open", False):
                    await openai_ws.close()

        async def send_to_twilio():
            nonlocal stream_sid, last_assistant_item, response_start_timestamp_twilio
            try:
                async for openai_message in openai_ws:
                    response = json.loads(openai_message)
                    typ = response.get("type")
                    if typ in LOG_EVENT_TYPES:
                        if typ == "error":
                            print("[OpenAI ERROR]", json.dumps(response, ensure_ascii=False))
                        else:
                            print(f"[OpenAI] {typ}")
                    
                    if typ == "response.output_audio.delta" and "delta" in response:
                        audio_payload = base64.b64encode(base64.b64decode(response["delta"])).decode("utf-8")
                        audio_delta = {"event": "media", "streamSid": stream_sid, "media": {"payload": audio_payload}}
                        if websocket.client_state.name == "CONNECTED":
                            await websocket.send_json(audio_delta)
                        if response.get("item_id") and response["item_id"] != last_assistant_item:
                            response_start_timestamp_twilio = latest_media_timestamp
                            last_assistant_item = response["item_id"]
                            if SHOW_TIMING_MATH:
                                print(f"Setting start timestamp for new response: {response_start_timestamp_twilio}ms")
                        await send_mark(websocket, stream_sid)
                    
                    if typ == "input_audio_buffer.speech_started":
                        print("Speech started detected.")
                        if last_assistant_item:
                            await handle_speech_started_event(
                                openai_ws, websocket, stream_sid, mark_queue,
                                latest_media_timestamp, response_start_timestamp_twilio, last_assistant_item
                            )
                            last_assistant_item = None
                            response_start_timestamp_twilio = None
            except Exception as e:
                print(f"Error in send_to_twilio: {e}")

        await asyncio.gather(receive_from_twilio(), send_to_twilio())


async def handle_speech_started_event(openai_ws, websocket, stream_sid, mark_queue,
                                      latest_media_timestamp, response_start_timestamp_twilio, last_assistant_item):
    if mark_queue and response_start_timestamp_twilio is not None:
        elapsed_time = latest_media_timestamp - response_start_timestamp_twilio
        if SHOW_TIMING_MATH:
            print(f"Truncating at {elapsed_time}ms")
        await openai_ws.send(json.dumps({
            "type": "conversation.item.truncate",
            "item_id": last_assistant_item,
            "content_index": 0,
            "audio_end_ms": elapsed_time
        }))
        if websocket.client_state.name == "CONNECTED":
            await websocket.send_json({"event": "clear", "streamSid": stream_sid})
        mark_queue.clear()

async def send_initial_conversation_item(openai_ws):
    initial_conversation_item = {
        "type": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "Greet the caller and ask how you can help them today."
                }
            ]
        }
    }
    await openai_ws.send(json.dumps(initial_conversation_item))
    await openai_ws.send(json.dumps({"type": "response.create"}))

async def initialize_session(openai_ws):
    session_update = {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "model": "gpt-realtime",
            "instructions": SYSTEM_MESSAGE,
            "output_modalities": ["audio"],
            "tools": [],
            "audio": {
                "input": {"format": {"type": "audio/pcmu"}, "turn_detection": {"type": "server_vad"}},
                "output": {"format": {"type": "audio/pcmu"}, "voice": VOICE}
            }
        }
    }
    print("Sending session update")
    await openai_ws.send(json.dumps(session_update))

async def send_mark(connection, stream_sid):
    if stream_sid and connection.client_state.name == "CONNECTED":
        mark_event = {"event": "mark", "streamSid": stream_sid, "mark": {"name": "responsePart"}}
        await connection.send_json(mark_event)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
