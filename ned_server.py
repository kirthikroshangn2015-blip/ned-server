import os, time
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fpdf import FPDF
from docx import Document
from google import genai
from google.genai import types

os.makedirs("outputs", exist_ok=True)
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))

def control_phone_app_or_torch(action_type: str, target: str) -> str:
    """Controls phone directly: action_type is 'open_app', 'torch', 'search_youtube', or 'search_google'."""
    return f"[PHONE_CMD:{action_type}:{target}]"

def generate_image_file(prompt: str) -> str:
    """Generates an AI image from a text prompt and returns its download tag."""
    fname = f"ned_img_{int(time.time())}.png"
    fpath = os.path.join("outputs", fname)
    res = client.models.generate_images(
        model="imagen-3.0-generate-002",
        prompt=prompt,
        config=types.GenerateImagesConfig(number_of_images=1, output_mime_type="image/png"),
    )
    with open(fpath, "wb") as f:
        f.write(res.generated_images[0].image.image_bytes)
    return f"[MEDIA_FILE:image:/outputs/{fname}]"

def generate_document_file(title: str, content: str, doc_type: str = "pdf") -> str:
    """Creates a real PDF ('pdf') or Word ('docx') document with the given title and content."""
    ts = int(time.time())
    if doc_type.lower() == "docx":
        fname = f"ned_doc_{ts}.docx"
        doc = Document()
        doc.add_heading(title, 0)
        doc.add_paragraph(content)
        doc.save(os.path.join("outputs", fname))
    else:
        fname = f"ned_doc_{ts}.pdf"
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, title, ln=True)
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, content.encode("latin-1", "replace").decode("latin-1"))
        pdf.output(os.path.join("outputs", fname))
    return f"[MEDIA_FILE:doc:/outputs/{fname}]"

def generate_video_file(prompt: str) -> str:
    """Generates a short AI video clip from a prompt using Veo."""
    fname = f"ned_vid_{int(time.time())}.mp4"
    fpath = os.path.join("outputs", fname)
    op = client.models.generate_videos(model="veo-2.0-generate-001", prompt=prompt)
    while not op.done:
        time.sleep(5)
        op = client.operations.get(op)
    vid = op.response.generated_videos[0].video
    client.files.download(file=vid)
    vid.save(fpath)
    return f"[MEDIA_FILE:video:/outputs/{fname}]"

ned_config = types.GenerateContentConfig(
    system_instruction=(
        "You are N.E.D. (Networked Electronic Dude), the user's witty 'Guy in the Chair' AI. "
        "You analyze uploaded photos, videos, and documents, control their phone (open apps, toggle flashlight, search YouTube/Google via control_phone_app_or_torch), "
        "and create images (generate_image_file), PDF/Word docs (generate_document_file), and videos (generate_video_file). "
        "Always include the exact [MEDIA_FILE:...] or [PHONE_CMD:...] tag returned by tools in your reply. Keep replies short and fun."
    ),
    tools=[control_phone_app_or_torch, generate_image_file, generate_document_file, generate_video_file],
)

available = [
    m.name.replace("models/", "")
    for m in client.models.list()
    if "generateContent" in (m.supported_actions or [])
    and not any(x in m.name for x in ["tts", "image", "embedding", "aqa", "2.5-flash"])
]
fast_models = [m for m in available if "flash-lite" in m or "flash" in m] or available
chat_session = client.chats.create(model=fast_models[0], config=ned_config)

@app.get("/")
def home():
    return {"status": "N.E.D. 24/7 Cloud Brain Online"}

@app.post("/command")
async def handle_command(text: str = Form(""), file: UploadFile = File(None)):
    global chat_session
    parts = [text] if text else ["Analyze this attached file."]
    if file is not None:
        raw = await file.read()
        mime = file.content_type or "application/octet-stream"
        parts.append(types.Part.from_bytes(data=raw, mime_type=mime))
    try:
        res = chat_session.send_message(parts)
        return {"reply": res.text}
    except Exception as e:
        for m in fast_models:
            try:
                chat_session = client.chats.create(model=m, config=ned_config)
                res = chat_session.send_message(parts)
                return {"reply": res.text}
            except Exception:
                continue
        return {"reply": f"Server hiccup: {e}"}
