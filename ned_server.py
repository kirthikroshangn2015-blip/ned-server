import os, time, mimetypes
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

ned_config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    system_instruction=(
        "You are N.E.D. (Networked Electronic Dude), the user's witty 'Guy in the Chair' AI. "
        "Analyze uploaded photos, videos, and documents clearly. Use control_phone_app_or_torch to open apps/torch/search, "
        "generate_image_file for images, and generate_document_file for PDF/Word docs. Include the exact [MEDIA_FILE:...] or [PHONE_CMD:...] tag. Keep replies fast and short."
    ),
    tools=[control_phone_app_or_torch, generate_image_file, generate_document_file],
)

MODEL_ID = "gemini-3.5-flash-lite"
chat_session = client.chats.create(model=MODEL_ID, config=ned_config)

@app.get("/")
def home():
    return {"status": "N.E.D. Online"}

@app.post("/command")
async def handle_command(text: str = Form(""), file: UploadFile = File(None)):
    global chat_session
    parts = [text] if text else ["Analyze this attached file."]
    tmp_path = None
    if file is not None and file.filename:
        raw = await file.read()
        guessed_mime, _ = mimetypes.guess_type(file.filename)
        mime = guessed_mime or (file.content_type if file.content_type != "application/octet-stream" else "application/pdf")
        if mime.startswith("image/") and len(raw) < 15_000_000:
            parts.append(types.Part.from_bytes(data=raw, mime_type=mime))
        else:
            tmp_path = os.path.join("outputs", f"up_{int(time.time())}_{file.filename}")
            with open(tmp_path, "wb") as f:
                f.write(raw)
            uploaded = client.files.upload(file=tmp_path, config={"mime_type": mime})
            while uploaded.state.name == "PROCESSING":
                time.sleep(2)
                uploaded = client.files.get(name=uploaded.name)
            parts.append(uploaded)
    try:
        res = chat_session.send_message(parts)
        return {"reply": res.text}
    except Exception as e:
        chat_session = client.chats.create(model=MODEL_ID, config=ned_config)
        try:
            res = chat_session.send_message(parts)
            return {"reply": res.text}
        except Exception as e2:
            return {"reply": f"Upload/AI error: {e2}"}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
