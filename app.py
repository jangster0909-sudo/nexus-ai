import os, io, re, json, base64, uuid
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
BASE = Path(__file__).resolve().parent
OUT = BASE / "generated"
OUT.mkdir(exist_ok=True)

app = FastAPI(title="NEXUS AI")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
app.mount("/generated", StaticFiles(directory=OUT), name="generated")

MODEL = os.getenv("OPENAI_MODEL", "gpt-6.3-astra")
SYSTEM_PROMPT = """You are NEXUS, a capable general-purpose AI assistant.
Understand the user's goal, plan multi-step work when useful, use available tools when they materially help,
verify important claims, explain uncertainty, and produce complete usable deliverables.
Do not claim to have performed actions you did not perform. Ask before consequential external actions.
When files are attached, use their contents and distinguish source facts from assumptions.
Respond in the user's language unless asked otherwise.
"""

def get_client():
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "OPENAI_API_KEY가 설정되지 않았습니다. .env 또는 호스팅 Secrets에 API 키를 등록하세요.")
    return OpenAI(api_key=key)

class ChatRequest(BaseModel):
    message: str
    history: list = []
    web_search: bool = True
    code_interpreter: bool = True
    image_generation: bool = True
    model: Optional[str] = None

@app.get("/")
def home():
    return FileResponse(BASE / "static" / "index.html")

@app.get("/api/status")
def status():
    return {"configured": bool(os.getenv("OPENAI_API_KEY")), "model": os.getenv("OPENAI_MODEL", MODEL)}

@app.post("/api/chat")
def chat(req: ChatRequest):
    client = get_client()
    tools = []
    if req.web_search:
        tools.append({"type": "web_search"})
    if req.code_interpreter:
        tools.append({"type": "code_interpreter", "container": {"type": "auto"}})
    if req.image_generation:
        tools.append({"type": "image_generation"})

    # Keep the latest conversation turns to limit accidental context growth.
    history = req.history[-16:] if isinstance(req.history, list) else []
    input_items = []
    for item in history:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            continue
        content = str(item.get("content", ""))[:12000]
        input_items.append({"role": item["role"], "content": content})
    input_items.append({"role": "user", "content": req.message[:30000]})

    try:
        response = client.responses.create(
            model=req.model or os.getenv("OPENAI_MODEL", MODEL),
            instructions=SYSTEM_PROMPT,
            input=input_items,
            tools=tools,
            store=True,
        )
        text = getattr(response, "output_text", "") or ""
        images = []
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", "") == "image_generation_call":
                result = getattr(item, "result", None)
                if result:
                    try:
                        raw = base64.b64decode(result)
                        name = f"{uuid.uuid4().hex}.png"
                        (OUT / name).write_bytes(raw)
                        images.append(f"/generated/{name}")
                    except Exception:
                        pass
        return {"text": text or "응답 텍스트를 받지 못했습니다.", "images": images,
                "response_id": getattr(response, "id", None)}
    except Exception as e:
        raise HTTPException(502, f"AI API 요청에 실패했습니다: {str(e)[:500]}")

@app.post("/api/analyze")
async def analyze_file(prompt: str = Form("첨부 파일의 핵심 내용을 분석하고 질문에 답해줘."),
                       files: list[UploadFile] = File(...)):
    client = get_client()
    content = [{"type": "input_text", "text": prompt}]
    total = 0
    for f in files[:8]:
        data = await f.read()
        total += len(data)
        if total > 18 * 1024 * 1024:
            raise HTTPException(413, "업로드 전체 용량은 18MB 이하로 제한됩니다.")
        name = (f.filename or "upload").lower()
        if name.endswith((".png", ".jpg", ".jpeg", ".webp")):
            mime = f.content_type or "image/png"
            encoded = base64.b64encode(data).decode("ascii")
            content.append({"type": "input_text", "text": f"첨부 이미지: {f.filename}"})
            content.append({"type": "input_image", "image_url": f"data:{mime};base64,{encoded}"})
        else:
            extracted = extract_text(name, data)
            content.append({"type": "input_text", "text": f"\n\n[파일: {f.filename}]\n{extracted[:30000]}"})
    try:
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", MODEL),
            instructions=SYSTEM_PROMPT,
            input=[{"role": "user", "content": content}],
            tools=[{"type": "web_search"}],
            store=True,
        )
        return {"text": response.output_text or "분석 결과가 비어 있습니다."}
    except Exception as e:
        raise HTTPException(502, f"파일 분석 요청 실패: {str(e)[:500]}")

def extract_text(name, data):
    try:
        if name.endswith(".txt") or name.endswith(".md") or name.endswith(".csv"):
            return data.decode("utf-8", errors="replace")
        if name.endswith(".pdf"):
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            return "\n".join(p.extract_text() or "" for p in reader.pages)
        if name.endswith(".docx"):
            from docx import Document
            doc = Document(io.BytesIO(data))
            return "\n".join(p.text for p in doc.paragraphs)
        if name.endswith(".xlsx"):
            from openpyxl import load_workbook
            wb = load_workbook(io.BytesIO(data), data_only=True, read_only=True)
            rows = []
            for ws in wb.worksheets:
                rows.append(f"[시트: {ws.title}]")
                for row in ws.iter_rows(values_only=True):
                    rows.append(" | ".join("" if v is None else str(v) for v in row))
            return "\n".join(rows)
    except Exception as e:
        return f"파일 텍스트 추출 중 오류: {e}"
    return "지원하는 파일 형식은 PDF, DOCX, XLSX, CSV, TXT, MD, PNG, JPG, WEBP입니다."

class ExportRequest(BaseModel):
    kind: str
    title: str = "NEXUS AI 결과물"
    content: str

@app.post("/api/export")
def export_file(req: ExportRequest):
    name = f"{uuid.uuid4().hex}"
    kind = req.kind.lower()
    safe_title = re.sub(r'[\\/:*?"<>|]', "", req.title)[:80] or "결과물"
    try:
        if kind == "docx":
            from docx import Document
            doc = Document()
            doc.add_heading(safe_title, 0)
            for line in req.content.splitlines():
                line = line.strip()
                if line.startswith("# "): doc.add_heading(line[2:], 1)
                elif line.startswith("## "): doc.add_heading(line[3:], 2)
                elif line: doc.add_paragraph(line.lstrip("-• "))
            path = OUT / f"{name}.docx"; doc.save(path)
        elif kind == "pptx":
            from pptx import Presentation
            from pptx.util import Inches, Pt
            prs = Presentation()
            chunks = re.split(r"(?m)^#{1,2}\s+", req.content)
            chunks = [c.strip() for c in chunks if c.strip()] or [req.content]
            for i, chunk in enumerate(chunks[:20]):
                lines = chunk.splitlines()
                slide = prs.slides.add_slide(prs.slide_layouts[1 if i else 0])
                slide.shapes.title.text = (lines[0][:100] if lines else safe_title)
                body = slide.placeholders[1].text_frame if len(slide.placeholders) > 1 else None
                if body:
                    body.clear()
                    for line in lines[1:8]:
                        p = body.add_paragraph()
                        p.text = line[:220]
                        p.font.size = Pt(20)
            path = OUT / f"{name}.pptx"; prs.save(path)
        elif kind == "pdf":
            from reportlab.lib.pagesizes import A4
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.cidfonts import UnicodeCIDFont
            try:
                pdfmetrics.registerFont(UnicodeCIDFont("HYSMyeongJo-Medium"))
                font = "HYSMyeongJo-Medium"
            except Exception:
                font = "Helvetica"
            styles = getSampleStyleSheet()
            styles["Normal"].fontName = font
            styles["Title"].fontName = font
            path = OUT / f"{name}.pdf"
            story = [Paragraph(safe_title, styles["Title"]), Spacer(1, 16)]
            for line in req.content.splitlines():
                if line.strip():
                    from xml.sax.saxutils import escape
                    story.append(Paragraph(escape(line), styles["Normal"]))
                    story.append(Spacer(1, 6))
            SimpleDocTemplate(str(path), pagesize=A4).build(story)
        elif kind == "txt":
            path = OUT / f"{name}.txt"; path.write_text(req.content, encoding="utf-8")
        else:
            raise HTTPException(400, "지원 형식: docx, pptx, pdf, txt")
        return {"url": f"/generated/{path.name}", "filename": f"{safe_title}.{kind}"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"파일 생성 실패: {str(e)[:300]}")
