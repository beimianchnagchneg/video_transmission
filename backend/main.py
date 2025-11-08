from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
import os

# 读取环境变量中的 API Key 或直接写入
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-7b5d521a9ad54d28b2aed5bbc6735a23")

client = OpenAI(api_key=DEEPSEEK_API_KEY)

app = FastAPI()

# 允许跨域请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载前端静态目录
app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/", response_class=HTMLResponse)
async def serve_home():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), status_code=200)

@app.post("/ask")
async def ask_question(request: Request):
    data = await request.json()
    prompt = data.get("question", "")

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",  # 替换为你使用的 DeepSeek 模型
            messages=[
                {"role": "system", "content": "你是《随机过程》课程的智能助教，擅长讲解知识点、作业答疑和学习建议"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=1024
        )
        answer = response.choices[0].message.content
        return JSONResponse(content={"answer": answer})
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
