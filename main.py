from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import time
import logging
import os
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="X投稿アドバイザー API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_and_time_middleware(request: Request, call_next):
    start_time = time.time()
    logger.info(f"→ {request.method} {request.url.path}")
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = f"{process_time:.3f}"
    logger.info(f"← {request.method} {request.url.path} ({process_time:.3f}s)")
    return response

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class PostRequest(BaseModel):
    text: str

def generate_proposal(post_text: str) -> str:
    logger.info("=== generate_proposal called ===")
    prompt = f"""以下の投稿文を、引用RTしたくなるように最小限の追加・調整をしてください。

元の投稿：
{post_text}

重視するポイント：
- 引用RTを促す（共感、驚き、有益さ、「これいい」と思わせる）
- ウィットの効いた皮肉や軽妙な一言があれば自然に入れる
- 元の文体・熱量はできるだけ残す
- 大幅な書き換えはしない。追加や軽い調整中心
- 読みやすさは保つ

添削後の投稿文だけを出力してください。"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        result = response.choices[0].message.content.strip()
        logger.info(f"Proposal result: {result[:80]}")
        return result
    except Exception as e:
        logger.error(f"Proposal error: {e}")
        return post_text + "\n\nどう思いますか？"

def generate_initial_replies(post_text: str):
    logger.info("=== generate_initial_replies called ===")
    prompt = f"""以下の投稿文に対して、3つのアカウント向けに引用RT用の返信文をそれぞれ1案ずつ生成してください。

投稿文：
{post_text}

必ず以下の形式で出力：

[ALPACA]
返信文
[MODELINK]
返信文
[MACH3]
返信文
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8
        )
        content = response.choices[0].message.content
        def extract(tag):
            try:
                return content.split(f"[{tag}]")[1].split("[")[0].strip()
            except:
                return "生成失敗"
        return {
            "alpacafe2017": [extract("ALPACA")],
            "724832scale": [extract("MODELINK")],
            "144scale3D": [extract("MACH3")]
        }
    except Exception as e:
        logger.error(f"Replies error: {e}")
        return {
            "alpacafe2017": ["エラー"],
            "724832scale": ["エラー"],
            "144scale3D": ["エラー"]
        }

class RegenRequest(BaseModel):
    text: str
    account: str

@app.post("/regenerate")
async def regenerate(req: RegenRequest):
    logger.info(f"=== regenerate called for {req.account} ===")
    prompt = f"投稿文「{req.text}」に対する引用RT返信を2案、親しみやすく生成してください。2つの案を空行で区切って出力。"
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9
        )
        content = response.choices[0].message.content
        parts = [p.strip() for p in content.split("\n\n") if p.strip()]
        return {"replies": parts[:2] if len(parts) >= 2 else [content, ""]}
    except Exception as e:
        logger.error(f"Regen error: {e}")
        return {"replies": ["エラーが発生しました", ""]}

@app.post("/analyze")
async def analyze(req: PostRequest):
    logger.info("=== /analyze called ===")
    text = req.text.strip()
    if not text:
        return {"error": "テキストが空です"}

    has_question = any(k in text for k in ["？", "?", "ですか", "でしょうか"])
    has_tips = any(k in text for k in ["コツ", "方法", "おすすめ", "Tips"])
    has_humor = any(k in text for k in ["笑", "w", "www", "😂"])
    has_product = any(k in text for k in ["発売", "販売", "BOOTH", "デカール", "3D", "パーツ"])

    good = []
    if len(text) < 280: good.append("文字数が適切")
    if has_product: good.append("製品・製作関連")
    if has_tips: good.append("実用Tipsあり")
    if has_humor: good.append("親しみやすいトーン")
    if not good: good.append("基本的な内容")

    suggestions = []
    if not has_question: suggestions.append("返信を促す質問を追加")
    if not has_tips and has_product: suggestions.append("Tipsや工夫を少し足す")
    if not suggestions: suggestions.append("良いバランスです")

    score = min(60 + (15 if has_question else 0) + (10 if has_tips else 0) + (8 if has_humor else 0) + (7 if has_product else 0), 95)

    proposal = generate_proposal(text)
    replies = generate_initial_replies(text)

    return {
        "analysis": {
            "good": good,
            "suggestions": suggestions,
            "score": score,
            "proposal": proposal
        },
        "replies": replies
    }

@app.get("/")
async def root():
    return {"message": "X投稿アドバイザー API 稼働中"}
