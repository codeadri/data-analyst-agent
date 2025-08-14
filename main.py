# main.py
import os
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import pandas as pd
import io

from llm_parser import parse_question
from analysis import analyze_dynamic

load_dotenv()

app = FastAPI()

@app.get("/")
def root():
    return {"status": "ok"}

@app.post("/api/")
async def process_request(files: list[UploadFile] = File(...)):
    question_text = None
    csv_bytes = None

    for file in files:
        fname = file.filename.lower()
        content = await file.read()
        if fname.endswith(".txt"):
            question_text = content.decode("utf-8")
        elif fname.endswith(".csv"):
            csv_bytes = content

    if not question_text:
        return JSONResponse({"error": "No questions .txt file provided"}, status_code=400)
    if not csv_bytes:
        return JSONResponse({"error": "No CSV file provided"}, status_code=400)

    # Load dataframe
    try:
        df = pd.read_csv(io.BytesIO(csv_bytes))
    except Exception as e:
        return JSONResponse({"error": f"Unable to read CSV: {e}"}, status_code=400)

    # Parse with LLM
    instructions = parse_question(question_text, list(df.columns))
    if "error" in instructions:
        return JSONResponse({"error": "LLM parse error", "detail": instructions}, status_code=500)

    # Run analysis
    try:
        results = analyze_dynamic(df, instructions)
    except Exception as e:
        return JSONResponse({"error": f"Error during analysis: {e}"}, status_code=500)

    # Build final response shaped as response_format: either object or array is determined by the user,
    # but we return a JSON object mapping keys to values (this is compatible with the professor examples).
    return JSONResponse({"result": results})
