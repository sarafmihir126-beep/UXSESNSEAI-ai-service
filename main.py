from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import requests
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

class MetricsInput(BaseModel):
    url: str
    performanceScore: float
    accessibilityScore: float
    seoScore: float
    bestPracticesScore: float

class AIResponse(BaseModel):
    uxScore: float
    recommendations: str

def generate_heuristic_recommendations(metrics: MetricsInput) -> str:
    recs = []
    if metrics.performanceScore < 80:
        recs.append("Performance is sub-optimal. Consider optimizing images, lazy loading off-screen content, and minimizing main-thread work.")
    if metrics.accessibilityScore < 90:
        recs.append("Accessibility needs improvement. Ensure color contrast ratios are met, and structural HTML elements (like headings and landmarks) are used correctly.")
    if metrics.seoScore < 90:
        recs.append("SEO score can be improved by ensuring meta tags are present, legible font sizes are used, and links are fully crawlable.")
    if metrics.bestPracticesScore < 90:
        recs.append("Site lacks some best practices. Audit for console errors, avoid deprecated APIs, and ensure HTTPS is used everywhere.")
    
    if not recs:
        return "Your site is performing excellently across all measured metrics. Continue following current practices!"
    
    return " ".join(recs)

@app.post("/generate-suggestions", response_model=AIResponse)
def analyze_metrics(metrics: MetricsInput):
    # Simulated basic AI logic - calculate a blended UX score
    ux_score = (metrics.performanceScore * 0.4) + (metrics.accessibilityScore * 0.3) + (metrics.bestPracticesScore * 0.3)
    
    # Optional: connect to HuggingFace or OpenAI if key exists
    hf_api_key = os.getenv("HUGGINGFACE_API_KEY")
    if hf_api_key:
        try:
            API_URL = "https://api-inference.huggingface.co/models/google/flan-t5-large"
            headers = {"Authorization": f"Bearer {hf_api_key}"}
            prompt = f"Given a website {metrics.url} with Performance: {metrics.performanceScore}, Accessibility: {metrics.accessibilityScore}, SEO: {metrics.seoScore}. Provide 3 short actionable recommendations to improve UX."
            response = requests.post(API_URL, headers=headers, json={"inputs": prompt}, timeout=10)
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0 and 'generated_text' in result[0]:
                    recommendations = result[0]['generated_text']
                else:
                    recommendations = generate_heuristic_recommendations(metrics)
                return AIResponse(uxScore=ux_score, recommendations=recommendations)  # type: ignore
        except Exception as e:
            print(f"HF API failed: {e}, falling back to heuristics")
            
    # Fallback to heuristics
    recommendations = generate_heuristic_recommendations(metrics)
    return AIResponse(uxScore=ux_score, recommendations=recommendations)  # type: ignore

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
