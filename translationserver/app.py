# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import MarianMTModel, MarianTokenizer

# Modellname für Japanisch → Englisch
model_name = "Helsinki-NLP/opus-mt-ja-en"

# Modell und Tokenizer laden
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

# FastAPI starten
app = FastAPI()

# Klasse für die Anfrage
class TranslationRequest(BaseModel):
    text: str

# Funktion zum Übersetzen
def translate(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    translated = model.generate(**inputs)
    result = tokenizer.decode(translated[0], skip_special_tokens=True)
    return result

# POST-Anfrage empfangen
@app.post("/translate")
def get_translation(request: TranslationRequest):
    output = translate(request.text)
    return {"translation": output}
