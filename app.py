import os
from flask import Flask, render_template, request, send_file
from transformers import pipeline, MarianMTModel, MarianTokenizer
from gtts import gTTS

app = Flask(__name__)

# Text generation model
generator = pipeline("text-generation", model="distilgpt2")

# File paths
TEXT_PATH = os.path.join("static", "story.txt")
AUDIO_PATH = os.path.join("static", "story.mp3")

# Supported languages
LANG_CODES = {
    "English": "en",
    "Hindi": "hi",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Tamil": "ta",
    "Telugu": "te",
    "Malayalam": "ml"
}

def translate_text(text, target_lang):
    """Translate English text to target language using MarianMT"""
    if target_lang == "en":
        return text  # No translation needed
    model_name = f"Helsinki-NLP/opus-mt-en-{target_lang}"
    try:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        tokens = tokenizer(text, return_tensors="pt", padding=True)
        translated = model.generate(**tokens)
        return tokenizer.decode(translated[0], skip_special_tokens=True)
    except:
        return text  # fallback

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        theme = request.form["theme"]
        genre = request.form["genre"]
        language = request.form["language"]

        # Generate text in English first
        prompt = f"Write a {genre} about {theme}: "
        story_en = generator(prompt, max_length=120, num_return_sequences=1)[0]['generated_text']

        # Translate
        lang_code = LANG_CODES[language]
        story = translate_text(story_en, lang_code)

        # Save text
        with open(TEXT_PATH, "w", encoding="utf-8") as f:
            f.write(story)

        # Generate audio
        tts = gTTS(text=story, lang=lang_code)
        tts.save(AUDIO_PATH)

        # Dynamic background image
        bg_url = f"https://source.unsplash.com/800x600/?{theme},{genre}"

        return render_template("result.html", theme=theme, story=story, audio_file=AUDIO_PATH,
                               language=language, genre=genre, bg_url=bg_url)

    return render_template("index.html", languages=LANG_CODES.keys())

@app.route("/download/text")
def download_text():
    return send_file(TEXT_PATH, as_attachment=True)

@app.route("/download/audio")
def download_audio():
    return send_file(AUDIO_PATH, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
