# -------------------------
# IMPORTS
# -------------------------
from flask import Flask, render_template, request
import os
from dotenv import load_dotenv

from groq import Groq
import google.generativeai as genai

# -------------------------
# ENV + AI SETUP
# -------------------------
load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("models/gemini-flash-latest")

# -------------------------
# FLASK APP
# -------------------------
app = Flask(__name__)


# Initialize Groq client using API key from .env
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_taglines_ai(brand_idea: str, tone: str = "professional") -> list:
    """
    Generates exactly 20 brand taglines using Groq AI.
    No hardcoding. Fully AI-driven.

    Args:
        brand_idea (str): Description of the brand or product
        tone (str): Tone/style of the taglines

    Returns:
        list[str]: List of 20 AI-generated taglines
    """

    if not brand_idea or len(brand_idea.strip()) < 5:
        raise ValueError("Brand idea must be at least 5 characters long.")

    prompt = f"""
You are a professional brand strategist.

Generate EXACTLY 20 unique, high-quality brand taglines.

Rules:
- Each tagline must be short (max 8 words)
- No numbering
- No bullet points
- No emojis
- No quotes
- No explanations
- Each tagline on a new line

Brand idea:
{brand_idea}

Tone:
{tone}
"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You generate branding content only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.9,
            max_tokens=300
        )

        raw_text = response.choices[0].message.content.strip()

        # Split lines and clean
        taglines = [
            line.strip()
            for line in raw_text.split("\n")
            if line.strip()
        ]

        # Enforce exactly 20 results
        return taglines[:20]

    except Exception as e:
        print("AI Error:", e)
        return []

def generate_brand_descriptions_ai(brand_idea: str, tone: str = "professional") -> dict:
    """
    Generates brand descriptions in two styles:
    - short: 2–3 line pitch-style descriptions (5 options)
    - long: short paragraph descriptions (5 options)

    Returns:
        {
          "short": [str, ...],
          "long": [str, ...]
        }
    """

    if not brand_idea or len(brand_idea.strip()) < 5:
        raise ValueError("Brand idea must be at least 5 characters long.")

    prompt = f"""
You are a professional brand strategist.

Generate brand descriptions in TWO sections.

Rules:
- No numbering
- No bullet points
- No emojis
- No quotes
- Each item on a new line

SECTION 1: SHORT
Generate exactly 5 short brand descriptions (2–3 lines each).

SECTION 2: LONG
Generate exactly 5 paragraph-style brand descriptions.

Brand idea:
{brand_idea}

Tone:
{tone}
"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You generate branding content only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.8,
            max_tokens=500
        )

        raw = response.choices[0].message.content.strip()

        # Split sections
        parts = raw.split("SECTION 2:")
        short_block = parts[0].replace("SECTION 1:", "").strip()
        long_block = parts[1].strip() if len(parts) > 1 else ""

        short_list = [l.strip() for l in short_block.split("\n") if l.strip()][:5]
        long_list = [l.strip() for l in long_block.split("\n") if l.strip()][:5]

        return {
            "short": short_list,
            "long": long_list
        }

    except Exception as e:
        print("AI Error:", e)
        return {"short": [], "long": []}

def generate_brand_voice_ai(brand_idea: str, audience: str) -> dict:
    """
    Generates brand voice in two formats:
    - styles: list of voice styles with short explanations
    - guidelines: paragraph-style voice guidelines

    Returns:
        {
          "styles": [str, ...],
          "guidelines": [str, ...]
        }
    """

    if not brand_idea or len(brand_idea.strip()) < 5:
        raise ValueError("Brand idea must be at least 5 characters long.")

    prompt = f"""
You are a brand communication expert.

Generate brand voice content in TWO sections.

Rules:
- No numbering
- No bullet points
- No emojis
- No quotes
- Each item on a new line

SECTION 1: VOICE STYLES
Generate exactly 6 brand voice styles.
Each style should include:
- A short style name
- A 1–2 line explanation

SECTION 2: VOICE GUIDELINES
Generate exactly 4 paragraph-style brand voice guidelines.

Brand idea:
{brand_idea}

Target audience:
{audience}
"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You generate brand voice content only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.75,
            max_tokens=600
        )

        raw = response.choices[0].message.content.strip()

        parts = raw.split("SECTION 2:")
        styles_block = parts[0].replace("SECTION 1:", "").strip()
        guidelines_block = parts[1].strip() if len(parts) > 1 else ""

        styles = [l.strip() for l in styles_block.split("\n") if l.strip()][:6]
        guidelines = [l.strip() for l in guidelines_block.split("\n") if l.strip()][:4]

        return {
            "styles": styles,
            "guidelines": guidelines
        }

    except Exception as e:
        print("AI Error:", e)
        return {"styles": [], "guidelines": []}

def generate_color_palettes_ai(brand_name: str, industry: str) -> dict:
    """
    Generates color palettes grouped into categories:
    - simple
    - elegant
    - bold
    - professional

    Each category contains exactly 3 palettes.
    Each palette contains 3 colors with hex codes.

    Returns:
    {
      "simple": [[("#hex", "#hex", "#hex"), ...]],
      "elegant": [...],
      "bold": [...],
      "professional": [...]
    }
    """

    prompt = f"""
You are a professional brand and UI color expert.

Generate website + brand color palettes.

Rules:
- Create EXACTLY 4 sections:
  SIMPLE
  ELEGANT
  BOLD
  PROFESSIONAL

- Under EACH section, generate EXACTLY 3 color palettes
- Each palette must have EXACTLY 3 colors
- Use HEX color codes only
- Format STRICTLY like this:

SIMPLE
#FFFFFF, #E5E7EB, #93C5FD
#F8FAFC, #CBD5E1, #60A5FA
#F1F5F9, #E2E8F0, #3B82F6

ELEGANT
#0F172A, #334155, #C7A14A
...

No numbering
No explanations
No extra text

Brand name:
{brand_name}

Industry:
{industry}
"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You generate only color palettes."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )

        raw = response.choices[0].message.content.strip()

        sections = {"simple": [], "elegant": [], "bold": [], "professional": []}
        current = None

        for line in raw.splitlines():
            line = line.strip()

            if line.upper() in ["SIMPLE", "ELEGANT", "BOLD", "PROFESSIONAL"]:
                current = line.lower()
                continue

            if line.startswith("#") and current:
                colors = [c.strip() for c in line.split(",")]
                if len(colors) == 3:
                    sections[current].append(colors)

        return sections

    except Exception as e:
        print("AI Color Error:", e)
        return {
            "simple": [],
            "elegant": [],
            "bold": [],
            "professional": []
        }
# -------------------------
# BRAND BASICS AI ENGINE
# -------------------------

def generate_fonts_ai(brand_name, industry, tone):
    try:
        prompt = f"""
You are a branding expert.

Generate 8 professional FONT PAIRS.
Each pair must include:
- Heading Font
- Body Font
- Short usage note (1 line)

Rules:
- Clean
- Modern
- Suitable for real products
- No emojis
- No markdown
- Plain text only

Brand Name: {brand_name}
Industry: {industry}
Brand Tone: {tone}

Format EXACTLY like this:

PAIR 1
Heading: Font Name
Body: Font Name
Usage: short line

PAIR 2
Heading: Font Name
Body: Font Name
Usage: short line
"""

        response = model.generate_content(prompt)
        raw = response.text.strip()

        pairs = []
        current = {}

        for line in raw.splitlines():
            line = line.strip()

            if line.startswith("PAIR"):
                if current:
                    pairs.append(current)
                current = {}
            elif line.lower().startswith("heading"):
                current["heading"] = line.split(":", 1)[1].strip()
            elif line.lower().startswith("body"):
                current["body"] = line.split(":", 1)[1].strip()
            elif line.lower().startswith("usage"):
                current["usage"] = line.split(":", 1)[1].strip()

        if current:
            pairs.append(current)

        return pairs

    except Exception as e:
        print("Fonts AI Error:", e)
        return []


# -------------------------
# BASIC ROUTES (NO AI YET)
# -------------------------

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/taglines", methods=["GET", "POST"])
def taglines():
    taglines_result = []

    if request.method == "POST":
        brand_idea = request.form.get("brand_idea")
        tone = request.form.get("tone", "professional")

        if brand_idea:
            taglines_result = generate_taglines_ai(
                brand_idea=brand_idea,
                tone=tone
            )

    return render_template(
        "taglines.html",
        taglines=taglines_result
    )




@app.route("/descriptions", methods=["GET", "POST"])
def descriptions():
    short_desc = []
    long_desc = []

    if request.method == "POST":
        brand_idea = request.form.get("brand_idea")
        tone = request.form.get("tone", "professional")

        if brand_idea:
            result = generate_brand_descriptions_ai(
                brand_idea=brand_idea,
                tone=tone
            )
            short_desc = result.get("short", [])
            long_desc = result.get("long", [])
    
    return render_template(
        "descriptions.html",
        short_descriptions=short_desc,
        long_descriptions=long_desc
    )


@app.route("/voice", methods=["GET", "POST"])
def voice():
    voice_styles = []
    voice_guidelines = []

    if request.method == "POST":
        brand_idea = request.form.get("brand_idea")
        audience = request.form.get("audience")

        if brand_idea and audience:
            result = generate_brand_voice_ai(
                brand_idea=brand_idea,
                audience=audience
            )
            voice_styles = result.get("styles", [])
            voice_guidelines = result.get("guidelines", [])

    return render_template(
        "voice.html",
        voice_styles=voice_styles,
        voice_guidelines=voice_guidelines
    )


@app.route("/colors", methods=["GET", "POST"])
def colors():
    palettes = {
        "simple": [],
        "elegant": [],
        "bold": [],
        "professional": []
    }

    if request.method == "POST":
        brand_name = request.form.get("brand_name")
        industry = request.form.get("industry")

        if brand_name and industry:
            palettes = generate_color_palettes_ai(
                brand_name=brand_name,
                industry=industry
            )

    return render_template(
        "colors.html",
        palettes=palettes
    )


# -------------------------
# FONTS PAGE
# -------------------------

@app.route("/fonts", methods=["GET", "POST"])
def fonts():
    font_results = []

    if request.method == "POST":
        brand_name = request.form.get("brand_name")
        industry = request.form.get("industry")
        tone = request.form.get("tone")

        if brand_name and industry:
            font_results = generate_fonts_ai(
                brand_name=brand_name,
                industry=industry,
                tone=tone or "professional"
            )

    return render_template(
        "fonts.html",
        fonts=font_results
    )


@app.route("/bio")
def bio():
    return "<h1>Social Bio Generator (Coming Soon)</h1>"

@app.route("/hashtags")
def hashtags():
    return "<h1>Hashtag Generator (Coming Soon)</h1>"

@app.route("/final-kit")
def final_kit():
    return "<h1>Final Brand Kit (Coming Soon)</h1>"


if __name__ == "__main__":
    app.run(debug=True)
