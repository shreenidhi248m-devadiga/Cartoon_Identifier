# Cartoon_Identifier

A Flask web application that identifies cartoon and animated characters from uploaded images using Pillow and Google Gemini (`gemini-3.5-flash-lite`) with structured Pydantic JSON output.

## Features

- Drag-and-drop and click-to-upload support for `JPG`, `JPEG`, `PNG`, and `WEBP` images (max 12 MB).
- Image preview before identification and responsive modern UI.
- In-memory Pillow processing:
  - Verifies genuine image files
  - Auto-corrects orientation (EXIF transpose)
  - Resizes to a maximum of 1024 px
  - Converts to JPEG (compositing transparent images cleanly onto white)
  - Strips hidden metadata including EXIF and GPS/location data
  - Never permanently stores uploaded images
- Structured 12-field JSON response validated with Pydantic:
  `clues`, `is_cartoon`, `what_it_shows`, `possible_characters`, `name`, `confidence`, `description`, `cartoon_series`, `creator_or_studio`, `personality`, `special_features`, `famous_quote`.
- Clear error handling for unsupported formats, invalid/corrupted images, files over 12 MB, missing API keys, rate limits (`429`), connectivity errors, and invalid AI responses.

## Project Structure

```text
Cartoon_Identifier/
├── app.py
├── templates/
│   └── index.html
├── requirements.txt
├── .gitignore
├── README.md
└── .env            # Local only (not committed)
```

## Setup (Windows CMD)

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file with your Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

## Run

```cmd
python app.py
```

Open `http://127.0.0.1:5000` in your browser.
