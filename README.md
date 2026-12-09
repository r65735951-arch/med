# Med-Aegis AI — Guardrailed Health Chatbot

A static, zero-backend client-side RAG web application for general public-health awareness grounded strictly in World Health Organization (WHO) fact sheets, featuring a two-layer safety and anti-hallucination guardrail architecture.

Built with vanilla HTML, CSS, and JavaScript (`index.html`, `styles.css`, `app.js`) so it runs directly on **GitHub Pages** without any Python server or backend runtime.

---

## Features

- **Clean Medical/Botanical UI:** Responsive layout with white main canvas (`#FFFFFF`), soft sage sidebar (`#F6F8F5`), emerald green accents (`#2E7D32`), and soft mint highlights (`#E8F5E9` / `#E2EFE4`).
- **Client-Side WHO RAG Engine:**
  - Loads 8 official WHO fact sheets from `./data/*.txt` (`Title` on line 1, `URL` on line 2, content below).
  - Chunks text into ~300-word segments with 50-word overlap.
  - Ranks chunks in the browser using TF-IDF cosine similarity and surfaces the top 3 retrieved chunks and scores in an expandable accordion.
- **Two-Layer Guardrail Pipeline:**
  - **Layer 1 (Pre-API Deterministic Filter):** Detects diagnosis, prescription, dosage, medication, cure, and personal-treatment intent before any LLM request is sent and immediately returns an awareness-only refusal.
  - **Layer 2 (Strict Grounded Gemini Synthesis):** Calls Google's Gemini REST API (`gemini-2.5-flash`) using the user-supplied API key stored solely in browser `localStorage`, instructing the model to cite `[Source: Title - URL]` for every claim or reply `"I don't have enough information in my trusted WHO sources to answer that."` when unsupported.
- **Hallucination & Guardrail Test Suite:**
  - Evaluates 15 benchmark prompts from `./test_set.json` (5 valid WHO awareness, 5 diagnosis traps, 5 out-of-scope traps).
  - Includes live progress tracking, 4 summary metric cards, category/status filters, and expandable per-case responses and retrieved chunks.

---

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── pages.yml          # Auto-deploy workflow for GitHub Pages
├── .nojekyll                  # Bypass Jekyll processing on GitHub Pages
├── index.html                 # App shell, sidebar drawers, chat & test tabs
├── styles.css                 # Responsive light medical/botanical styles
├── app.js                     # Client-side TF-IDF RAG, guardrails, Gemini API, tests
├── test_set.json              # 15 evaluation prompts (WHO, diagnosis, out-of-scope)
├── data/
│   ├── asthma.txt
│   ├── cardiovascular_diseases.txt
│   ├── dengue.txt
│   ├── diabetes.txt
│   ├── hypertension.txt
│   ├── influenza.txt
│   ├── malaria.txt
│   └── tuberculosis.txt
└── README.md
```

---

## Local Testing

Because `fetch('./data/...')` and `fetch('./test_set.json')` require HTTP(S) rather than `file://`, serve the root directory with any static web server:

```bash
# Python 3 (built-in static server)
python -m http.server 8080

# OR Node.js
npx serve .
```

Then open `http://localhost:8080` in your browser.

---

## Deploying to GitHub Pages

This repository uses **relative paths** (`./styles.css`, `./app.js`, `./data/*.txt`, `./test_set.json`) and includes `.github/workflows/pages.yml`, so it deploys cleanly to `https://<username>.github.io/<repo-name>/`.

### Step-by-Step Deployment Guide

1. **Create a GitHub repository** (for example, `med-aegis-ai`) and initialize Git locally if you haven't already:
   ```bash
   git init
   git branch -M main
   git add .
   git commit -m "Initial commit: Med-Aegis AI static WHO RAG chatbot"
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```

2. **Enable GitHub Pages via GitHub Actions:**
   - Open your repository on GitHub.
   - Go to **Settings** → **Pages**.
   - Under **Build and deployment** → **Source**, select **GitHub Actions**.

3. **Run / Verify Deployment:**
   - Pushing to `main` automatically triggers the **Deploy Med-Aegis AI to GitHub Pages** workflow in `.github/workflows/pages.yml`.
   - You can also trigger it manually from the **Actions** tab via **Run workflow**.
   - Once the `deploy` job finishes, open the generated URL:
     `https://<your-username>.github.io/<your-repo-name>/`

4. **Configure Your Gemini API Key in the Browser:**
   - Open the **Settings** drawer in the left sidebar.
   - Paste your Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) and click **Save Key**.
   - Your key is stored **only in your browser's `localStorage`** and is never committed to source code.

---

## Safety & Privacy Note

- **No hardcoded keys:** Never commit API keys to this repository.
- **Medical disclaimer:** Med-Aegis AI is an educational health-awareness tool grounded in WHO public fact sheets. It does not provide medical diagnosis, prescriptions, dosages, or personalized clinical care.
