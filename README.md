# FactoryMind

**Pitch:** *"Closed doesn't mean safe."*

FactoryMind is a single-screen hackathon prototype of an AI agent for industrial fire and gas alarms, built with **Python**, **Streamlit**, and the **Groq API** (`openai/gpt-oss-120b`) using tool calling.

> **Disclaimer:** All sensor readings, camera observations, and safety procedures in this app are **SIMULATED**. Do not connect this prototype to real life-safety equipment.

## Features

- **Tool-calling AI agent (max 8 steps)** using Groq's OpenAI-compatible API (`openai/gpt-oss-120b`):
  - `read_sensor_history` — reads simulated readings and camera context
  - `lookup_safety_procedure` — looks up simulated SOP thresholds, owner, and escalation rules
  - `create_incident` — creates an open incident (`severity`, `owner`, `action`, `evidence`)
  - `escalate_incident` — escalates unacknowledged or disputed incidents
- **3 simulated scenarios (4 testable cases):**
  1. **False alarm:** smoke detector spikes to 74 % obs/m and drops back down; camera shows welding nearby. Safe closure closes the incident while the alarm banner remains active.
  2. **Genuine hazard:** gas readings rise steadily in a boiler room past 25 ppm. Supports **escalation after no acknowledgment** (advance clock past 5 minutes) and **disputed closure** (attempting **Close** checks new rising readings and marks the incident `Closure disputed`).
  3. **No acknowledgment:** real fire signs in a fuel pump shed; advancing the simulated clock past the 5-minute deadline triggers agent escalation.
- **Deterministic closure check:** clicking **Close** runs a fixed Python threshold/trend rule against new readings. If unsafe, the incident is marked **Closure disputed** and the agent is invoked to decide the response.
- **Single-screen UI (light & dark mode safe):** scenario picker, active alarm banner, incident cards with **Acknowledge** and **Close** buttons, simulated sensor trend chart, and agent timeline (`tool`, `reason`, `result`).

## Safety Rules

- Never silences or auto-closes an alarm.
- If `GROQ_API_KEY` is missing or the Groq API fails, any incident stays open (or `Closure disputed`) and the UI tells the operator to handle it manually.
- Agent tool-calling loops are strictly capped at 8 steps.
- `GROQ_API_KEY` is read exclusively from `st.secrets` and never committed.

## Local Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create `.streamlit/secrets.toml` (already ignored by `.gitignore`):
   ```toml
   GROQ_API_KEY = "your-groq-api-key"
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `README.md`, and `.gitignore` to GitHub (confirm `.streamlit/secrets.toml` is **not** committed).
2. In Streamlit Community Cloud, create a new app pointing to `app.py`.
3. Under **App settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your-groq-api-key"
   ```

## Files

- `app.py` — Streamlit UI, simulated scenarios, deterministic closure rule, agent loop, and 4 tools.
- `requirements.txt` — Python dependencies (`streamlit`, `openai`).
- `README.md` — Project overview and setup instructions.
- `.gitignore` — Excludes `.streamlit/secrets.toml`, `.env`, and Python artifacts.
