"""FactoryMind: AI agent for industrial fire and gas alarms.

Pitch: "Closed doesn't mean safe."
All sensor readings, camera notes, and safety procedures are SIMULATED.
"""

from __future__ import annotations

import html
import json
from typing import Any, Callable

from openai import OpenAI
import streamlit as st

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"
MAX_AGENT_STEPS = 8
ACK_DEADLINE_MINUTES = 5

SYSTEM_PROMPT = """You are FactoryMind, an industrial fire and gas alarm AI agent.
Core principle: "Closed doesn't mean safe."

All data provided by tools is SIMULATED for demonstration.

HARD SAFETY RULES (never violate):
1. NEVER silence an alarm or auto-close an incident.
2. Always gather evidence before acting: call read_sensor_history and
   lookup_safety_procedure before creating or escalating an incident.
3. Choose the next tool based on previous tool results.
4. Keep every tool call's `reason` short, factual, and grounded in prior results.
5. Create an incident with clear severity, owner, action, and evidence when
   handling a new alarm if no open incident exists for it yet.
6. Escalate immediately if:
   - An unacknowledged genuine fire/gas alarm passes the 5-minute deadline, OR
   - A closure attempt was disputed because new readings are still unsafe.
7. For a false alarm (e.g., brief spike + welding visible on camera + safe drop),
   still create a Low/Advisory incident for human review and audit — do NOT
   silence the alarm or auto-close it.

End with a concise 1-2 sentence operational summary for the operator."""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_sensor_history",
            "description": (
                "Read simulated sensor history (and camera note if available) "
                "for the active alarm's sensor."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sensor_id": {
                        "type": "string",
                        "description": "Sensor identifier, e.g. 'SMK-104'.",
                    },
                    "window_minutes": {
                        "type": "integer",
                        "description": "How many recent simulated minutes to inspect.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Brief rationale for calling this tool now.",
                    },
                },
                "required": ["sensor_id", "window_minutes", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_safety_procedure",
            "description": (
                "Look up the simulated plant safety procedure (thresholds, "
                "owner, required action, and escalation rules) for an alarm type."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "alarm_type": {
                        "type": "string",
                        "description": "Alarm category: 'smoke', 'gas', or 'fire'.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Brief rationale for calling this tool now.",
                    },
                },
                "required": ["alarm_type", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_incident",
            "description": (
                "Create an open incident record for human review. Never closes "
                "or silences the alarm."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "severity": {
                        "type": "string",
                        "enum": ["Low", "Medium", "High", "Critical"],
                        "description": "Assessed incident severity.",
                    },
                    "owner": {
                        "type": "string",
                        "description": "Responsible role or team.",
                    },
                    "action": {
                        "type": "string",
                        "description": "Recommended immediate human action.",
                    },
                    "evidence": {
                        "type": "string",
                        "description": "Concise evidence from sensor/camera/SOP tools.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Brief rationale for calling this tool now.",
                    },
                },
                "required": ["severity", "owner", "action", "evidence", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_incident",
            "description": (
                "Escalate an existing open or disputed incident to a higher "
                "authority role. Never silences or closes the alarm."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "incident_id": {
                        "type": "string",
                        "description": "ID of the incident to escalate.",
                    },
                    "target_role": {
                        "type": "string",
                        "description": "Escalation target, e.g. 'Plant Safety Lead'.",
                    },
                    "escalation_reason": {
                        "type": "string",
                        "description": "Why escalation is required now.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Brief rationale for calling this tool now.",
                    },
                },
                "required": [
                    "incident_id",
                    "target_role",
                    "escalation_reason",
                    "reason",
                ],
            },
        },
    },
]

SIMULATED_PROCEDURES: dict[str, dict[str, Any]] = {
    "smoke": {
        "sop_id": "SOP-SMK-01 (SIMULATED)",
        "threshold": 50.0,
        "unit": "% obs/m",
        "owner": "Area Safety Technician",
        "action": (
            "Verify detector area visually, confirm authorized hot-work permit, "
            "and check readings remain below 50 % obs/m before operator closure."
        ),
        "escalation_target": "Shift Supervisor",
        "ack_deadline_minutes": ACK_DEADLINE_MINUTES,
        "policy": "Never silence or auto-close alarms.",
    },
    "gas": {
        "sop_id": "SOP-GAS-02 (SIMULATED)",
        "threshold": 25.0,
        "unit": "ppm",
        "owner": "Boiler Room Lead Operator",
        "action": (
            "Isolate suspected leak source, ventilate space, clear non-essential "
            "personnel, and keep incident open until readings stay below 25 ppm."
        ),
        "escalation_target": "Plant Safety Lead & Hazmat Team",
        "ack_deadline_minutes": ACK_DEADLINE_MINUTES,
        "policy": "Never silence or auto-close alarms.",
    },
    "fire": {
        "sop_id": "SOP-FIR-03 (SIMULATED)",
        "threshold": 60.0,
        "unit": "°C",
        "owner": "Emergency Response Coordinator",
        "action": (
            "Confirm fire signs, notify fire brigade, evacuate affected zone, "
            "and escalate immediately if unacknowledged past 5 minutes."
        ),
        "escalation_target": "Site Emergency Director & Fire Brigade",
        "ack_deadline_minutes": ACK_DEADLINE_MINUTES,
        "policy": "Never silence or auto-close alarms.",
    },
}

SCENARIOS: dict[str, dict[str, Any]] = {
    "false_alarm": {
        "key": "false_alarm",
        "label": "1. False alarm — Welding near smoke detector",
        "name": "Smoke Spike (Welding Nearby)",
        "alarm_id": "ALM-101",
        "alarm_type": "smoke",
        "zone": "Welding Bay B",
        "sensor_id": "SMK-104",
        "unit": "% obs/m",
        "safe_threshold": 50.0,
        "headline": "SIMULATED SMOKE ALARM — Welding Bay B (SMK-104)",
        "summary": (
            "Smoke detector spiked to 74 % obs/m and quickly dropped to 9 % obs/m. "
            "Camera shows active welding nearby."
        ),
        "camera_note": (
            "SIMULATED CAMERA: Welding arc and sparks ~2 m from SMK-104 during "
            "the brief spike; no lingering smoke or flame."
        ),
        "initial_readings": [
            {"min": 0, "value": 8.0},
            {"min": 1, "value": 11.0},
            {"min": 2, "value": 68.0},
            {"min": 3, "value": 74.0},
            {"min": 4, "value": 32.0},
            {"min": 5, "value": 14.0},
            {"min": 6, "value": 9.0},
        ],
        "recheck_readings": [
            {"min": 7, "value": 8.5},
            {"min": 8, "value": 8.0},
        ],
        "has_clock_escalation": False,
    },
    "genuine_hazard": {
        "key": "genuine_hazard",
        "label": "2. Genuine hazard — Rising gas in boiler room",
        "name": "Rising Gas Leak (Boiler Room)",
        "alarm_id": "ALM-204",
        "alarm_type": "gas",
        "zone": "Boiler Room 2",
        "sensor_id": "GAS-207",
        "unit": "ppm",
        "safe_threshold": 25.0,
        "headline": "SIMULATED GAS ALARM — Boiler Room 2 (GAS-207)",
        "summary": (
            "Combustible gas readings are rising steadily past the 25 ppm limit. "
            "Advance the clock past 5 min to escalate without acknowledgment, or "
            "try to close to trigger the disputed-closure rule check."
        ),
        "camera_note": (
            "SIMULATED CAMERA: Faint haze near flange valve V-12 in Boiler Room 2; "
            "no hot-work permit active."
        ),
        "initial_readings": [
            {"min": 0, "value": 10.0},
            {"min": 1, "value": 16.0},
            {"min": 2, "value": 23.0},
            {"min": 3, "value": 31.0},
            {"min": 4, "value": 42.0},
            {"min": 5, "value": 54.0},
        ],
        "recheck_readings": [
            {"min": 6, "value": 63.0},
            {"min": 7, "value": 71.0},
        ],
        "has_clock_escalation": True,
    },
    "no_ack": {
        "key": "no_ack",
        "label": "3. No acknowledgment — Real fire past 5-minute deadline",
        "name": "Unacknowledged Fire (Fuel Pump Shed)",
        "alarm_id": "ALM-309",
        "alarm_type": "fire",
        "zone": "Fuel Pump Shed",
        "sensor_id": "FIR-309",
        "unit": "°C",
        "safe_threshold": 60.0,
        "headline": "SIMULATED FIRE ALARM — Fuel Pump Shed (FIR-309)",
        "summary": (
            "Real fire signs detected. Advance the simulated clock past the "
            "5-minute acknowledgment deadline to watch the agent escalate."
        ),
        "camera_note": (
            "SIMULATED CAMERA: Visible flame and dark smoke rising behind pump "
            "manifold P-3."
        ),
        "initial_readings": [
            {"min": 0, "value": 34.0},
            {"min": 1, "value": 48.0},
            {"min": 2, "value": 66.0},
            {"min": 3, "value": 78.0},
            {"min": 4, "value": 86.0},
        ],
        "recheck_readings": [
            {"min": 5, "value": 91.0},
            {"min": 6, "value": 96.0},
        ],
        "has_clock_escalation": True,
    },
}

# Theme-safe industrial control-room CSS:
# - Uses translucent rgba fills and inherits Streamlit --text-color so light
#   and dark themes both stay crisp and high-contrast.
# - CSS-only animations with prefers-reduced-motion respected.
# - Responsive layout rules for narrow screens.
THEME_SAFE_CSS = """
<style>
@keyframes fm-fade-in {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fm-pulse-alarm {
    0%, 100% { box-shadow: 0 0 0 0 rgba(220, 38, 38, 0.34); }
    50%      { box-shadow: 0 0 0 6px rgba(220, 38, 38, 0.04); }
}
@keyframes fm-pulse-escalated {
    0%, 100% { box-shadow: 0 0 0 0 rgba(234, 88, 12, 0.34); }
    50%      { box-shadow: 0 0 0 6px rgba(234, 88, 12, 0.04); }
}
@keyframes fm-dot-blink {
    0%, 100% { opacity: 1; }
    50%      { opacity: 0.32; }
}

.fm-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 0.75rem 1.25rem;
    padding: 0.25rem 0 0.85rem 0;
    border-bottom: 1px solid rgba(128, 128, 128, 0.24);
    margin-bottom: 0.9rem;
}
.fm-brand-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.1;
    margin: 0;
}
.fm-pitch {
    font-size: 0.96rem;
    font-weight: 600;
    margin-top: 0.25rem;
    opacity: 0.92;
}
.fm-mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-variant-numeric: tabular-nums;
}

/* Status strip: Alarm state | Open incidents | Simulated clock */
.fm-status-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.65rem;
    margin: 0.15rem 0 0.85rem 0;
}
.fm-stat-tile {
    border: 1px solid rgba(128, 128, 128, 0.28);
    border-radius: 0.55rem;
    padding: 0.6rem 0.8rem;
    background: rgba(128, 128, 128, 0.07);
}
.fm-stat-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.72;
    margin-bottom: 0.2rem;
}
.fm-stat-value {
    font-size: 0.98rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    display: flex;
    align-items: center;
    gap: 0.4rem;
    flex-wrap: wrap;
}
.fm-stat-normal   { border-color: rgba(22, 163, 74, 0.45); background: rgba(22, 163, 74, 0.08); }
.fm-stat-alarm    { border-color: rgba(217, 119, 6, 0.52); background: rgba(217, 119, 6, 0.09); }
.fm-stat-disputed { border-color: rgba(220, 38, 38, 0.62); background: rgba(220, 38, 38, 0.11); }
.fm-stat-escalated { border-color: rgba(234, 88, 12, 0.6); background: rgba(234, 88, 12, 0.11); }

.fm-live-dot {
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
    background: #dc2626;
    animation: fm-dot-blink 1.6s ease-in-out infinite;
}
.fm-live-dot-ok { background: #16a34a; animation: none; }
.fm-live-dot-warn { background: #ea580c; }

/* Semantic badges */
.fm-badge {
    display: inline-block;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin-right: 0.35rem;
    margin-bottom: 0.25rem;
    border: 1px solid rgba(128, 128, 128, 0.35);
    background: rgba(128, 128, 128, 0.12);
    white-space: nowrap;
}
.fm-badge-normal    { background: rgba(22, 163, 74, 0.15); border-color: rgba(22, 163, 74, 0.55); }
.fm-badge-alarm     { background: rgba(217, 119, 6, 0.16); border-color: rgba(217, 119, 6, 0.55); }
.fm-badge-escalated { background: rgba(234, 88, 12, 0.18); border-color: rgba(234, 88, 12, 0.62); }
.fm-badge-disputed  { background: rgba(220, 38, 38, 0.18); border-color: rgba(220, 38, 38, 0.65); }
.fm-badge-info      { background: rgba(37, 99, 235, 0.14); border-color: rgba(37, 99, 235, 0.5); }

/* Keep backward-compatible aliases */
.fm-badge-danger { background: rgba(220, 38, 38, 0.18); border-color: rgba(220, 38, 38, 0.62); }
.fm-badge-warn   { background: rgba(217, 119, 6, 0.16); border-color: rgba(217, 119, 6, 0.55); }
.fm-badge-ok     { background: rgba(22, 163, 74, 0.15); border-color: rgba(22, 163, 74, 0.55); }

/* Alarm & state banners */
.fm-alarm-banner {
    padding: 0.95rem 1.15rem;
    border-radius: 0.65rem;
    border: 1px solid rgba(220, 38, 38, 0.55);
    border-left: 6px solid #dc2626;
    background: rgba(220, 38, 38, 0.10);
    margin: 0.55rem 0 1rem 0;
    animation: fm-pulse-alarm 2.4s ease-in-out infinite;
}
.fm-alarm-banner-escalated {
    border-color: rgba(234, 88, 12, 0.62);
    border-left-color: #ea580c;
    background: rgba(234, 88, 12, 0.11);
    animation: fm-pulse-escalated 2.2s ease-in-out infinite;
}
.fm-alarm-banner-disputed {
    border-color: rgba(220, 38, 38, 0.78);
    border-left-color: #b91c1c;
    background: rgba(220, 38, 38, 0.14);
    animation: fm-pulse-alarm 1.8s ease-in-out infinite;
}
.fm-alarm-title {
    font-size: 1.04rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    margin-bottom: 0.3rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.fm-meta {
    font-size: 0.87rem;
    line-height: 1.45;
    opacity: 0.92;
}
.fm-camera {
    margin-top: 0.25rem;
    font-size: 0.85rem;
    font-weight: 600;
}

/* State callout strip inside incident cards */
.fm-inline-banner {
    padding: 0.45rem 0.7rem;
    border-radius: 0.45rem;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin: 0.45rem 0 0.55rem 0;
    border-left: 4px solid #dc2626;
    background: rgba(220, 38, 38, 0.14);
}
.fm-inline-banner-disputed {
    border-left-color: #b91c1c;
    background: rgba(220, 38, 38, 0.16);
    animation: fm-pulse-alarm 2s ease-in-out infinite;
}
.fm-inline-banner-escalated {
    border-left-color: #ea580c;
    background: rgba(234, 88, 12, 0.15);
    animation: fm-pulse-escalated 2.4s ease-in-out infinite;
}

/* Incident detail grid */
.fm-kv-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.45rem;
    margin: 0.4rem 0 0.6rem 0;
}
.fm-kv {
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-radius: 0.4rem;
    padding: 0.38rem 0.55rem;
    background: rgba(128, 128, 128, 0.06);
}
.fm-kv-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.72;
}
.fm-kv-value {
    font-size: 0.86rem;
    font-weight: 600;
    margin-top: 0.08rem;
    word-break: break-word;
}
.fm-inc-body {
    font-size: 0.88rem;
    line-height: 1.48;
    margin-bottom: 0.45rem;
}

/* Agent timeline step cards */
.fm-step-card {
    border: 1px solid rgba(128, 128, 128, 0.26);
    border-left: 4px solid rgba(37, 99, 235, 0.72);
    border-radius: 0.5rem;
    padding: 0.65rem 0.85rem;
    margin-bottom: 0.6rem;
    background: rgba(128, 128, 128, 0.05);
    opacity: 0;
    animation: fm-fade-in 0.38s ease-out forwards;
}
.fm-step-card-normal    { border-left-color: rgba(22, 163, 74, 0.8); }
.fm-step-card-alarm     { border-left-color: rgba(217, 119, 6, 0.82); }
.fm-step-card-escalated { border-left-color: rgba(234, 88, 12, 0.88); }
.fm-step-card-disputed  { border-left-color: rgba(220, 38, 38, 0.9); background: rgba(220, 38, 38, 0.06); }
.fm-step-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.25rem;
    margin-bottom: 0.3rem;
}
.fm-step-line {
    font-size: 0.86rem;
    line-height: 1.44;
    margin-top: 0.16rem;
    word-break: break-word;
}
.fm-step-key {
    font-weight: 700;
    opacity: 0.82;
}

/* Narrow-screen responsiveness */
@media (max-width: 768px) {
    .fm-status-strip,
    .fm-kv-grid {
        grid-template-columns: 1fr;
    }
    .fm-brand-title {
        font-size: 1.45rem;
    }
    .fm-alarm-banner,
    .fm-step-card {
        padding: 0.68rem 0.78rem;
    }
}

/* Respect reduced-motion accessibility preferences */
@media (prefers-reduced-motion: reduce) {
    .fm-alarm-banner,
    .fm-alarm-banner-escalated,
    .fm-alarm-banner-disputed,
    .fm-inline-banner-disputed,
    .fm-inline-banner-escalated,
    .fm-live-dot,
    .fm-live-dot-warn,
    .fm-step-card {
        animation: none !important;
        opacity: 1 !important;
        transform: none !important;
    }
}
</style>
"""


def get_groq_api_key() -> str | None:
    """Safely read GROQ_API_KEY from st.secrets without crashing if missing."""
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None
    if not key or not str(key).strip():
        return None
    return str(key).strip()


def format_sim_time(minutes: int) -> str:
    """Format elapsed simulated minutes as T+MM:00."""
    return f"T+{minutes:02d}:00"


def new_scenario_state(scenario_key: str) -> dict[str, Any]:
    """Build fresh simulated session state for a chosen scenario."""
    return {
        "scenario_key": scenario_key,
        "alarm_active": True,  # Never silenced or auto-closed by the agent.
        "sim_minutes": 0,
        "recheck_active": False,
        "incidents": [],
        "timeline": [],
        "api_error": None,
        "agent_summary": "",
        "closure_verdict": None,
    }


def check_closure_safety(
    scenario: dict[str, Any], new_readings: list[dict[str, float]]
) -> tuple[bool, str]:
    """Deterministic Python rule that decides if an incident is safe to close."""
    if not new_readings:
        return False, "No new sensor readings available; refusing closure."

    threshold = float(scenario["safe_threshold"])
    unit = scenario["unit"]
    latest = float(new_readings[-1]["value"])
    recent_peak = max(float(r["value"]) for r in new_readings[-2:])

    if latest >= threshold:
        return (
            False,
            f"Latest reading {latest:g} {unit} is at or above safe threshold "
            f"{threshold:g} {unit}.",
        )
    if recent_peak >= threshold:
        return (
            False,
            f"Recent reading peak {recent_peak:g} {unit} is still at or above "
            f"safe threshold {threshold:g} {unit}.",
        )
    if (
        len(new_readings) >= 2
        and float(new_readings[-1]["value"]) > float(new_readings[-2]["value"])
        and latest >= threshold * 0.8
    ):
        return (
            False,
            f"Readings are still rising ({new_readings[-2]['value']:g} -> "
            f"{latest:g} {unit}) near threshold {threshold:g} {unit}.",
        )
    return (
        True,
        f"New readings stayed below safe threshold {threshold:g} {unit} "
        f"(latest: {latest:g} {unit}).",
    )


def ensure_failsafe_incident(
    state: dict[str, Any], scenario: dict[str, Any], error_msg: str
) -> dict[str, Any]:
    """Guarantee an open incident exists if the Groq API fails."""
    incidents: list[dict[str, Any]] = state["incidents"]
    active = next((inc for inc in incidents if inc["status"] != "Closed"), None)
    if active is not None:
        return active

    inc_id = f"INC-{len(incidents) + 1:03d}"
    incident = {
        "id": inc_id,
        "alarm_id": scenario["alarm_id"],
        "zone": scenario["zone"],
        "severity": "High",
        "owner": "Control Room Operator (manual)",
        "action": (
            "API unavailable — handle this alarm manually: verify field "
            "conditions and follow plant safety SOP. Do not silence or close."
        ),
        "evidence": f"Fail-safe incident kept open because agent failed: {error_msg}",
        "status": "Open",
        "acknowledged": False,
        "escalated": False,
        "escalation_target": None,
        "escalation_reason": None,
        "disputed": False,
        "closure_note": None,
        "created_at": format_sim_time(state["sim_minutes"]),
        "updated_at": format_sim_time(state["sim_minutes"]),
    }
    incidents.append(incident)
    return incident


def execute_tool(
    tool_name: str,
    args: dict[str, Any],
    state: dict[str, Any],
    scenario: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Execute one of the 4 allowed tools against simulated session state."""
    if tool_name == "read_sensor_history":
        raw_window = args.get("window_minutes")
        try:
            window = int(raw_window) if raw_window is not None else 10
        except (TypeError, ValueError):
            window = 10
        readings = (
            scenario["initial_readings"] + scenario["recheck_readings"]
            if state.get("recheck_active")
            else scenario["initial_readings"]
        )
        slice_readings = readings[-max(1, min(window, len(readings))) :]
        return (
            {
                "simulated": True,
                "sensor_id": scenario["sensor_id"],
                "zone": scenario["zone"],
                "unit": scenario["unit"],
                "safe_threshold": scenario["safe_threshold"],
                "latest_reading": slice_readings[-1]["value"],
                "readings": slice_readings,
                "camera_note": scenario["camera_note"],
                "recheck_phase": bool(state.get("recheck_active")),
            },
            False,
        )

    if tool_name == "lookup_safety_procedure":
        alarm_type = str(args.get("alarm_type", scenario["alarm_type"])).lower()
        proc = SIMULATED_PROCEDURES.get(alarm_type)
        if not proc:
            return (
                {
                    "error": f"No simulated SOP for alarm_type='{alarm_type}'.",
                    "available_types": list(SIMULATED_PROCEDURES.keys()),
                },
                True,
            )
        return {"simulated": True, **proc}, False

    if tool_name == "create_incident":
        existing_open = next(
            (inc for inc in state["incidents"] if inc["status"] != "Closed"), None
        )
        if existing_open is not None:
            return (
                {
                    "note": (
                        "An open incident already exists for this alarm; "
                        "keeping it open."
                    ),
                    "incident_id": existing_open["id"],
                    "status": existing_open["status"],
                },
                False,
            )
        inc_id = f"INC-{len(state['incidents']) + 1:03d}"
        incident = {
            "id": inc_id,
            "alarm_id": scenario["alarm_id"],
            "zone": scenario["zone"],
            "severity": str(args.get("severity", "High")),
            "owner": str(args.get("owner", "Control Room Operator")),
            "action": str(args.get("action", "Inspect zone manually.")),
            "evidence": str(args.get("evidence", "See sensor history.")),
            "status": "Open",
            "acknowledged": False,
            "escalated": False,
            "escalation_target": None,
            "escalation_reason": None,
            "disputed": False,
            "closure_note": None,
            "created_at": format_sim_time(state["sim_minutes"]),
            "updated_at": format_sim_time(state["sim_minutes"]),
        }
        state["incidents"].append(incident)
        return (
            {
                "incident_id": inc_id,
                "status": "Open",
                "severity": incident["severity"],
                "owner": incident["owner"],
                "alarm_silenced": False,
            },
            False,
        )

    if tool_name == "escalate_incident":
        target_id = str(args.get("incident_id", ""))
        incident = next(
            (inc for inc in state["incidents"] if inc["id"] == target_id), None
        )
        if incident is None:
            incident = next(
                (
                    inc
                    for inc in reversed(state["incidents"])
                    if inc["status"] != "Closed"
                ),
                None,
            )
        if incident is None:
            return ({"error": f"Incident '{target_id}' not found."}, True)
        incident["escalated"] = True
        incident["escalation_target"] = str(
            args.get("target_role", "Plant Safety Lead")
        )
        incident["escalation_reason"] = str(
            args.get("escalation_reason", "Unresolved safety risk.")
        )
        if incident["status"] != "Closure disputed":
            incident["status"] = "Escalated"
        incident["updated_at"] = format_sim_time(state["sim_minutes"])
        return (
            {
                "incident_id": incident["id"],
                "status": incident["status"],
                "escalated": True,
                "target_role": incident["escalation_target"],
                "alarm_silenced": False,
            },
            False,
        )

    return ({"error": f"Unknown tool: {tool_name}"}, True)


def summarize_tool_result(tool_name: str, result: dict[str, Any]) -> str:
    """Create a short human-readable summary of a tool result for the timeline."""
    if "error" in result:
        return f"Error: {result['error']}"
    if tool_name == "read_sensor_history":
        phase = "new readings" if result.get("recheck_phase") else "initial readings"
        return (
            f"{result['sensor_id']} latest={result['latest_reading']} {result['unit']} "
            f"(threshold {result['safe_threshold']}, {phase}); "
            f"{result['camera_note']}"
        )
    if tool_name == "lookup_safety_procedure":
        return (
            f"{result['sop_id']}: owner={result['owner']}, "
            f"threshold={result['threshold']} {result['unit']}, "
            f"escalate to {result['escalation_target']}"
        )
    if tool_name == "create_incident":
        if "note" in result:
            return f"{result['incident_id']} already {result['status']}."
        return (
            f"Created {result['incident_id']} ({result['severity']}) -> "
            f"{result['owner']} [status: Open, alarm active]"
        )
    if tool_name == "escalate_incident":
        return (
            f"Escalated {result['incident_id']} to {result['target_role']} "
            f"[status: {result['status']}, alarm active]"
        )
    return json.dumps(result)


def run_agent(
    state: dict[str, Any],
    scenario: dict[str, Any],
    trigger: str,
    context_note: str,
    client_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Run the bounded (8-step max) Groq tool-calling loop.

    On any missing key or API error, keeps the incident open and sets a
    manual-handling notice on `state["api_error"]`.
    """
    state["api_error"] = None
    api_key = get_groq_api_key()
    if not api_key and client_factory is None:
        err = (
            "GROQ_API_KEY is not configured in st.secrets. Incident stays OPEN — "
            "handle this alarm manually and follow plant SOP."
        )
        state["api_error"] = err
        inc = ensure_failsafe_incident(state, scenario, "GROQ_API_KEY missing")
        state["timeline"].append(
            {
                "step": 0,
                "tool": "api_error",
                "reason": trigger,
                "result": f"{err} (Incident {inc['id']} kept {inc['status']}.)",
                "trigger": trigger,
                "time_label": format_sim_time(state["sim_minutes"]),
                "is_error": True,
            }
        )
        state["agent_summary"] = err
        return {"ok": False, "error": err, "steps_used": 0, "summary": err}

    if client_factory is not None:
        client = client_factory(api_key or "test-key")
    else:
        client = OpenAI(base_url=GROQ_BASE_URL, api_key=api_key, timeout=30.0)

    existing_summary = [
        {
            "id": i["id"],
            "status": i["status"],
            "severity": i["severity"],
            "owner": i["owner"],
            "acknowledged": i["acknowledged"],
            "escalated": i["escalated"],
            "disputed": i["disputed"],
        }
        for i in state["incidents"]
    ]
    user_payload = {
        "simulated": True,
        "trigger": trigger,
        "context": context_note,
        "alarm_id": scenario["alarm_id"],
        "scenario_name": scenario["name"],
        "zone": scenario["zone"],
        "sensor_id": scenario["sensor_id"],
        "alarm_type": scenario["alarm_type"],
        "sim_time": format_sim_time(state["sim_minutes"]),
        "ack_deadline_minutes": ACK_DEADLINE_MINUTES,
        "existing_incidents": existing_summary,
    }
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_payload)},
    ]

    steps_used = 0
    final_summary = ""
    try:
        for step in range(1, MAX_AGENT_STEPS + 1):
            steps_used = step
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.1,
            )
            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls:
                final_summary = (
                    (msg.content or "").strip() or "Agent completed review."
                )
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                tool_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                except (json.JSONDecodeError, TypeError, ValueError) as parse_err:
                    result = {"error": f"Invalid tool arguments: {parse_err}"}
                    reason = "Argument parse failed"
                    is_err = True
                else:
                    reason = str(
                        args.get("reason", "Next step based on prior context.")
                    )
                    result, is_err = execute_tool(tool_name, args, state, scenario)

                state["timeline"].append(
                    {
                        "step": step,
                        "tool": tool_name,
                        "reason": reason,
                        "result": summarize_tool_result(tool_name, result),
                        "trigger": trigger,
                        "time_label": format_sim_time(state["sim_minutes"]),
                        "is_error": is_err,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tool_name,
                        "content": json.dumps(result),
                    }
                )
        else:
            final_summary = (
                f"Reached {MAX_AGENT_STEPS}-step agent limit. "
                "Verify open incidents manually."
            )
            state["timeline"].append(
                {
                    "step": MAX_AGENT_STEPS,
                    "tool": "step_limit",
                    "reason": f"Safety cap of {MAX_AGENT_STEPS} steps reached.",
                    "result": final_summary,
                    "trigger": trigger,
                    "time_label": format_sim_time(state["sim_minutes"]),
                    "is_error": True,
                }
            )

        state["agent_summary"] = final_summary
        return {"ok": True, "steps_used": steps_used, "summary": final_summary}

    except Exception as exc:
        err = (
            f"Groq API call failed ({type(exc).__name__}). Incident stays OPEN — "
            "handle this alarm manually and follow plant SOP."
        )
        state["api_error"] = err
        inc = ensure_failsafe_incident(state, scenario, type(exc).__name__)
        state["timeline"].append(
            {
                "step": steps_used,
                "tool": "api_error",
                "reason": trigger,
                "result": f"{err} (Incident {inc['id']} kept {inc['status']}.)",
                "trigger": trigger,
                "time_label": format_sim_time(state["sim_minutes"]),
                "is_error": True,
            }
        )
        state["agent_summary"] = err
        return {"ok": False, "error": err, "steps_used": steps_used, "summary": err}


def acknowledge_incident(state: dict[str, Any], incident_id: str) -> None:
    """Record operator acknowledgment without silencing or closing the alarm."""
    for inc in state["incidents"]:
        if inc["id"] == incident_id:
            inc["acknowledged"] = True
            inc["updated_at"] = format_sim_time(state["sim_minutes"])
            state["timeline"].append(
                {
                    "step": 0,
                    "tool": "operator_acknowledge",
                    "reason": "Human operator acknowledged the incident.",
                    "result": (
                        f"{inc['id']} acknowledged at "
                        f"{format_sim_time(state['sim_minutes'])}. "
                        "Alarm remains active."
                    ),
                    "trigger": "operator_ack",
                    "time_label": format_sim_time(state["sim_minutes"]),
                    "is_error": False,
                }
            )
            return


def attempt_close_incident(
    state: dict[str, Any],
    scenario: dict[str, Any],
    incident_id: str,
    client_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Run fixed Python closure rule; dispute unsafe closures and invoke agent."""
    incident = next((i for i in state["incidents"] if i["id"] == incident_id), None)
    if incident is None:
        return {"safe": False, "reason": f"Incident {incident_id} not found."}

    state["recheck_active"] = True
    is_safe, verdict_reason = check_closure_safety(
        scenario, scenario["recheck_readings"]
    )
    now_label = format_sim_time(state["sim_minutes"])
    state["closure_verdict"] = {"safe": is_safe, "reason": verdict_reason}

    state["timeline"].append(
        {
            "step": 0,
            "tool": "closure_rule_check",
            "reason": (
                f"Operator attempted to close {incident_id}; fixed Python rule "
                "checked new readings."
            ),
            "result": f"{'SAFE' if is_safe else 'UNSAFE'}: {verdict_reason}",
            "trigger": "closure_attempt",
            "time_label": now_label,
            "is_error": not is_safe,
        }
    )

    if is_safe:
        incident["status"] = "Closed"
        incident["disputed"] = False
        incident["closure_note"] = f"Closed by operator at {now_label}. {verdict_reason}"
        incident["updated_at"] = now_label
        # Alarm banner intentionally stays active until field sign-off.
        return {"safe": True, "status": "Closed", "reason": verdict_reason}

    incident["status"] = "Closure disputed"
    incident["disputed"] = True
    incident["closure_note"] = (
        f"Closure disputed at {now_label}. {verdict_reason} "
        "Agent reviewing response."
    )
    incident["updated_at"] = now_label
    agent_res = run_agent(
        state,
        scenario,
        trigger="closure_disputed",
        context_note=(
            f"Operator tried to close {incident_id}, but the fixed closure rule "
            f"flagged UNSAFE: {verdict_reason} Read the new sensor history, check "
            "the safety procedure, and decide the response (escalate immediately "
            "if still hazardous)."
        ),
        client_factory=client_factory,
    )
    return {
        "safe": False,
        "status": incident["status"],
        "reason": verdict_reason,
        "agent_ok": agent_res["ok"],
    }


def advance_clock_past_deadline(
    state: dict[str, Any],
    scenario: dict[str, Any],
    minutes: int = 6,
    client_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any] | None:
    """Advance simulated clock; if unacknowledged past 5 min, agent escalates."""
    state["sim_minutes"] += minutes
    now_label = format_sim_time(state["sim_minutes"])
    state["timeline"].append(
        {
            "step": 0,
            "tool": "simulated_clock",
            "reason": f"Advanced simulated clock by +{minutes} minutes.",
            "result": f"Simulated time is now {now_label} (ack deadline T+05:00).",
            "trigger": "clock_advance",
            "time_label": now_label,
            "is_error": False,
        }
    )

    unacked = [
        inc
        for inc in state["incidents"]
        if inc["status"] != "Closed" and not inc["acknowledged"]
    ]
    if state["sim_minutes"] >= ACK_DEADLINE_MINUTES and (
        unacked or not state["incidents"]
    ):
        target_note = (
            f"Unacknowledged incident(s): {[i['id'] for i in unacked]}."
            if unacked
            else "No incident has been acknowledged yet."
        )
        return run_agent(
            state,
            scenario,
            trigger="ack_deadline_exceeded",
            context_note=(
                f"Simulated clock reached {now_label}, exceeding the "
                f"{ACK_DEADLINE_MINUTES}-minute acknowledgment deadline. "
                f"{target_note} Read sensor history, check procedure, create an "
                "incident if needed, and escalate it immediately."
            ),
            client_factory=client_factory,
        )
    return None


def _status_badge_class(status: str) -> str:
    if status == "Closure disputed":
        return "fm-badge-disputed"
    if status == "Escalated":
        return "fm-badge-escalated"
    if status == "Open":
        return "fm-badge-alarm"
    if status == "Closed":
        return "fm-badge-normal"
    return "fm-badge-info"


def _tool_badge_class(entry: dict[str, Any]) -> str:
    if entry.get("is_error") or entry["tool"] in ("api_error", "step_limit"):
        return "fm-badge-disputed"
    if entry["tool"] == "escalate_incident":
        return "fm-badge-escalated"
    if entry["tool"] in ("closure_rule_check", "operator_acknowledge"):
        return "fm-badge-normal"
    return "fm-badge-info"


def _step_card_variant(entry: dict[str, Any]) -> str:
    if entry.get("is_error") or entry["tool"] in ("api_error", "step_limit"):
        return "fm-step-card-disputed"
    if entry["tool"] == "escalate_incident":
        return "fm-step-card-escalated"
    if entry["tool"] in ("closure_rule_check", "operator_acknowledge"):
        return "fm-step-card-normal"
    return ""


def _deadline_status_text(
    inc: dict[str, Any], scenario: dict[str, Any], sim_minutes: int
) -> str:
    if inc["status"] == "Closed":
        return "Closed (alarm active)"
    if inc["acknowledged"]:
        return f"Acknowledged (limit T+0{ACK_DEADLINE_MINUTES}:00)"
    if not scenario["has_clock_escalation"]:
        return f"T+0{ACK_DEADLINE_MINUTES}:00"
    if sim_minutes >= ACK_DEADLINE_MINUTES:
        return f"OVERDUE (limit T+0{ACK_DEADLINE_MINUTES}:00)"
    remaining = ACK_DEADLINE_MINUTES - sim_minutes
    return f"T+0{ACK_DEADLINE_MINUTES}:00 ({remaining} min left)"


def render_app() -> None:
    """Render the single-screen FactoryMind control-room Streamlit UI."""
    st.set_page_config(
        page_title="FactoryMind — Industrial Alarm Agent",
        page_icon="🚨",
        layout="wide",
    )
    st.markdown(THEME_SAFE_CSS, unsafe_allow_html=True)

    if "fm_state" not in st.session_state:
        st.session_state["fm_state"] = new_scenario_state("false_alarm")

    state: dict[str, Any] = st.session_state["fm_state"]
    scenario_keys = list(SCENARIOS.keys())
    current_idx = scenario_keys.index(state["scenario_key"])
    scenario = SCENARIOS[state["scenario_key"]]

    # Control-room brand header
    st.markdown(
        f"""
        <div class="fm-header">
          <div>
            <h1 class="fm-brand-title">FactoryMind</h1>
            <div class="fm-pitch">Closed doesn't mean safe.</div>
          </div>
          <div>
            <span class="fm-badge fm-badge-info">ALL DATA SIMULATED</span>
            <span class="fm-badge fm-mono">{html.escape(GROQ_MODEL)}</span>
            <span class="fm-badge">Max {MAX_AGENT_STEPS} steps</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compute real status values from session state (no fake metrics)
    open_incidents = [i for i in state["incidents"] if i["status"] != "Closed"]
    has_disputed = any(i["status"] == "Closure disputed" for i in open_incidents)
    has_escalated = any(i["escalated"] for i in open_incidents)
    if has_disputed:
        alarm_tile_cls = "fm-stat-disputed"
        dot_cls = "fm-live-dot"
        alarm_state_text = "CLOSURE DISPUTED"
        banner_extra_cls = "fm-alarm-banner-disputed"
    elif has_escalated:
        alarm_tile_cls = "fm-stat-escalated"
        dot_cls = "fm-live-dot fm-live-dot-warn"
        alarm_state_text = "ESCALATED · ALARM ACTIVE"
        banner_extra_cls = "fm-alarm-banner-escalated"
    elif state["alarm_active"]:
        alarm_tile_cls = "fm-stat-alarm"
        dot_cls = "fm-live-dot"
        alarm_state_text = "ALARM ACTIVE"
        banner_extra_cls = ""
    else:
        alarm_tile_cls = "fm-stat-normal"
        dot_cls = "fm-live-dot fm-live-dot-ok"
        alarm_state_text = "NORMAL"
        banner_extra_cls = ""

    inc_tile_cls = (
        "fm-stat-disputed"
        if has_disputed
        else "fm-stat-escalated"
        if has_escalated
        else "fm-stat-alarm"
        if open_incidents
        else "fm-stat-normal"
    )
    deadline_suffix = (
        f" / deadline T+0{ACK_DEADLINE_MINUTES}:00"
        if scenario["has_clock_escalation"]
        else ""
    )
    clock_overdue = (
        scenario["has_clock_escalation"]
        and state["sim_minutes"] >= ACK_DEADLINE_MINUTES
        and any(not i["acknowledged"] for i in open_incidents)
    )
    clock_tile_cls = "fm-stat-escalated" if clock_overdue else ""

    # Status header strip
    st.markdown(
        f"""
        <div class="fm-status-strip">
          <div class="fm-stat-tile {alarm_tile_cls}">
            <div class="fm-stat-label">Alarm State</div>
            <div class="fm-stat-value">
              <span class="{dot_cls}"></span>
              <span>{html.escape(alarm_state_text)}</span>
            </div>
          </div>
          <div class="fm-stat-tile {inc_tile_cls}">
            <div class="fm-stat-label">Open Incidents</div>
            <div class="fm-stat-value">
              <span>{len(open_incidents)} open</span>
              <span style="opacity:0.7;font-weight:600;">({len(state["incidents"])} total)</span>
            </div>
          </div>
          <div class="fm-stat-tile {clock_tile_cls}">
            <div class="fm-stat-label">Simulated Clock</div>
            <div class="fm-stat-value fm-mono">
              <span>{format_sim_time(state["sim_minutes"])}{html.escape(deadline_suffix)}</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Control bar: scenario picker + actions
    pick_col, run_col, clock_col, reset_col = st.columns([3.2, 1.35, 1.95, 0.95])
    with pick_col:
        selected_key = st.selectbox(
            "Scenario (simulated)",
            options=scenario_keys,
            index=current_idx,
            format_func=lambda k: SCENARIOS[k]["label"],
            label_visibility="collapsed",
        )
    if selected_key != state["scenario_key"]:
        st.session_state["fm_state"] = new_scenario_state(selected_key)
        st.rerun()

    active_readings = (
        scenario["initial_readings"] + scenario["recheck_readings"]
        if state["recheck_active"]
        else scenario["initial_readings"]
    )
    latest_val = active_readings[-1]["value"]

    with run_col:
        run_clicked = st.button("Run Agent", type="primary", use_container_width=True)
    with clock_col:
        advance_clicked = st.button(
            "Advance clock (+6 min)",
            disabled=not scenario["has_clock_escalation"],
            help=(
                "Advances the simulated clock past the 5-minute acknowledgment "
                "deadline in the Genuine hazard and No acknowledgment scenarios."
            ),
            use_container_width=True,
        )
    with reset_col:
        reset_clicked = st.button("Reset", use_container_width=True)

    if reset_clicked:
        st.session_state["fm_state"] = new_scenario_state(scenario["key"])
        st.rerun()

    if run_clicked:
        with st.status("FactoryMind agent investigating simulated alarm...", expanded=False) as status:
            st.write(
                f"Calling `{GROQ_MODEL}` with 4 safety tools (max {MAX_AGENT_STEPS} steps)..."
            )
            run_agent(
                state,
                scenario,
                trigger="alarm_triggered",
                context_note=(
                    f"New simulated alarm {scenario['alarm_id']} triggered in "
                    f"{scenario['zone']}. {scenario['summary']} Inspect sensor "
                    "history, look up the safety procedure, create an incident, "
                    "and escalate only if required."
                ),
            )
            status.update(label="Investigation complete", state="complete")
        st.rerun()

    if advance_clicked:
        with st.status(
            "Advancing simulated clock past 5-minute deadline...", expanded=False
        ) as status:
            st.write("Checking unacknowledged incidents and invoking agent if overdue...")
            advance_clock_past_deadline(state, scenario, minutes=6)
            status.update(label="Clock check complete", state="complete")
        st.rerun()

    # Active alarm banner (always active — never silenced or auto-closed)
    recheck_tag = " · Re-check readings loaded" if state["recheck_active"] else ""
    st.markdown(
        f"""
        <div class="fm-alarm-banner {banner_extra_cls}">
          <div class="fm-alarm-title">
            <span class="{dot_cls}"></span>
            <span>{html.escape(scenario['headline'])}</span>
          </div>
          <div style="margin: 0.2rem 0 0.35rem 0;">
            <span class="fm-badge fm-badge-disputed">ACTIVE · NEVER AUTO-SILENCED</span>
            <span class="fm-badge fm-mono">ID: {html.escape(scenario['alarm_id'])}</span>
            <span class="fm-badge fm-mono">Latest: {latest_val:g} {html.escape(scenario['unit'])} (limit {scenario['safe_threshold']:g})</span>
            <span class="fm-badge">Simulated data{html.escape(recheck_tag)}</span>
          </div>
          <div class="fm-meta">{html.escape(scenario['summary'])}</div>
          <div class="fm-camera">{html.escape(scenario['camera_note'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if state["api_error"]:
        st.error(f"Manual action required: {state['api_error']}")

    if state["closure_verdict"]:
        verdict = state["closure_verdict"]
        if verdict["safe"]:
            st.success(f"Closure rule check — SAFE: {verdict['reason']}")
        else:
            st.warning(
                f"Closure disputed — fixed rule flagged UNSAFE: {verdict['reason']}"
            )

    if not get_groq_api_key():
        st.caption(
            "Note: `GROQ_API_KEY` is not set in `st.secrets`. Clicking "
            "**Run Agent** or disputing a closure demonstrates the fail-safe "
            "path (incident stays open for manual handling)."
        )

    # Main one-screen layout: Incidents + trend | Agent timeline step cards
    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.subheader("Incidents")
        if not state["incidents"]:
            with st.container(border=True):
                st.write(
                    "No incident created yet for this simulated alarm. "
                    "Click **Run Agent** to inspect sensor history and SOP."
                )
        else:
            for inc in state["incidents"]:
                with st.container(border=True):
                    badges = [
                        f'<span class="fm-badge {_status_badge_class(inc["status"])}">'
                        f'{html.escape(inc["status"])}</span>',
                        f'<span class="fm-badge">Severity: {html.escape(inc["severity"])}</span>',
                    ]
                    if inc["acknowledged"]:
                        badges.append(
                            '<span class="fm-badge fm-badge-normal">Acknowledged</span>'
                        )
                    else:
                        badges.append(
                            '<span class="fm-badge fm-badge-alarm">Unacknowledged</span>'
                        )
                    if inc["escalated"] and inc["status"] != "Escalated":
                        badges.append(
                            '<span class="fm-badge fm-badge-escalated">Escalated</span>'
                        )
                    st.markdown(
                        f'<div style="font-weight:800;font-size:1rem;margin-bottom:0.28rem;">'
                        f'<span class="fm-mono">{html.escape(inc["id"])}</span> · '
                        f'{html.escape(inc["zone"])}</div>' + "".join(badges),
                        unsafe_allow_html=True,
                    )
                    if inc["status"] == "Closure disputed":
                        st.markdown(
                            '<div class="fm-inline-banner fm-inline-banner-disputed">'
                            "CLOSURE DISPUTED — New readings are still unsafe."
                            "</div>",
                            unsafe_allow_html=True,
                        )
                    if inc["escalated"]:
                        esc_target = html.escape(
                            str(inc["escalation_target"] or "Safety Lead")
                        )
                        esc_reason = html.escape(
                            str(inc["escalation_reason"] or "Escalated per SOP.")
                        )
                        st.markdown(
                            '<div class="fm-inline-banner fm-inline-banner-escalated">'
                            f"ESCALATED to {esc_target} — {esc_reason}"
                            "</div>",
                            unsafe_allow_html=True,
                        )

                    deadline_text = _deadline_status_text(
                        inc, scenario, state["sim_minutes"]
                    )
                    st.markdown(
                        f"""
                        <div class="fm-kv-grid">
                          <div class="fm-kv">
                            <div class="fm-kv-label">Severity</div>
                            <div class="fm-kv-value">{html.escape(str(inc["severity"]))}</div>
                          </div>
                          <div class="fm-kv">
                            <div class="fm-kv-label">Owner</div>
                            <div class="fm-kv-value">{html.escape(str(inc["owner"]))}</div>
                          </div>
                          <div class="fm-kv">
                            <div class="fm-kv-label">Ack Deadline</div>
                            <div class="fm-kv-value fm-mono">{html.escape(deadline_text)}</div>
                          </div>
                        </div>
                        <div class="fm-inc-body">
                          <strong>Action:</strong> {html.escape(str(inc["action"]))}<br/>
                          <strong>Evidence:</strong> {html.escape(str(inc["evidence"]))}<br/>
                          <span style="opacity:0.74;font-size:0.79rem;">
                            Created {html.escape(str(inc["created_at"]))} ·
                            Updated {html.escape(str(inc["updated_at"]))} ·
                            Alarm remains active
                          </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if inc["closure_note"]:
                        st.caption(inc["closure_note"])

                    btn_ack, btn_close = st.columns(2)
                    with btn_ack:
                        if st.button(
                            "Acknowledge",
                            key=f"ack_{scenario['key']}_{inc['id']}",
                            disabled=inc["acknowledged"] or inc["status"] == "Closed",
                            use_container_width=True,
                        ):
                            acknowledge_incident(state, inc["id"])
                            st.rerun()
                    with btn_close:
                        if st.button(
                            "Close Incident",
                            key=f"close_{scenario['key']}_{inc['id']}",
                            disabled=inc["status"] == "Closed",
                            use_container_width=True,
                        ):
                            with st.status(
                                "Running fixed closure rule on new readings...",
                                expanded=False,
                            ) as status:
                                attempt_close_incident(state, scenario, inc["id"])
                                status.update(
                                    label="Closure check complete", state="complete"
                                )
                            st.rerun()

        st.subheader(f"Simulated Sensor Trend ({scenario['sensor_id']})")
        chart_rows = [
            {
                "Minute": format_sim_time(int(r["min"])),
                f"{scenario['sensor_id']} ({scenario['unit']})": r["value"],
                f"Safe limit ({scenario['unit']})": scenario["safe_threshold"],
            }
            for r in active_readings
        ]
        st.line_chart(
            chart_rows,
            x="Minute",
            y=[
                f"{scenario['sensor_id']} ({scenario['unit']})",
                f"Safe limit ({scenario['unit']})",
            ],
            height=220,
        )
        st.caption(
            "All values are simulated. Clicking **Close Incident** loads new "
            "readings and runs a fixed Python threshold/trend rule."
        )

    with right_col:
        st.subheader("Agent Timeline")
        if state["agent_summary"]:
            st.info(state["agent_summary"])

        if not state["timeline"]:
            with st.container(border=True):
                st.write(
                    "Timeline is empty. Run the agent to see each tool step card "
                    "(tool, reason, result)."
                )
        else:
            for idx, entry in enumerate(state["timeline"]):
                badge_cls = _tool_badge_class(entry)
                card_variant = _step_card_variant(entry)
                step_label = (
                    f"Step {entry['step']}/{MAX_AGENT_STEPS}"
                    if entry["step"] > 0
                    else "System / Rule"
                )
                delay_ms = min(idx * 55, 385)
                st.markdown(
                    f"""
                    <div class="fm-step-card {card_variant}" style="animation-delay:{delay_ms}ms;">
                      <div class="fm-step-head">
                        <span class="fm-badge {badge_cls} fm-mono">{html.escape(str(entry["tool"]))}</span>
                        <span class="fm-badge">{html.escape(step_label)}</span>
                        <span class="fm-badge fm-mono">{html.escape(str(entry["time_label"]))}</span>
                      </div>
                      <div class="fm-step-line">
                        <span class="fm-step-key">Reason:</span> {html.escape(str(entry["reason"]))}
                      </div>
                      <div class="fm-step-line">
                        <span class="fm-step-key">Result:</span> {html.escape(str(entry["result"]))}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    render_app()
