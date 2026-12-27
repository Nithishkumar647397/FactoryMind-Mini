"""FactoryMind: AI agent for industrial fire and gas alarms.

Pitch: "Closed doesn't mean safe."
All sensor readings, camera notes, and safety procedures are SIMULATED.
"""

from __future__ import annotations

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
            "Trying to close will trigger a closure check against new rising readings."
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
        "has_clock_escalation": False,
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
        window = int(args.get("window_minutes", 10))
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


def _main() -> None:
    st.set_page_config(page_title="FactoryMind", page_icon="🚨", layout="wide")
    st.title("FactoryMind")
    st.caption("Closed doesn't mean safe. — All data on this screen is simulated.")
    st.info(
        f"Step 3 ready: {len(SCENARIOS)} scenarios and deterministic closure check loaded."
    )


if __name__ == "__main__":
    _main()
