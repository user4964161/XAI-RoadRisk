"""Transparent rule-based safety recommendation engine driven by predicted risk factors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class SafetyRecommendation:
    category: str
    severity: str  # CRITICAL | HIGH | MEDIUM | LOW
    trigger: str
    action: str
    rationale: str


def generate_recommendations(
    context: Dict[str, Any],
    risk_level: str = "LOW",
    is_surge: bool = False,
    perm_pct: float = 50.0,
) -> List[SafetyRecommendation]:
    """Generate auditable, rule-based traffic safety recommendations from real conditions."""
    recs: List[SafetyRecommendation] = []

    rain_mm = float(context.get("rain_mm", 0.0))
    snow_cm = float(context.get("snowfall_cm", 0.0))
    vis_m = float(context.get("visibility_m", 16000.0))
    temp_c = float(context.get("temperature_c", 15.0))
    wind_kmh = float(context.get("wind_speed_kmh", 10.0))
    is_dark = float(context.get("is_dark", 0.0)) >= 0.5
    is_rush = float(context.get("is_rush_hour", 0.0)) >= 0.5
    lag1 = float(context.get("lag_crash_1", 0.0))
    nbr_lag1 = float(context.get("neighbor_lag_crash_1", 0.0))
    hist_rate = float(context.get("hist_cell_crash_rate", 0.0))
    intersections = float(context.get("intersection_count", 0.0))

    if is_surge:
        recs.append(
            SafetyRecommendation(
                category="Dynamic Surge Alert",
                severity="CRITICAL",
                trigger="Predicted risk jumped sharply vs. previous 3-hour window",
                action="Deploy variable message sign (VMS) caution alert and notify mobile traffic patrol unit.",
                rationale="Sudden risk spikes indicate compounding transient hazards requiring rapid mitigation.",
            )
        )

    if snow_cm >= 0.1 or (temp_c <= 0.5 and rain_mm > 0.1):
        recs.append(
            SafetyRecommendation(
                category="Ice & Snow Advisory",
                severity="CRITICAL",
                trigger=f"Snowfall {snow_cm:.2f} cm/3h, temperature {temp_c:.1f} °C",
                action="Issue ice/black-ice warning, prioritize salt/de-icing dispatch, and lower advisory speed by 15–20 km/h.",
                rationale="Sub-freezing precipitation sharply lowers tire-pavement friction and increases stopping distance.",
            )
        )
    elif temp_c <= 0.5:
        recs.append(
            SafetyRecommendation(
                category="Frost / Black-Ice Check",
                severity="MEDIUM",
                trigger=f"Sub-freezing temperature ({temp_c:.1f} °C)",
                action="Monitor bridges, overpasses, and shaded arterial turns for localized frost.",
                rationale="Road surfaces can freeze rapidly below 0 °C even with minimal measured precipitation.",
            )
        )

    if rain_mm >= 1.5:
        recs.append(
            SafetyRecommendation(
                category="Wet-Road Warning",
                severity="HIGH",
                trigger=f"Significant rainfall ({rain_mm:.2f} mm / 3h)",
                action="Activate wet-pavement warning signs, advise increased headway distance, and check storm-drain pooling.",
                rationale="Wet surfaces increase braking distance and hydroplaning likelihood on high-speed arterials.",
            )
        )
    elif rain_mm >= 0.2:
        recs.append(
            SafetyRecommendation(
                category="Light Wet Surface",
                severity="MEDIUM",
                trigger=f"Light rainfall ({rain_mm:.2f} mm / 3h)",
                action="Post wet-road advisory and recommend conservative cornering speeds.",
                rationale="Initial rainfall mixes with road oils, reducing skid resistance.",
            )
        )

    if vis_m <= 1500:
        recs.append(
            SafetyRecommendation(
                category="Severe Fog / Low Visibility",
                severity="CRITICAL",
                trigger=f"Visibility dropped to {vis_m:.0f} m",
                action="Activate fog warnings, advise low-beam headlights, and tighten ramp/intersection clearance intervals.",
                rationale="Low visibility reduces driver preview distance and increases rear-end collision risk.",
            )
        )
    elif vis_m <= 5000:
        recs.append(
            SafetyRecommendation(
                category="Reduced Visibility Caution",
                severity="HIGH",
                trigger=f"Reduced visibility ({vis_m:.0f} m)",
                action="Display reduced-visibility notice on corridor signage and inspect reflective lane markings.",
                rationale="Haze or mist slows hazard recognition at signalized approaches.",
            )
        )

    if wind_kmh >= 40:
        recs.append(
            SafetyRecommendation(
                category="High-Wind Advisory",
                severity="HIGH",
                trigger=f"Strong wind gusts ({wind_kmh:.1f} km/h)",
                action="Issue crosswind caution for high-profile vehicles and cyclists; monitor overhead signage.",
                rationale="Strong crosswinds destabilize trucks, buses, and two-wheelers on exposed corridors.",
            )
        )

    if is_dark and risk_level in {"HIGH", "MEDIUM"}:
        recs.append(
            SafetyRecommendation(
                category="Road-Lighting Inspection",
                severity="HIGH" if risk_level == "HIGH" else "MEDIUM",
                trigger="Nighttime / dark period with elevated predicted risk",
                action="Inspect streetlamp outages, crosswalk illumination, and retroreflective signage.",
                rationale="Poor nighttime illumination amplifies pedestrian and turning-movement crash risk.",
            )
        )

    if lag1 >= 1.0:
        recs.append(
            SafetyRecommendation(
                category="Active Incident Spillover",
                severity="HIGH",
                trigger=f"{int(lag1)} crash(es) recorded in this sector in the previous 3h",
                action="Verify scene clearance, manage upstream queuing, and divert excess traffic where feasible.",
                rationale="Recent incidents create stop-and-go shockwaves that trigger secondary collisions.",
            )
        )
    elif nbr_lag1 >= 0.4:
        recs.append(
            SafetyRecommendation(
                category="Corridor Spillover Watch",
                severity="MEDIUM",
                trigger=f"Elevated recent crashes in neighboring cells (avg {nbr_lag1:.2f} / 3h)",
                action="Monitor diverted arterial volume and coordinate adjacent signal timing.",
                rationale="Traffic rerouting from adjacent incidents elevates conflict density here.",
            )
        )

    if is_rush and risk_level in {"HIGH", "MEDIUM"}:
        recs.append(
            SafetyRecommendation(
                category="Peak-Hour Signal Optimization",
                severity="MEDIUM",
                trigger="Weekday peak rush hour with elevated corridor risk",
                action="Switch to adaptive rush-hour signal timing and extend pedestrian/all-red clearance slightly.",
                rationale="High conflict density during commuter peaks magnifies turning and rear-end crash probability.",
            )
        )

    if risk_level == "HIGH" and (perm_pct >= 55.0 or hist_rate >= 0.30 or intersections >= 40):
        recs.append(
            SafetyRecommendation(
                category="Road-Safety Audit (Permanent Risk)",
                severity="HIGH",
                trigger=f"High structural/permanent risk share ({perm_pct:.0f}%, hist. rate {hist_rate:.2f})",
                action="Schedule engineering road-safety audit: left-turn phasing, high-friction surfacing, speed calming, and protected crossings.",
                rationale="Persistently high baseline risk is driven by geometry and intersection density rather than weather alone.",
            )
        )

    if not recs:
        recs.append(
            SafetyRecommendation(
                category="Routine Monitoring",
                severity="LOW",
                trigger="No severe environmental, surge, or structural triggers active",
                action="Maintain standard automated monitoring and routine preventive signage checks.",
                rationale="Current conditions remain within baseline operating thresholds.",
            )
        )

    sev_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    recs.sort(key=lambda r: sev_rank.get(r.severity, 9))
    return recs
