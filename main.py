"""
================================================================================
AUTOPULSE - REAL-TIME VEHICLE TELEMATICS PREDICTIVE ANALYTICS ENGINE
================================================================================
A complete production-grade Python service implementing real-time anomaly 
detection, continuous vehicle health scoring, time-series telemetry generation,
dynamic mechanical fault injection, and terminal audible alarm triggers.

Built with FastAPI, Pandas, and Scikit-Learn.
================================================================================
"""

import sys
import time
import math
import random
import asyncio
import logging
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Optional, Literal, Generator, AsyncGenerator, Dict, Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import fastapi
from fastapi import FastAPI, HTTPException, Request, Response, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

# ------------------------------------------------------------------------------
# CONSOLE ENCODING RECONFIGURATION
# ------------------------------------------------------------------------------
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ------------------------------------------------------------------------------
# LOGGING CONFIGURATION
# ------------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("AutoPulseEngine")


# ------------------------------------------------------------------------------
# 1. PYDANTIC SCHEMAS (STRICT TYPE HINTING & VALIDATION)
# ------------------------------------------------------------------------------
class TelemetryPacket(BaseModel):
    """
    Standard vehicle bus telematics packet representing real-time sensor
    readings captured across vehicle Controller Area Network (CAN) subsystems.
    """
    model_config = ConfigDict(extra="forbid")

    Timestamp: str = Field(
        ...,
        description="ISO 8601 UTC timestamp corresponding to frame acquisition time."
    )
    Engine_RPM: float = Field(
        ...,
        ge=0.0,
        le=9000.0,
        description="Rotational speed of engine crankshaft in Revolutions Per Minute (RPM)."
    )
    Engine_Temp: float = Field(
        ...,
        ge=-40.0,
        le=200.0,
        description="Engine coolant temperature in degrees Celsius (°C)."
    )
    Brake_Pressure: float = Field(
        ...,
        ge=0.0,
        le=150.0,
        description="Brake hydraulic line pressure measured in Bar."
    )
    Brake_Status: int = Field(
        ...,
        ge=0,
        le=1,
        description="Brake switch engagement flag (0 = Disengaged/Released, 1 = Engaged/Pedal Pressed)."
    )
    Steering_Angle: float = Field(
        ...,
        ge=-360.0,
        le=360.0,
        description="Steering rack angle in degrees (- left, + right)."
    )
    Steering_Torque: float = Field(
        ...,
        ge=0.0,
        le=50.0,
        description="Driver applied steering column input torque in Newton-meters (Nm)."
    )
    Speed: float = Field(
        ...,
        ge=0.0,
        le=300.0,
        description="Vehicle road speed in kilometers per hour (km/h)."
    )


class HealthPredictionState(BaseModel):
    """
    Predictive AI diagnostic model evaluation results for a single telemetry frame.
    """
    model_config = ConfigDict(extra="forbid")

    health_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Continuous vehicle health percentage [100.0% = Perfect, 0.0% = Critical Failure]."
    )
    state: Literal["NOMINAL", "PREDICTIVE_WARN", "CRITICAL_ANOMALY"] = Field(
        ...,
        description="Operational health category based on calibrated anomaly distance envelope."
    )
    subsystem_error_code: str = Field(
        ...,
        description="Targeted subsystem fault code (e.g., 'SYS_NOMINAL', 'ERR_ENG_OVERHEAT', etc.)."
    )
    isolation_forest_score: float = Field(
        ...,
        description="Raw decision function score from the Scikit-Learn Isolation Forest estimator."
    )
    feature_vector: list[float] = Field(
        ...,
        description="Evaluated feature vector: [Engine_RPM, Engine_Temp, Brake_Pressure, Steering_Torque]."
    )


class StreamPacket(BaseModel):
    """
    Comprehensive output payload streamed over the real-time API endpoint.
    """
    model_config = ConfigDict(extra="forbid")

    timestamp: str = Field(..., description="Timestamp of broadcast.")
    telemetry: TelemetryPacket = Field(..., description="Raw & preprocessed vehicle CAN bus telematics.")
    ai_prediction: HealthPredictionState = Field(..., description="Predictive model diagnostics and health scoring.")
    trigger_alarm: bool = Field(..., description="Real-time alarm trigger flag (true when health score < 70% or critical anomaly).")
    active_faults: Dict[str, bool] = Field(..., description="Currently active simulated mechanical faults.")


class FaultInjectionRequest(BaseModel):
    """
    Payload schema for toggling specific mechanical defects into the telematics stream.
    Supports either explicit multi-flag toggling or single-fault selector toggling.
    """
    engine: Optional[bool] = Field(None, description="Toggle Engine Overheat failure pattern.")
    brake: Optional[bool] = Field(None, description="Toggle Brake Hydraulic Leak failure pattern.")
    steering: Optional[bool] = Field(None, description="Toggle Steering Assist Failure pattern.")
    fault: Optional[Literal["engine", "brake", "steering", "all", "reset"]] = Field(
        None,
        description="Alternative selector to target a specific failure mode directly."
    )
    enable: Optional[bool] = Field(
        None,
        description="Target boolean state when using the 'fault' selector (default: true)."
    )


class FaultStatusResponse(BaseModel):
    """
    Response schema summarizing the current state of injected faults.
    """
    active_faults: Dict[str, bool]
    message: str


# ------------------------------------------------------------------------------
# 2. SIMULATED TIME-SERIES STREAMER & ANOMALY INJECTOR
# ------------------------------------------------------------------------------
class VehicleBusSimulator:
    """
    Continuous vehicle telematics data bus simulator mimicking dynamic driving physics.
    
    Generates realistic nominal driving patterns (speed variations, gear shifts,
    pedal presses, steering maneuvers) and allows dynamic injection of mechanical faults:
      1. Engine Overheat: Temperature climbs exponentially past 115°C; RPMs fluctuate erratically.
      2. Brake Hydraulic Leak: Brake_Status is 1, but Brake_Pressure rapidly drops toward 0.
      3. Steering Assist Failure: Driver inputs high Steering_Torque (>10 Nm), Steering_Angle changes minimally.
    """

    def __init__(self) -> None:
        # Dynamic internal state
        self._speed: float = 60.0
        self._target_speed: float = 65.0
        self._engine_rpm: float = 2100.0
        self._engine_temp: float = 89.5
        self._brake_pressure: float = 0.0
        self._brake_status: int = 0
        self._steering_angle: float = 0.0
        self._steering_torque: float = 1.8
        
        # Simulation step counter and clock
        self._step_count: int = 0
        self._fault_start_times: Dict[str, float] = {
            "engine": 0.0,
            "brake": 0.0,
            "steering": 0.0,
        }

        # Active fault toggles
        self.active_faults: Dict[str, bool] = {
            "engine": False,
            "brake": False,
            "steering": False,
        }

        # Concurrency lock for safe multi-threaded/async access
        self._lock = asyncio.Lock()

    async def set_faults(
        self,
        engine: Optional[bool] = None,
        brake: Optional[bool] = None,
        steering: Optional[bool] = None
    ) -> Dict[str, bool]:
        """Thread-safe update of active mechanical fault injections."""
        async with self._lock:
            now = time.monotonic()
            if engine is not None:
                if engine and not self.active_faults["engine"]:
                    self._fault_start_times["engine"] = now
                self.active_faults["engine"] = engine

            if brake is not None:
                if brake and not self.active_faults["brake"]:
                    self._fault_start_times["brake"] = now
                self.active_faults["brake"] = brake

            if steering is not None:
                if steering and not self.active_faults["steering"]:
                    self._fault_start_times["steering"] = now
                self.active_faults["steering"] = steering

            logger.info("Updated fault states: %s", self.active_faults)
            return dict(self.active_faults)

    async def reset_all_faults(self) -> Dict[str, bool]:
        """Deactivate all injected anomalies and return vehicle to nominal dynamics."""
        async with self._lock:
            for k in self.active_faults:
                self.active_faults[k] = False
            # Gently reset temperature back towards normal operational range
            self._engine_temp = 90.0
            logger.info("Reset all mechanical faults to NOMINAL.")
            return dict(self.active_faults)

    async def get_fault_status(self) -> Dict[str, bool]:
        """Retrieve current snapshot of active mechanical faults."""
        async with self._lock:
            return dict(self.active_faults)

    async def next_telemetry_packet(self) -> TelemetryPacket:
        """
        Advance vehicle physics by one simulation tick (~200ms) and return
        the validated TelemetryPacket.
        """
        async with self._lock:
            self._step_count += 1
            now_mono = time.monotonic()
            timestamp_str = datetime.now(timezone.utc).isoformat()

            # ------------------------------------------------------------------
            # A. NOMINAL VEHICLE BEHAVIOR SYNTHESIS
            # ------------------------------------------------------------------
            # Natural speed cycle (cruising, slight acceleration, gradual deceleration)
            if self._step_count % 35 == 0:
                self._target_speed = random.uniform(30.0, 95.0)

            # Speed moves towards target speed smoothly
            speed_delta = (self._target_speed - self._speed) * 0.08
            self._speed = max(0.0, min(140.0, self._speed + speed_delta + random.gauss(0, 0.2)))

            # Brake status in nominal conditions: triggered when target speed is noticeably lower
            if not self.active_faults["brake"]:
                if speed_delta < -1.5:
                    self._brake_status = 1
                    # Hydraulic pressure proportional to deceleration demand
                    self._brake_pressure = float(np.clip(abs(speed_delta) * 18.0 + random.gauss(0, 2.0), 25.0, 75.0))
                else:
                    self._brake_status = 0
                    self._brake_pressure = float(np.clip(np.random.exponential(scale=0.2), 0.0, 1.5))

            # Nominal Engine RPM: correlated with vehicle speed and synthetic gear transmission
            gear_ratio = 45.0  # Synthetic ratio mapping km/h to engine RPM
            nominal_rpm = 850.0 + (self._speed * gear_ratio) % 2500.0 + (self._speed * 12.0)
            self._engine_rpm = float(np.clip(nominal_rpm + random.gauss(0, 25.0), 750.0, 4200.0))

            # Nominal Engine Temperature: gentle fluctuation around 88.0°C - 92.0°C
            if not self.active_faults["engine"]:
                target_temp = 90.0 + (self._speed / 140.0) * 3.5
                self._engine_temp += (target_temp - self._engine_temp) * 0.05 + random.gauss(0, 0.08)
                self._engine_temp = float(np.clip(self._engine_temp, 82.0, 96.0))

            # Nominal Steering: gentle sinusoidal/Brownian wander (±25 degrees during maneuvers)
            if not self.active_faults["steering"]:
                angle_t = self._step_count * 0.05
                self._steering_angle = float(math.sin(angle_t) * 12.0 + math.cos(angle_t * 0.3) * 6.0 + random.gauss(0, 0.4))
                # Torque is nominally 1.0 to 3.2 Nm proportional to steering deflection rate
                self._steering_torque = float(np.clip(1.2 + abs(self._steering_angle) * 0.08 + random.gauss(0, 0.15), 0.6, 3.8))

            # ------------------------------------------------------------------
            # B. ANOMALY INJECTION PATTERNS
            # ------------------------------------------------------------------
            # 1. Engine Overheat Fault Pattern:
            # - Temperature climbs exponentially past 115°C
            # - RPMs fluctuate erratically (violent misfires/surges)
            if self.active_faults["engine"]:
                elapsed = max(0.0, now_mono - self._fault_start_times["engine"])
                # Exponential thermal ramp: approaches 130°C+ rapidly past 115°C
                # Formula: T(t) = T_base + (T_max - T_base) * (1 - exp(-k * t))
                exp_ramp = 1.0 - math.exp(-0.75 * elapsed)
                self._engine_temp = 90.0 + (132.0 - 90.0) * exp_ramp + random.gauss(0, 0.45)
                
                # Erratic RPM fluctuations: high-frequency stochastic surging ±1200-2400 RPM
                erratic_surge = math.sin(elapsed * 9.0) * 1100.0 + random.uniform(-1400.0, 1800.0)
                self._engine_rpm = float(np.clip(self._engine_rpm + erratic_surge, 900.0, 6200.0))

            # 2. Brake Hydraulic Leak Fault Pattern:
            # - Brake_Status is 1 (driver firmly pressing pedal)
            # - Brake_Pressure rapidly drops toward 0 (loss of hydraulic fluid)
            if self.active_faults["brake"]:
                elapsed = max(0.0, now_mono - self._fault_start_times["brake"])
                self._brake_status = 1  # Driver actively pressing pedal
                # Pressure decays exponentially toward 0 bar despite pedal being fully depressed
                leak_decay = math.exp(-1.1 * elapsed)
                initial_burst = 65.0
                self._brake_pressure = float(np.clip(initial_burst * leak_decay + np.random.exponential(scale=0.15), 0.0, 75.0))
                # Since brakes failed, speed continues or drifts upward
                self._speed = max(35.0, self._speed + random.gauss(0.2, 0.3))

            # 3. Steering Assist Failure Fault Pattern:
            # - Driver inputs high Steering_Torque (> 10 Nm)
            # - Steering_Angle changes minimally (seized/stiff mechanical column)
            if self.active_faults["steering"]:
                elapsed = max(0.0, now_mono - self._fault_start_times["steering"])
                # Torque ramps above 10 Nm up to 14.5 - 16.5 Nm as driver struggles with unassisted rack
                torque_ramp = min(1.0, elapsed * 0.4)
                self._steering_torque = float(10.5 + torque_ramp * 4.2 + random.gauss(0, 0.35))
                # Steering rack changes minimally (locked/stiff, restricted to micro-vibrations)
                self._steering_angle = float(np.clip(self._steering_angle * 0.05 + random.gauss(0, 0.12), -1.2, 1.2))

            # Construct and validate complete packet
            packet = TelemetryPacket(
                Timestamp=timestamp_str,
                Engine_RPM=round(float(self._engine_rpm), 2),
                Engine_Temp=round(float(self._engine_temp), 2),
                Brake_Pressure=round(float(self._brake_pressure), 2),
                Brake_Status=int(self._brake_status),
                Steering_Angle=round(float(self._steering_angle), 2),
                Steering_Torque=round(float(self._steering_torque), 2),
                Speed=round(float(self._speed), 2)
            )
            return packet


# ------------------------------------------------------------------------------
# 3. PREDICTIVE AI MODEL (ANOMALY DETECTION & HEALTH SCORING)
# ------------------------------------------------------------------------------
class PredictiveHealthEngine:
    """
    Real-Time Vehicle Health Scoring and Anomaly Detection Engine.
    
    Combines:
      1. A Scikit-Learn Isolation Forest trained on nominal driving telemetry feature vectors:
         `[Engine_RPM, Engine_Temp, Brake_Pressure, Steering_Torque]`.
      2. A robust operational envelope distance metric that continuously evaluates
         multivariate distance from safe factory operational boundaries.
      3. Subsystem correlation diagnostics mapping physical failure modes to targeted
         ISO-style automotive Diagnostic Trouble Codes (DTCs).
    """

    def __init__(self) -> None:
        self.feature_names = ["Engine_RPM", "Engine_Temp", "Brake_Pressure", "Steering_Torque"]
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            n_estimators=150,
            contamination=0.015,
            random_state=42,
            n_jobs=-1
        )
        self.median_nominal_score: float = 0.18
        self.is_trained: bool = False

    def train_nominal_baseline(self, n_samples: int = 4000) -> None:
        """
        Generate a comprehensive synthetic baseline dataset of nominal driving cycles
        and train the Isolation Forest model and standard scaler.
        """
        logger.info("Initializing synthetic nominal driving dataset (N=%d)...", n_samples)
        np.random.seed(42)

        # 1. Engine RPM under normal driving conditions: 800 - 3800 RPM
        rpm = np.random.normal(loc=2200.0, scale=450.0, size=n_samples)
        rpm = np.clip(rpm, 780.0, 4100.0)

        # 2. Engine Temperature in normal thermal envelope: 84.0°C - 95.0°C
        temp = np.random.normal(loc=90.0, scale=2.4, size=n_samples)
        temp = np.clip(temp, 82.0, 96.0)

        # 3. Brake Pressure: resting low pressure or controlled normal braking events
        brake_active = np.random.choice([0, 1], size=n_samples, p=[0.82, 0.18])
        brake_pressure = np.where(
            brake_active == 1,
            np.random.normal(loc=52.0, scale=12.0, size=n_samples),
            np.random.exponential(scale=0.35, size=n_samples)
        )
        brake_pressure = np.clip(brake_pressure, 0.0, 85.0)

        # 4. Steering Torque under normal driving: 0.6 - 3.8 Nm
        steering_torque = np.random.gamma(shape=4.2, scale=0.42, size=n_samples)
        steering_torque = np.clip(steering_torque, 0.5, 4.0)

        df_nominal = pd.DataFrame({
            "Engine_RPM": rpm,
            "Engine_Temp": temp,
            "Brake_Pressure": brake_pressure,
            "Steering_Torque": steering_torque
        })

        # Fit feature standardizer and Isolation Forest
        scaled_features = self.scaler.fit_transform(df_nominal.values)
        self.iso_forest.fit(scaled_features)

        # Derive median decision score baseline for calibration
        baseline_scores = self.iso_forest.decision_function(scaled_features)
        self.median_nominal_score = float(np.percentile(baseline_scores, 50))
        self.is_trained = True

        logger.info(
            "Predictive AI model successfully trained. Baseline median IF score: %.4f",
            self.median_nominal_score
        )

    def evaluate_telemetry(self, packet: TelemetryPacket) -> HealthPredictionState:
        """
        Evaluate incoming streaming feature vector `[Engine_RPM, Engine_Temp, Brake_Pressure, Steering_Torque]`.
        
        Calculates:
          - Continuous Vehicle Health Score: 100.0% (Perfect) to 0.0% (Critical Failure).
          - Diagnostic State: NOMINAL, PREDICTIVE_WARN, or CRITICAL_ANOMALY.
          - Targeted Subsystem Error Code.
        """
        if not self.is_trained:
            raise RuntimeError("Predictive AI Model must be trained before evaluation.")

        # Extract strict 4-dimensional feature vector
        feature_vector = [
            packet.Engine_RPM,
            packet.Engine_Temp,
            packet.Brake_Pressure,
            packet.Steering_Torque
        ]

        # 1. Evaluate Machine Learning Isolation Forest Score
        features_np = np.array([feature_vector], dtype=np.float64)
        scaled_vector = self.scaler.transform(features_np)
        raw_if_score = float(self.iso_forest.decision_function(scaled_vector)[0])

        # Convert raw Isolation Forest decision score into continuous normalized ML health component
        # Inliers produce positive scores ~ 0.10 to 0.25 -> 88% - 100%
        # Margin/warning points produce scores near 0.0 -> ~70% - 80%
        # Severe outliers produce negative scores < -0.05 -> < 60%
        normalized_ml_health = 72.0 + (raw_if_score / max(abs(self.median_nominal_score), 0.05)) * 26.0
        normalized_ml_health = float(np.clip(normalized_ml_health, 0.0, 100.0))

        # 2. Physics & Subsystem Operational Envelope Distance Diagnostics
        subsystem_penalties: float = 0.0
        subsystem_errors: list[str] = []

        # --- Subsystem A: Engine Thermal & Rotational Stability Envelope ---
        # Normal temp: 85 - 95°C. Warning: 98 - 114°C. Critical: >= 115°C
        if packet.Engine_Temp >= 115.0:
            thermal_overshoot = packet.Engine_Temp - 115.0
            penalty = 45.0 + min(thermal_overshoot * 2.5, 45.0)
            subsystem_penalties += penalty
            subsystem_errors.append("ERR_ENG_OVERHEAT")
        elif packet.Engine_Temp > 98.0:
            subsystem_penalties += (packet.Engine_Temp - 98.0) * 1.5

        # Erratic RPM check: excessively high or violently unstable
        if packet.Engine_RPM > 5000.0:
            rpm_penalty = min(25.0, (packet.Engine_RPM - 5000.0) * 0.02)
            subsystem_penalties += rpm_penalty

        # --- Subsystem B: Brake Hydraulic Pressure Envelope ---
        # Critical Leak Condition: Driver engages brake pedal (Brake_Status==1), but pressure drops near 0
        if packet.Brake_Status == 1:
            if packet.Brake_Pressure < 12.0:
                deficit = 12.0 - packet.Brake_Pressure
                penalty = 48.0 + (deficit / 12.0) * 42.0
                subsystem_penalties += penalty
                subsystem_errors.append("ERR_BRK_HYD_LOSS")
            elif packet.Brake_Pressure < 25.0:
                subsystem_penalties += (25.0 - packet.Brake_Pressure) * 1.2

        # --- Subsystem C: Steering Assist Column Torque Envelope ---
        # Critical Assist Loss Condition: Driver input torque exceeds 10 Nm with negligible angle displacement
        if packet.Steering_Torque > 10.0:
            excess_torque = packet.Steering_Torque - 10.0
            penalty = 42.0 + min(excess_torque * 5.0, 48.0)
            subsystem_penalties += penalty
            subsystem_errors.append("ERR_STR_ASSIST_FAIL")
        elif packet.Steering_Torque > 5.5:
            subsystem_penalties += (packet.Steering_Torque - 5.5) * 3.0

        # 3. Ensemble Health Score Synthesis
        # Combine the statistical ML Isolation Forest score with the physical envelope penalty
        fused_health = min(normalized_ml_health, 100.0 - subsystem_penalties)
        health_score = round(float(np.clip(fused_health, 0.0, 100.0)), 2)

        # 4. Diagnostic State Classification
        # NOMINAL: >= 85.0%
        # PREDICTIVE_WARN: 70.0% <= score < 85.0%
        # CRITICAL_ANOMALY: < 70.0%
        if health_score >= 85.0:
            state: Literal["NOMINAL", "PREDICTIVE_WARN", "CRITICAL_ANOMALY"] = "NOMINAL"
        elif health_score >= 70.0:
            state = "PREDICTIVE_WARN"
        else:
            state = "CRITICAL_ANOMALY"

        # 5. Targeted Subsystem Error Code Assignment
        if not subsystem_errors:
            error_code = "SYS_NOMINAL" if state != "CRITICAL_ANOMALY" else "ERR_UNSPECIFIED_ANOMALY"
        elif len(subsystem_errors) == 1:
            error_code = subsystem_errors[0]
        else:
            error_code = "ERR_MULTI_SUBSYSTEM"

        return HealthPredictionState(
            health_score=health_score,
            state=state,
            subsystem_error_code=error_code,
            isolation_forest_score=round(raw_if_score, 4),
            feature_vector=[round(x, 2) for x in feature_vector]
        )


# ------------------------------------------------------------------------------
# 4. REAL-TIME AUDIBLE ALARM SYSTEM (BACKEND TRIGGER)
# ------------------------------------------------------------------------------
class ConsoleAlarmManager:
    """
    Real-Time Terminal Audio & Warning Dispatcher.
    
    When health score dips below 70% or a critical fault is verified:
      - Emits ASCII Bell '\\a' to physically signal audible alarms in terminals/TTYs.
      - Prints high-contrast ANSI status warning reports with complete incident context.
      - Throttles sound bursts to avoid terminal I/O flooding while maintaining continuous
        API alert flags.
    """

    def __init__(self, alert_cooldown_seconds: float = 1.2) -> None:
        self.cooldown: float = alert_cooldown_seconds
        self.last_alarm_time: float = 0.0

    def trigger_if_critical(
        self,
        packet: TelemetryPacket,
        prediction: HealthPredictionState,
        active_faults: Dict[str, bool]
    ) -> bool:
        """
        Evaluate if an alarm condition is met:
        health_score < 70.0% OR state == 'CRITICAL_ANOMALY'.
        """
        is_alarm_active = (prediction.health_score < 70.0) or (prediction.state == "CRITICAL_ANOMALY")
        
        if is_alarm_active:
            now = time.monotonic()
            # Rate-limit audible bell sound and console printouts to prevent buffer saturation
            if now - self.last_alarm_time >= self.cooldown:
                self.last_alarm_time = now
                self._dispatch_terminal_alert(packet, prediction, active_faults)

        return is_alarm_active

    def _dispatch_terminal_alert(
        self,
        packet: TelemetryPacket,
        prediction: HealthPredictionState,
        active_faults: Dict[str, bool]
    ) -> None:
        """Output audible ASCII bell and descriptive formatted incident banner."""
        # \a is the standard ASCII Bell character (terminal alert sound)
        ascii_bell = "\a"
        
        active_fault_names = [k.upper() for k, v in active_faults.items() if v]
        fault_summary = ", ".join(active_fault_names) if active_fault_names else "UNCLASSIFIED DEVIATION"

        banner = (
            f"\n{ascii_bell}"
            f"\033[91m{'=' * 80}\n"
            f"🚨 [VEHICLE HEALTH ALARM TRIGGERED] - CRITICAL INCIDENT OR CRASH CONDITION\n"
            f"{'=' * 80}\033[0m\n"
            f"  TIMESTAMP           : {packet.Timestamp}\n"
            f"  HEALTH SCORE        : \033[91m{prediction.health_score:.1f}%\033[0m ({prediction.state})\n"
            f"  SUBSYSTEM ERROR CODE: \033[93m{prediction.subsystem_error_code}\033[0m\n"
            f"  ACTIVE INJECTIONS   : {fault_summary}\n"
            f"  ISOLATION SCORE     : {prediction.isolation_forest_score:.4f}\n"
            f"  TELEMETRY SNAPSHOT  :\n"
            f"    - Engine RPM      : {packet.Engine_RPM} RPM\n"
            f"    - Engine Temp     : {packet.Engine_Temp} °C\n"
            f"    - Brake Pressure  : {packet.Brake_Pressure} Bar (Pedal Status: {packet.Brake_Status})\n"
            f"    - Steering Torque : {packet.Steering_Torque} Nm (Rack Angle: {packet.Steering_Angle}°)\n"
            f"    - Vehicle Speed   : {packet.Speed} km/h\n"
            f"\033[91m{'=' * 80}\033[0m\n"
        )
        
        # Flush directly to stdout so physical bell rings immediately
        try:
            sys.stdout.write(banner)
            sys.stdout.flush()
        except UnicodeEncodeError:
            safe_banner = banner.encode("ascii", errors="replace").decode("ascii")
            sys.stdout.write(safe_banner)
            sys.stdout.flush()


# ------------------------------------------------------------------------------
# 5. FASTAPI APPLICATION SETUP & LIFECYCLE
# ------------------------------------------------------------------------------
simulator = VehicleBusSimulator()
ai_engine = PredictiveHealthEngine()
alarm_manager = ConsoleAlarmManager(alert_cooldown_seconds=1.2)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI lifespan manager: Trains the AI baseline on startup."""
    logger.info("Initializing AutoPulse Engine service lifecycle...")
    # Train the Isolation Forest and operational envelope baseline
    ai_engine.train_nominal_baseline(n_samples=4000)
    logger.info("AutoPulse Engine initialized and ready to stream.")
    yield
    logger.info("AutoPulse Engine lifecycle shutting down gracefully.")


app = FastAPI(
    title="AutoPulse Vehicle Health Monitoring Engine",
    description="Real-Time Telematics Bus Streamer and Predictive AI Health Analytics Engine",
    version="1.0.0",
    lifespan=lifespan
)

# Enable Cross-Origin Resource Sharing (CORS) for external frontend dashboards
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------------
# 6. REST API ENDPOINTS
# ------------------------------------------------------------------------------

@app.get("/api/health", tags=["Diagnostics"])
async def service_healthcheck() -> Dict[str, Any]:
    """Health check endpoint validating service uptime and AI model readiness."""
    return {
        "status": "ONLINE",
        "service": "AutoPulse Predictive Analytics Engine",
        "ai_model_trained": ai_engine.is_trained,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.get("/api/telemetry/stream", tags=["Telemetry Stream"])
async def stream_telemetry(
    request: Request,
    max_frames: Optional[int] = Query(None, description="Optional cap on frames to yield before terminating stream.")
) -> StreamingResponse:
    """
    Live Telemetry Streaming Endpoint (Server-Sent Events / SSE).
    
    Continuously yields preprocessed telematics data packets combined with
    real-time predictive AI health scores, targeted subsystem error codes,
    and alarm triggers.
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        logger.info("Client connected to live telemetry stream: %s", request.client)
        frame_counter = 0
        try:
            while True:
                # Check frame limit if specified
                if max_frames is not None and frame_counter >= max_frames:
                    logger.info("Reached maximum requested frames (%d). Closing stream.", max_frames)
                    break

                # Disconnect check
                if await request.is_disconnected():
                    logger.info("Client disconnected from telemetry stream.")
                    break

                # 1. Fetch next simulated telematics row packet
                telemetry = await simulator.next_telemetry_packet()
                
                # 2. Evaluate using the Predictive AI Model
                prediction = ai_engine.evaluate_telemetry(telemetry)

                # 3. Check and trigger real-time audible alarm on server console
                active_faults = await simulator.get_fault_status()
                trigger_alarm = alarm_manager.trigger_if_critical(telemetry, prediction, active_faults)

                # 4. Construct comprehensive streaming packet
                stream_packet = StreamPacket(
                    timestamp=telemetry.Timestamp,
                    telemetry=telemetry,
                    ai_prediction=prediction,
                    trigger_alarm=trigger_alarm,
                    active_faults=active_faults
                )

                frame_counter += 1

                # Format as Server-Sent Event (SSE)
                payload_json = stream_packet.model_dump_json()
                yield f"data: {payload_json}\n\n"

                # Stream frequency: ~4 Hz (250 ms tick interval)
                await asyncio.sleep(0.25)

        except asyncio.CancelledError:
            logger.info("Telemetry stream connection cancelled.")
        except Exception as exc:
            logger.error("Error during telemetry stream iteration: %s", exc, exc_info=True)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.post("/api/fault/inject", response_model=FaultStatusResponse, tags=["Fault Injection"])
async def inject_fault(payload: FaultInjectionRequest) -> FaultStatusResponse:
    """
    Fault Injection Endpoint.
    
    Accepts JSON payloads to toggle simulated mechanical defects on or off:
      - Engine Overheat: `{"engine": true}`
      - Brake Hydraulic Leak: `{"brake": true}`
      - Steering Assist Failure: `{"steering": true}`
      - Multiple simultaneous faults: `{"engine": true, "brake": true}`
      - Selector syntax: `{"fault": "engine", "enable": true}` or `{"fault": "reset"}`
    """
    # Handle alternative selector syntax
    engine_val = payload.engine
    brake_val = payload.brake
    steering_val = payload.steering

    if payload.fault is not None:
        target_state = payload.enable if payload.enable is not None else True
        if payload.fault == "reset":
            updated_faults = await simulator.reset_all_faults()
            return FaultStatusResponse(
                active_faults=updated_faults,
                message="All simulated faults successfully reset to NOMINAL."
            )
        elif payload.fault == "all":
            engine_val = target_state
            brake_val = target_state
            steering_val = target_state
        elif payload.fault == "engine":
            engine_val = target_state
        elif payload.fault == "brake":
            brake_val = target_state
        elif payload.fault == "steering":
            steering_val = target_state

    # Update simulator states
    updated_faults = await simulator.set_faults(
        engine=engine_val,
        brake=brake_val,
        steering=steering_val
    )

    active_list = [k for k, v in updated_faults.items() if v]
    msg = f"Fault state updated. Currently active: {active_list if active_list else 'NONE (All Nominal)'}"

    return FaultStatusResponse(
        active_faults=updated_faults,
        message=msg
    )


@app.get("/api/fault/status", response_model=FaultStatusResponse, tags=["Fault Injection"])
async def get_fault_status() -> FaultStatusResponse:
    """Retrieve current activation states of all simulated faults."""
    faults = await simulator.get_fault_status()
    return FaultStatusResponse(
        active_faults=faults,
        message="Current fault status retrieved successfully."
    )


@app.post("/api/fault/reset", response_model=FaultStatusResponse, tags=["Fault Injection"])
async def reset_all_faults() -> FaultStatusResponse:
    """Convenience endpoint to immediately reset all faults to normal."""
    faults = await simulator.reset_all_faults()
    return FaultStatusResponse(
        active_faults=faults,
        message="All mechanical fault injections reset to NOMINAL."
    )


# ------------------------------------------------------------------------------
# 7. INTERACTIVE WEB DASHBOARD (BUILT-IN PRODUCTION UI)
# ------------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
async def serve_dashboard() -> HTMLResponse:
    """
    Serves a production-grade, real-time diagnostic dashboard featuring
    live gauges, dynamic health scores, audio alarm synthesis, and interactive
    fault injection buttons.
    """
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AutoPulse | Vehicle Health Monitoring Engine</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @keyframes pulse-red {
      0%, 100% { background-color: rgba(239, 68, 68, 0.15); border-color: #ef4444; }
      50% { background-color: rgba(239, 68, 68, 0.45); border-color: #dc2626; }
    }
    .alarm-active {
      animation: pulse-red 1s infinite;
    }
  </style>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen font-mono p-4 md:p-8">
  <div class="max-w-7xl mx-auto space-y-6">
    
    <!-- Top Header -->
    <header class="flex flex-col md:flex-row md:items-center justify-between border-b border-slate-800 pb-4 gap-4">
      <div>
        <div class="flex items-center gap-3">
          <span class="inline-block w-4 h-4 rounded-full bg-emerald-500 animate-ping"></span>
          <h1 class="text-2xl md:text-3xl font-black tracking-wider text-emerald-400">AUTOPULSE ENGINE</h1>
          <span class="text-xs bg-slate-800 border border-slate-700 px-2 py-0.5 rounded text-slate-400">v1.0.0 PROD</span>
        </div>
        <p class="text-xs text-slate-400 mt-1">Real-Time Vehicle Health Monitoring & Predictive Anomaly Analytics</p>
      </div>
      <div class="flex items-center gap-4">
        <button id="audioToggle" onclick="toggleBrowserAudio()" class="text-xs bg-slate-800 hover:bg-slate-700 border border-slate-700 px-3 py-1.5 rounded flex items-center gap-2 transition">
          <span id="audioIcon">🔇</span> <span id="audioText">Enable Audio Alarm</span>
        </button>
        <div id="connStatus" class="text-xs px-3 py-1.5 rounded bg-amber-900/60 text-amber-300 border border-amber-700 flex items-center gap-2">
          <span class="w-2 h-2 rounded-full bg-amber-400 animate-pulse"></span> Connecting Stream...
        </div>
      </div>
    </header>

    <!-- Main Grid -->
    <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
      
      <!-- Primary Gauge: Vehicle Health Score -->
      <div id="healthCard" class="lg:col-span-1 bg-slate-900 border border-slate-800 rounded-xl p-6 flex flex-col justify-between transition-all duration-300">
        <div>
          <div class="flex justify-between items-center mb-2">
            <span class="text-xs font-semibold text-slate-400 uppercase tracking-wider">Predictive Health Score</span>
            <span id="stateBadge" class="text-xs font-bold px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800">NOMINAL</span>
          </div>
          <div class="flex items-baseline gap-2 mt-4">
            <span id="healthScore" class="text-6xl font-black text-emerald-400 transition-colors">100.0</span>
            <span class="text-2xl text-slate-500">%</span>
          </div>
          
          <!-- Progress bar -->
          <div class="w-full bg-slate-800 h-3 rounded-full mt-4 overflow-hidden">
            <div id="healthBar" class="bg-emerald-500 h-full rounded-full transition-all duration-300" style="width: 100%;"></div>
          </div>
        </div>

        <div class="mt-6 pt-4 border-t border-slate-800 space-y-2 text-xs">
          <div class="flex justify-between">
            <span class="text-slate-400">Targeted Error Code:</span>
            <span id="errorCode" class="font-bold text-slate-200">SYS_NOMINAL</span>
          </div>
          <div class="flex justify-between">
            <span class="text-slate-400">Isolation Forest Score:</span>
            <span id="ifScore" class="text-slate-300 font-mono">+0.1824</span>
          </div>
          <div class="flex justify-between">
            <span class="text-slate-400">Audible Alarm Trigger:</span>
            <span id="alarmFlag" class="font-bold text-emerald-400">INACTIVE</span>
          </div>
        </div>
      </div>

      <!-- Real-Time Telemetry Sensor Array -->
      <div class="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl p-6">
        <h2 class="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-4">CAN Bus Telemetry Vector</h2>
        <div class="grid grid-cols-2 md:grid-cols-4 gap-4">
          
          <!-- Engine RPM -->
          <div class="bg-slate-950 p-4 rounded-lg border border-slate-800/80">
            <span class="text-xs text-slate-400">Engine RPM</span>
            <div class="text-2xl font-bold text-slate-100 mt-1" id="valRPM">2100</div>
            <span class="text-[10px] text-slate-500">rev/min</span>
          </div>

          <!-- Engine Temp -->
          <div class="bg-slate-950 p-4 rounded-lg border border-slate-800/80">
            <span class="text-xs text-slate-400">Engine Temp</span>
            <div class="text-2xl font-bold text-slate-100 mt-1" id="valTemp">90.2</div>
            <span class="text-[10px] text-slate-500">°C (Limit: 115°C)</span>
          </div>

          <!-- Brake Pressure -->
          <div class="bg-slate-950 p-4 rounded-lg border border-slate-800/80">
            <span class="text-xs text-slate-400">Brake Pressure</span>
            <div class="text-2xl font-bold text-slate-100 mt-1" id="valBrakeP">0.0</div>
            <span class="text-[10px] text-slate-500">Bar (Status: <span id="valBrakeS" class="font-bold">0</span>)</span>
          </div>

          <!-- Steering Torque -->
          <div class="bg-slate-950 p-4 rounded-lg border border-slate-800/80">
            <span class="text-xs text-slate-400">Steering Torque</span>
            <div class="text-2xl font-bold text-slate-100 mt-1" id="valTorque">1.8</div>
            <span class="text-[10px] text-slate-500">Nm (Limit: 10 Nm)</span>
          </div>

          <!-- Vehicle Speed -->
          <div class="bg-slate-950 p-4 rounded-lg border border-slate-800/80">
            <span class="text-xs text-slate-400">Vehicle Speed</span>
            <div class="text-2xl font-bold text-slate-100 mt-1" id="valSpeed">65.0</div>
            <span class="text-[10px] text-slate-500">km/h</span>
          </div>

          <!-- Steering Angle -->
          <div class="bg-slate-950 p-4 rounded-lg border border-slate-800/80">
            <span class="text-xs text-slate-400">Steering Angle</span>
            <div class="text-2xl font-bold text-slate-100 mt-1" id="valAngle">0.0</div>
            <span class="text-[10px] text-slate-500">degrees (±180°)</span>
          </div>

          <!-- Timestamp -->
          <div class="col-span-2 bg-slate-950 p-4 rounded-lg border border-slate-800/80">
            <span class="text-xs text-slate-400">Bus Frame Timestamp</span>
            <div class="text-xs font-mono text-emerald-400 mt-2 truncate" id="valTimestamp">--:--:--</div>
            <span class="text-[10px] text-slate-500">CAN Bus Clock (UTC)</span>
          </div>

        </div>
      </div>

    </div>

    <!-- Fault Injection Control Panel -->
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-6">
      <div class="flex flex-col sm:flex-row justify-between items-start sm:items-center mb-4 gap-2">
        <div>
          <h2 class="text-xs font-semibold text-slate-400 uppercase tracking-wider">Dynamic Anomaly Injector</h2>
          <p class="text-xs text-slate-500">Toggle simulated mechanical defect patterns directly into the continuous telematics bus</p>
        </div>
        <button onclick="resetFaults()" class="text-xs bg-slate-800 hover:bg-slate-700 border border-slate-700 px-3 py-1.5 rounded text-slate-200 transition">
          ↺ Reset All Faults
        </button>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
        
        <!-- Engine Overheat Toggle -->
        <div class="bg-slate-950 p-4 rounded-lg border border-slate-800 flex flex-col justify-between">
          <div>
            <div class="flex justify-between items-center">
              <span class="font-bold text-sm text-slate-200">1. Engine Overheat</span>
              <span id="tagEngine" class="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400">OFF</span>
            </div>
            <p class="text-xs text-slate-400 mt-2">
              Temperature climbs exponentially past 115°C while RPMs fluctuate erratically.
            </p>
          </div>
          <button id="btnEngine" onclick="toggleFault('engine')" class="mt-4 w-full text-xs font-bold py-2 rounded bg-red-950 hover:bg-red-900 text-red-300 border border-red-800 transition">
            Inject Overheat Fault
          </button>
        </div>

        <!-- Brake Hydraulic Leak Toggle -->
        <div class="bg-slate-950 p-4 rounded-lg border border-slate-800 flex flex-col justify-between">
          <div>
            <div class="flex justify-between items-center">
              <span class="font-bold text-sm text-slate-200">2. Brake Hydraulic Leak</span>
              <span id="tagBrake" class="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400">OFF</span>
            </div>
            <p class="text-xs text-slate-400 mt-2">
              Brake_Status is 1 (pedal pressed), but Brake_Pressure rapidly drops toward 0.
            </p>
          </div>
          <button id="btnBrake" onclick="toggleFault('brake')" class="mt-4 w-full text-xs font-bold py-2 rounded bg-amber-950 hover:bg-amber-900 text-amber-300 border border-amber-800 transition">
            Inject Brake Leak Fault
          </button>
        </div>

        <!-- Steering Assist Failure Toggle -->
        <div class="bg-slate-950 p-4 rounded-lg border border-slate-800 flex flex-col justify-between">
          <div>
            <div class="flex justify-between items-center">
              <span class="font-bold text-sm text-slate-200">3. Steering Assist Failure</span>
              <span id="tagSteering" class="text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400">OFF</span>
            </div>
            <p class="text-xs text-slate-400 mt-2">
              Driver inputs high torque (>10 Nm), but Steering_Angle changes minimally.
            </p>
          </div>
          <button id="btnSteering" onclick="toggleFault('steering')" class="mt-4 w-full text-xs font-bold py-2 rounded bg-purple-950 hover:bg-purple-900 text-purple-300 border border-purple-800 transition">
            Inject Steering Fail Fault
          </button>
        </div>

      </div>
    </div>

    <!-- Live Event Log -->
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-6">
      <h2 class="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Live Stream Diagnostic Feed</h2>
      <div id="logConsole" class="bg-slate-950 rounded-lg p-3 text-xs h-36 overflow-y-auto font-mono text-slate-400 space-y-1 border border-slate-800/80">
        <div>[SYSTEM READY] Listening for telemetry event stream...</div>
      </div>
    </div>

  </div>

  <script>
    let activeFaults = { engine: false, brake: false, steering: false };
    let audioEnabled = false;
    let audioCtx = null;
    let lastAudioBeep = 0;

    function initAudio() {
      if (!audioCtx) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      }
    }

    function toggleBrowserAudio() {
      initAudio();
      audioEnabled = !audioEnabled;
      document.getElementById('audioText').textContent = audioEnabled ? "Alarm Audio Active" : "Enable Audio Alarm";
      document.getElementById('audioIcon').textContent = audioEnabled ? "🔊" : "🔇";
      if (audioEnabled && audioCtx.state === 'suspended') {
        audioCtx.resume();
      }
    }

    function playBeep() {
      if (!audioEnabled || !audioCtx) return;
      const now = Date.now();
      if (now - lastAudioBeep < 800) return; // rate limit beep
      lastAudioBeep = now;

      try {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(880, audioCtx.currentTime); // 880Hz alert tone
        osc.frequency.exponentialRampToValueAtTime(440, audioCtx.currentTime + 0.18);
        gain.gain.setValueAtTime(0.2, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.18);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start();
        osc.stop(audioCtx.currentTime + 0.2);
      } catch (e) {
        console.error("Audio beep error:", e);
      }
    }

    async function toggleFault(faultName) {
      const currentState = activeFaults[faultName] || false;
      const newState = !currentState;
      try {
        const res = await fetch('/api/fault/inject', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ [faultName]: newState })
        });
        const data = await res.json();
        activeFaults = data.active_faults;
        updateFaultButtons();
      } catch (err) {
        console.error("Failed to inject fault:", err);
      }
    }

    async function resetFaults() {
      try {
        const res = await fetch('/api/fault/reset', { method: 'POST' });
        const data = await res.json();
        activeFaults = data.active_faults;
        updateFaultButtons();
      } catch (err) {
        console.error("Failed to reset faults:", err);
      }
    }

    function updateFaultButtons() {
      ['engine', 'brake', 'steering'].forEach(f => {
        const active = activeFaults[f];
        const tag = document.getElementById('tag' + f.charAt(0).toUpperCase() + f.slice(1));
        const btn = document.getElementById('btn' + f.charAt(0).toUpperCase() + f.slice(1));
        if (tag && btn) {
          if (active) {
            tag.textContent = "ACTIVE";
            tag.className = "text-[10px] px-2 py-0.5 rounded bg-red-600 text-white font-bold animate-pulse";
            btn.textContent = "Clear " + f.charAt(0).toUpperCase() + f.slice(1) + " Fault";
            btn.className = "mt-4 w-full text-xs font-bold py-2 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition";
          } else {
            tag.textContent = "OFF";
            tag.className = "text-[10px] px-2 py-0.5 rounded bg-slate-800 text-slate-400";
            btn.textContent = "Inject " + f.charAt(0).toUpperCase() + f.slice(1) + " Fault";
            btn.className = "mt-4 w-full text-xs font-bold py-2 rounded bg-red-950 hover:bg-red-900 text-red-300 border border-red-800 transition";
          }
        }
      });
    }

    function connectSSE() {
      const connStatus = document.getElementById('connStatus');
      const eventSource = new EventSource('/api/telemetry/stream');

      eventSource.onopen = () => {
        connStatus.innerHTML = '<span class="w-2 h-2 rounded-full bg-emerald-400"></span> Live CAN Bus Connected';
        connStatus.className = 'text-xs px-3 py-1.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800 flex items-center gap-2';
      };

      eventSource.onerror = (err) => {
        connStatus.innerHTML = '<span class="w-2 h-2 rounded-full bg-red-400 animate-pulse"></span> Stream Reconnecting...';
        connStatus.className = 'text-xs px-3 py-1.5 rounded bg-red-950 text-red-300 border border-red-800 flex items-center gap-2';
      };

      eventSource.onmessage = (event) => {
        try {
          const packet = JSON.parse(event.data);
          renderTelemetry(packet);
        } catch (e) {
          console.error("Packet parse error:", e);
        }
      };
    }

    function renderTelemetry(data) {
      const tel = data.telemetry;
      const pred = data.ai_prediction;
      activeFaults = data.active_faults;
      updateFaultButtons();

      // Update sensor numbers
      document.getElementById('valRPM').textContent = tel.Engine_RPM.toFixed(0);
      document.getElementById('valTemp').textContent = tel.Engine_Temp.toFixed(1);
      document.getElementById('valBrakeP').textContent = tel.Brake_Pressure.toFixed(1);
      document.getElementById('valBrakeS').textContent = tel.Brake_Status;
      document.getElementById('valTorque').textContent = tel.Steering_Torque.toFixed(1);
      document.getElementById('valSpeed').textContent = tel.Speed.toFixed(1);
      document.getElementById('valAngle').textContent = tel.Steering_Angle.toFixed(1);
      document.getElementById('valTimestamp').textContent = tel.Timestamp;

      // Update AI Diagnostics
      const healthScoreEl = document.getElementById('healthScore');
      const healthBarEl = document.getElementById('healthBar');
      const stateBadge = document.getElementById('stateBadge');
      const healthCard = document.getElementById('healthCard');
      const alarmFlag = document.getElementById('alarmFlag');
      const errorCode = document.getElementById('errorCode');
      const ifScore = document.getElementById('ifScore');

      healthScoreEl.textContent = pred.health_score.toFixed(1);
      healthBarEl.style.width = pred.health_score + '%';
      errorCode.textContent = pred.subsystem_error_code;
      ifScore.textContent = (pred.isolation_forest_score >= 0 ? '+' : '') + pred.isolation_forest_score.toFixed(4);

      if (pred.state === "NOMINAL") {
        healthScoreEl.className = "text-6xl font-black text-emerald-400 transition-colors";
        healthBarEl.className = "bg-emerald-500 h-full rounded-full transition-all duration-300";
        stateBadge.textContent = "NOMINAL";
        stateBadge.className = "text-xs font-bold px-2 py-0.5 rounded bg-emerald-950 text-emerald-400 border border-emerald-800";
        alarmFlag.textContent = "INACTIVE";
        alarmFlag.className = "font-bold text-emerald-400";
        healthCard.classList.remove('alarm-active');
      } else if (pred.state === "PREDICTIVE_WARN") {
        healthScoreEl.className = "text-6xl font-black text-amber-400 transition-colors";
        healthBarEl.className = "bg-amber-500 h-full rounded-full transition-all duration-300";
        stateBadge.textContent = "PREDICTIVE_WARN";
        stateBadge.className = "text-xs font-bold px-2 py-0.5 rounded bg-amber-950 text-amber-400 border border-amber-800";
        alarmFlag.textContent = data.trigger_alarm ? "ACTIVE" : "MONITORING";
        alarmFlag.className = data.trigger_alarm ? "font-bold text-amber-400 animate-pulse" : "font-bold text-slate-400";
        healthCard.classList.remove('alarm-active');
      } else {
        healthScoreEl.className = "text-6xl font-black text-red-500 transition-colors";
        healthBarEl.className = "bg-red-500 h-full rounded-full transition-all duration-300";
        stateBadge.textContent = "CRITICAL_ANOMALY";
        stateBadge.className = "text-xs font-bold px-2 py-0.5 rounded bg-red-950 text-red-400 border border-red-800";
        alarmFlag.textContent = "TRIGGERED 🚨";
        alarmFlag.className = "font-bold text-red-400 animate-pulse";
        healthCard.classList.add('alarm-active');
      }

      if (data.trigger_alarm) {
        playBeep();
      }

      // Append to live log
      if (pred.state !== "NOMINAL" || Math.random() < 0.1) {
        const logConsole = document.getElementById('logConsole');
        const line = document.createElement('div');
        const colorClass = pred.state === "CRITICAL_ANOMALY" ? "text-red-400 font-bold" : (pred.state === "PREDICTIVE_WARN" ? "text-amber-300" : "text-slate-400");
        line.className = colorClass;
        line.textContent = `[${tel.Timestamp.substring(11, 19)}] Health: ${pred.health_score}% | State: ${pred.state} | Code: ${pred.subsystem_error_code} | Alarm: ${data.trigger_alarm}`;
        logConsole.prepend(line);
        if (logConsole.childNodes.length > 50) {
          logConsole.removeChild(logConsole.lastChild);
        }
      }
    }

    // Connect stream on page load
    window.addEventListener('DOMContentLoaded', () => {
      connectSSE();
    });
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content, status_code=200)


# ------------------------------------------------------------------------------
# 8. SCRIPT ENTRY POINT
# ------------------------------------------------------------------------------
def main() -> None:
    """Run production Uvicorn ASGI server."""
    import uvicorn
    import webbrowser
    import threading

    def _open_dashboard_in_browser() -> None:
        time.sleep(1.2)
        try:
            webbrowser.open("http://localhost:8000")
        except Exception:
            pass

    threading.Thread(target=_open_dashboard_in_browser, daemon=True).start()
    logger.info("Starting AutoPulse Vehicle Health Engine on http://0.0.0.0:8000")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, workers=1)


if __name__ == "__main__":
    main()
