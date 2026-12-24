# AutoPulse: Real-Time Vehicle Health Monitoring & Predictive Analytics Engine

AutoPulse is a production-grade, asynchronous Python service built using **FastAPI**, **Pandas**, and **Scikit-Learn**. It continuously monitors simulated vehicle Controller Area Network (CAN) telematics, predicts mechanical anomalies using machine learning, computes a calibrated continuous **Vehicle Health Score (0% – 100%)**, streams real-time diagnostic telemetry, and triggers physical terminal audible alarms (`\a` ASCII Bell) during critical incident conditions.

---

## 🚗 Core Architecture & Mohey dules

```
                +-------------------------------------------------------+
                |        SIMULATED TIME-SERIES CAN BUS STREAMER        |
                |  (Continuous Physics, Engine/Brake/Steering Dynamics) |
                +-------------------------------------------------------+
                                           |
                                           v  [Telemetry Packet]
                +-------------------------------------------------------+
                |      PREDICTIVE AI ENGINE (ENSEMBLE ENVELOPE)         |
                |   - Scikit-Learn Isolation Forest (StandardScaled)    |
                |   - Continuous Vehicle Health Scoring (100% -> 0%)    |
                |   - State Classifier (NOMINAL/WARN/CRITICAL_ANOMALY)  |
                |   - Targeted Subsystem Diagnostics (DTC Error Codes)  |
                +-------------------------------------------------------+
                                           |
                   +-----------------------+-----------------------+
                   |                                               |
                   v                                               v
+------------------------------------+          +------------------------------------+
|       FASTAPI REST / SSE API       |          |    REAL-TIME AUDIBLE ALARM SYSTEM   |
|  - GET  /api/telemetry/stream      |          |  - trigger_alarm: true (< 70% H.S.)|
|  - POST /api/fault/inject          |          |  - \a ASCII Terminal Bell trigger  |
|  - GET  /api/fault/status          |          |  - High-visibility incident report |
|  - POST /api/fault/reset           |          +------------------------------------+
|  - GET  /                          |
|    (Interactive Web GUI Dashboard) |
+------------------------------------+
```

---

## 1. Simulated Time-Series Streamer (`VehicleBusSimulator`)
Continuous data generator mimicking automotive CAN bus frame broadcast at ~4 Hz (250 ms tick interval).
* **Row Packet Schema**:
  - `Timestamp`: ISO 8601 UTC timestamp.
  - `Engine_RPM`: Rotational speed of crankshaft (idle ~800 to 4500 RPM nominally).
  - `Engine_Temp`: Coolant temperature (normal envelope: 84°C to 95°C).
  - `Brake_Pressure`: Hydraulic line pressure in Bar (0.0 to 90.0 Bar).
  - `Brake_Status`: Brake switch binary engagement (0 = Disengaged, 1 = Engaged).
  - `Steering_Angle`: Steering rack angle in degrees (-180° to +180°).
  - `Steering_Torque`: Driver input torque on column in Newton-meters (0.6 to 4.0 Nm nominally).
  - `Speed`: Vehicle road velocity in km/h (0.0 to 140.0 km/h).

* **Mechanical Failure Patterns (Dynamic Anomaly Injection)**:
  1. **Engine Overheat**:
     - Exponential thermal climb past 115°C up to 132°C:
       $$T(t) = T_0 + (132 - T_0)(1 - e^{-0.75 \cdot t}) + \mathcal{N}(0, 0.45)$$
     - Erratic RPM fluctuations: high-frequency stochastic surging ($\pm 1200 - 2400$ RPM) and severe misfire behavior.
  2. **Brake Hydraulic Leak**:
     - Driver engages brake pedal (`Brake_Status = 1`).
     - Line pressure drops rapidly toward 0 Bar:
       $$P(t) = 65.0 \cdot e^{-1.1 \cdot t} + \mathcal{E}(0.15)$$
     - Speed fails to decelerate as expected.
  3. **Steering Assist Failure**:
     - Driver inputs high column torque ($> 10.0$ Nm up to 15.5 Nm) fighting unassisted rack.
     - Steering angle changes minimally ($\pm 0.8^\circ$ micro-vibrations, column seized/stiff).

---

## 2. Predictive AI Model & Health Scoring (`PredictiveHealthEngine`)
* **Feature Vector**: Evaluates incoming streaming vector:
  $$\mathbf{x} = [\text{Engine\_RPM}, \text{Engine\_Temp}, \text{Brake\_Pressure}, \text{Steering\_Torque}]$$
* **Isolation Forest**:
  - Pretrained on a synthetic baseline of 4,000 nominal driving cycles.
  - Standardized using `StandardScaler` to balance multi-unit feature space.
  - Raw decision score $S_{\text{IF}}$ provides statistical isolation depth.
* **Continuous Vehicle Health Score ($0\% - 100\%$)**:
  - Fuses the statistical Isolation Forest distance with physical operational envelope boundaries:
    - Base ML Health: Normalized from $S_{\text{IF}}$ relative to median nominal baseline.
    - Subsystem Thermal Penalty: Escalates progressively above 98°C, reaching critical penalties above 115°C.
    - Brake Hydraulic Discrepancy Penalty: Triggers when `Brake_Status == 1` and `Brake_Pressure < 12.0` Bar.
    - Steering Column Torque Penalty: Triggers when `Steering_Torque > 10.0` Nm.
* **State Classification**:
  - `NOMINAL`: Health Score $\ge 85.0\%$
  - `PREDICTIVE_WARN`: $70.0\% \le \text{Health Score} < 85.0\%$
  - `CRITICAL_ANOMALY`: $\text{Health Score} < 70.0\%$
* **Targeted Subsystem Diagnostic Trouble Codes (DTCs)**:
  - `SYS_NOMINAL`: All systems operating inside nominal envelope.
  - `ERR_ENG_OVERHEAT`: Thermal escalation $> 115^\circ\text{C}$ & erratic RPM variance.
  - `ERR_BRK_HYD_LOSS`: Hydraulic line pressure loss under active pedal engagement.
  - `ERR_STR_ASSIST_FAIL`: Power steering assist failure & torque overload.
  - `ERR_MULTI_SUBSYSTEM`: Simultaneous failure across multiple subsystems.

---

## 3. Real-Time Audible Alarm System (`ConsoleAlarmManager`)
* **Trigger Condition**:
  - `trigger_alarm: true` inside API stream when `health_score < 70%` or state is `CRITICAL_ANOMALY`.
* **Audible Physical Bell (`\a`)**:
  - Emits the standard ASCII Bell character `\a` to physically sound the hardware speaker / terminal buzzer.
  - Dispatches high-contrast ANSI incident report banners to `sys.stdout`.
  - Rate-limited with a 1.2s cooldown to prevent buffer flooding while maintaining continuous API alarm flags.

---

## 4. REST API Specifications

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/telemetry/stream` | Server-Sent Events (SSE) live telemetry stream (`text/event-stream`). Optional `max_frames` parameter. |
| `POST` | `/api/fault/inject` | Toggle mechanical defects: `{"engine": true}`, `{"brake": true}`, `{"steering": true}`. |
| `GET` | `/api/fault/status` | Retrieve current status of all fault injections. |
| `POST` | `/api/fault/reset` | Immediately resets all faults back to nominal. |
| `GET` | `/api/health` | Service uptime and model baseline verification. |
| `GET` | `/` | Built-in interactive Web GUI Dashboard with live gauges, audio alarm, and fault toggles. |

### Fault Injection Payload Examples

```json
// Toggle individual or multiple faults
{
  "engine": true,
  "brake": false,
  "steering": false
}
```

```json
// Alternative single selector syntax
{
  "fault": "brake",
  "enable": true
}
```

---

## 5. Quick Start Guide

### Installation
Ensure Python 3.10+ is installed:
```bash
pip install -r requirements.txt
```

### Running the Server
```bash
python main.py
```
* The server starts on **`http://localhost:8000`**.
* Open **`http://localhost:8000`** in your browser to access the **Interactive Diagnostic Dashboard**.
* Access the interactive API docs at **`http://localhost:8000/docs`**.

### Running the Comprehensive Test Suite
```bash
python test_system.py
```
Verifies nominal simulation, all three anomaly injection patterns, Scikit-Learn Isolation Forest scoring, state classifications, and FastAPI SSE streaming.

### Running the Live Demonstration Client
In a separate terminal while `main.py` is running:
```bash
python demo_client.py
```
This runs an automated walkthrough that connects to the live stream, injects each defect in sequence, and logs the real-time health score degradation and alarm triggers.
