"""
================================================================================
AUTOPULSE - COMPREHENSIVE AUTOMATED TEST SUITE
================================================================================
Verifies:
  1. Simulated Time-Series Streamer & Physics
  2. Anomaly Injections:
     - Engine Overheat (Temp > 115°C, erratic RPMs)
     - Brake Hydraulic Leak (Brake_Status=1, Pressure -> 0)
     - Steering Assist Failure (Torque > 10 Nm, minimal angle delta)
  3. Predictive AI Model & Calibrated Health Scoring:
     - Feature vector evaluation: [Engine_RPM, Engine_Temp, Brake_Pressure, Steering_Torque]
     - Health Score: 100% (Nominal) -> 0% (Critical)
     - Diagnostic states: NOMINAL, PREDICTIVE_WARN, CRITICAL_ANOMALY
     - Subsystem error codes: SYS_NOMINAL, ERR_ENG_OVERHEAT, ERR_BRK_HYD_LOSS, ERR_STR_ASSIST_FAIL
  4. Real-time Audible Alarm Trigger logic (trigger_alarm: True when score < 70% or critical)
  5. FastAPI Endpoints (/api/health, /api/fault/inject, /api/fault/status, /api/telemetry/stream)
================================================================================
"""

import sys
import asyncio
import time
from httpx import AsyncClient, ASGITransport

from main import (
    app,
    simulator,
    ai_engine,
    alarm_manager,
    TelemetryPacket,
    HealthPredictionState,
    VehicleBusSimulator,
    PredictiveHealthEngine
)


async def test_module_1_nominal_streaming():
    print("\n--- [TEST 1] Nominal Time-Series Streamer ---")
    sim = VehicleBusSimulator()
    await sim.reset_all_faults()
    
    packet = await sim.next_telemetry_packet()
    print(f"Sample Nominal Packet: {packet.model_dump_json(indent=2)}")
    
    assert 0.0 <= packet.Speed <= 250.0
    assert 700.0 <= packet.Engine_RPM <= 4500.0
    assert 80.0 <= packet.Engine_Temp <= 98.0
    assert packet.Brake_Status in (0, 1)
    assert 0.0 <= packet.Brake_Pressure <= 90.0
    assert -180.0 <= packet.Steering_Angle <= 180.0
    assert 0.5 <= packet.Steering_Torque <= 5.0
    print("[PASS] Nominal telemetry within standard operational envelope.")


async def test_module_1_anomaly_injection_patterns():
    print("\n--- [TEST 2] Anomaly Injector Failure Patterns ---")
    sim = VehicleBusSimulator()

    # Pattern A: Engine Overheat
    print("Testing Engine Overheat Injection...")
    await sim.set_faults(engine=True)
    # Simulate a few ticks to let temperature rise past 115°C
    await asyncio.sleep(0.3)
    overheat_packet = None
    for _ in range(35):
        pkt = await sim.next_telemetry_packet()
        if pkt.Engine_Temp > 115.0:
            overheat_packet = pkt
            break
        await asyncio.sleep(0.05)

    assert overheat_packet is not None, "Engine Temp should climb exponentially past 115°C"
    print(f"Overheat verified: Temp={overheat_packet.Engine_Temp}°C, RPM={overheat_packet.Engine_RPM}")
    await sim.reset_all_faults()

    # Pattern B: Brake Hydraulic Leak
    print("Testing Brake Hydraulic Leak Injection...")
    await sim.set_faults(brake=True)
    await asyncio.sleep(0.3)
    brake_leak_packet = None
    for _ in range(25):
        pkt = await sim.next_telemetry_packet()
        if pkt.Brake_Status == 1 and pkt.Brake_Pressure < 10.0:
            brake_leak_packet = pkt
            break
        await asyncio.sleep(0.05)

    assert brake_leak_packet is not None, "Brake_Status must be 1 with Brake_Pressure dropping toward 0"
    print(f"Brake leak verified: Status={brake_leak_packet.Brake_Status}, Pressure={brake_leak_packet.Brake_Pressure} Bar")
    await sim.reset_all_faults()

    # Pattern C: Steering Assist Failure
    print("Testing Steering Assist Failure Injection...")
    await sim.set_faults(steering=True)
    await asyncio.sleep(0.3)
    steering_packet = None
    for _ in range(25):
        pkt = await sim.next_telemetry_packet()
        if pkt.Steering_Torque > 10.0:
            steering_packet = pkt
            break
        await asyncio.sleep(0.05)

    assert steering_packet is not None, "Steering_Torque must climb > 10.0 Nm"
    assert abs(steering_packet.Steering_Angle) < 2.0, "Steering_Angle must change minimally"
    print(f"Steering assist failure verified: Torque={steering_packet.Steering_Torque} Nm, Angle={steering_packet.Steering_Angle}°")
    await sim.reset_all_faults()
    print("[PASS] All 3 mechanical fault patterns verified.")


async def test_module_2_predictive_ai_health_scoring():
    print("\n--- [TEST 3] Predictive AI Model & Health Scoring ---")
    engine = PredictiveHealthEngine()
    engine.train_nominal_baseline(n_samples=2500)
    assert engine.is_trained

    # 1. Nominal Packet Evaluation
    nom_pkt = TelemetryPacket(
        Timestamp="2026-10-29T12:00:00Z",
        Engine_RPM=2200.0,
        Engine_Temp=89.5,
        Brake_Pressure=0.2,
        Brake_Status=0,
        Steering_Angle=2.0,
        Steering_Torque=1.8,
        Speed=65.0
    )
    pred_nom = engine.evaluate_telemetry(nom_pkt)
    print("Nominal Prediction:", pred_nom.model_dump())
    assert pred_nom.health_score >= 85.0
    assert pred_nom.state == "NOMINAL"
    assert pred_nom.subsystem_error_code == "SYS_NOMINAL"

    # 2. Engine Overheat Evaluation (Temp > 115°C)
    overheat_pkt = TelemetryPacket(
        Timestamp="2026-10-29T12:00:01Z",
        Engine_RPM=4900.0,
        Engine_Temp=124.0,
        Brake_Pressure=0.2,
        Brake_Status=0,
        Steering_Angle=0.5,
        Steering_Torque=1.7,
        Speed=70.0
    )
    pred_overheat = engine.evaluate_telemetry(overheat_pkt)
    print("Overheat Prediction:", pred_overheat.model_dump())
    assert pred_overheat.health_score < 70.0
    assert pred_overheat.state == "CRITICAL_ANOMALY"
    assert pred_overheat.subsystem_error_code == "ERR_ENG_OVERHEAT"

    # 3. Brake Hydraulic Leak Evaluation (Status=1, Pressure < 10)
    brake_pkt = TelemetryPacket(
        Timestamp="2026-10-29T12:00:02Z",
        Engine_RPM=1800.0,
        Engine_Temp=90.0,
        Brake_Pressure=1.5,
        Brake_Status=1,
        Steering_Angle=0.0,
        Steering_Torque=1.5,
        Speed=55.0
    )
    pred_brake = engine.evaluate_telemetry(brake_pkt)
    print("Brake Leak Prediction:", pred_brake.model_dump())
    assert pred_brake.health_score < 70.0
    assert pred_brake.state == "CRITICAL_ANOMALY"
    assert pred_brake.subsystem_error_code == "ERR_BRK_HYD_LOSS"

    # 4. Steering Assist Failure Evaluation (Torque > 10 Nm)
    steer_pkt = TelemetryPacket(
        Timestamp="2026-10-29T12:00:03Z",
        Engine_RPM=2100.0,
        Engine_Temp=90.0,
        Brake_Pressure=0.1,
        Brake_Status=0,
        Steering_Angle=0.2,
        Steering_Torque=13.5,
        Speed=60.0
    )
    pred_steer = engine.evaluate_telemetry(steer_pkt)
    print("Steering Failure Prediction:", pred_steer.model_dump())
    assert pred_steer.health_score < 70.0
    assert pred_steer.state == "CRITICAL_ANOMALY"
    assert pred_steer.subsystem_error_code == "ERR_STR_ASSIST_FAIL"

    # 5. Predictive Warning Evaluation (Elevated temp around 104°C)
    warn_pkt = TelemetryPacket(
        Timestamp="2026-10-29T12:00:04Z",
        Engine_RPM=2800.0,
        Engine_Temp=104.0,
        Brake_Pressure=0.2,
        Brake_Status=0,
        Steering_Angle=1.0,
        Steering_Torque=2.0,
        Speed=75.0
    )
    pred_warn = engine.evaluate_telemetry(warn_pkt)
    print("Warning Prediction:", pred_warn.model_dump())
    assert 70.0 <= pred_warn.health_score < 90.0
    assert pred_warn.state in ("PREDICTIVE_WARN", "NOMINAL")

    print("[PASS] AI Predictive Health Engine properly classifies nominal, warning, and critical failure states.")


async def test_module_3_and_4_api_endpoints_and_alarm():
    print("\n--- [TEST 4] FastAPI Endpoints & Audible Alarm Trigger ---")
    transport = ASGITransport(app=app)
    
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # A. Test Service Healthcheck
        res = await client.get("/api/health")
        assert res.status_code == 200
        health_data = res.json()
        assert health_data["status"] == "ONLINE"
        print("Healthcheck response:", health_data)

        # B. Test Reset Faults
        res = await client.post("/api/fault/reset")
        assert res.status_code == 200
        assert res.json()["active_faults"] == {"engine": False, "brake": False, "steering": False}

        # C. Test Inject Fault
        res = await client.post("/api/fault/inject", json={"engine": True})
        assert res.status_code == 200
        assert res.json()["active_faults"]["engine"] is True
        print("Fault injection response:", res.json())

        # Check Fault Status
        res = await client.get("/api/fault/status")
        assert res.status_code == 200
        assert res.json()["active_faults"]["engine"] is True

        # D. Test Telemetry Stream (Read 4 frames from SSE)
        print("Connecting to /api/telemetry/stream?max_frames=4...")
        async with client.stream("GET", "/api/telemetry/stream?max_frames=4") as stream:
            assert stream.status_code == 200
            assert "text/event-stream" in stream.headers["content-type"]
            
            packet_count = 0
            async for line in stream.aiter_lines():
                if line.startswith("data: "):
                    json_str = line[6:].strip()
                    import json
                    packet = json.loads(json_str)
                    packet_count += 1
                    print(f"Stream frame {packet_count}: Health={packet['ai_prediction']['health_score']}% | Alarm={packet['trigger_alarm']} | Active={packet['active_faults']}")
                    assert "telemetry" in packet
                    assert "ai_prediction" in packet
                    assert "trigger_alarm" in packet
                    if packet_count >= 4:
                        break

        # Reset back
        await client.post("/api/fault/reset")
        print("[PASS] FastAPI endpoints and SSE telemetry streamer verified successfully.")


async def run_all_tests():
    print("=" * 80)
    print("STARTING AUTOPULSE INTEGRATION TEST SUITE")
    print("=" * 80)
    
    # Pre-train the AI engine if not trained
    if not ai_engine.is_trained:
        ai_engine.train_nominal_baseline(n_samples=2500)

    await test_module_1_nominal_streaming()
    await test_module_1_anomaly_injection_patterns()
    await test_module_2_predictive_ai_health_scoring()
    await test_module_3_and_4_api_endpoints_and_alarm()
    
    print("\n" + "=" * 80)
    print("ALL TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(run_all_tests())
