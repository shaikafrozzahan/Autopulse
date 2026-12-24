"""
================================================================================
AUTOPULSE - LIVE TERMINAL DEMONSTRATION & CLIENT RUNNER
================================================================================
Connects to the running AutoPulse server at http://localhost:8000.
If the server is not already running, it automatically starts 'main.py' in the
background, waits for the health check to pass, and streams live telemetry.

Demonstration Sequence:
  1. Nominal driving state (Health ~100%, State NOMINAL)
  2. Injected Engine Overheat (Temp climbs > 115°C, RPM erratic, Alarm triggered)
  3. Reset to Nominal (Thermal recovery)
  4. Injected Brake Leak (Pedal engaged, Pressure -> 0, Alarm triggered)
  5. Reset to Nominal (Pressure restored)
  6. Injected Steering Assist Failure (Torque > 10 Nm, minimal angle, Alarm triggered)
  7. Final Reset to Nominal
================================================================================
"""

import sys
import os
import time
import json
import asyncio
import subprocess
import httpx

# Ensure console supports UTF-8 on Windows
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SERVER_URL = "http://localhost:8000"


def format_status(packet: dict) -> str:
    """Format single telemetry frame with ANSI colors and alarm indicator."""
    tel = packet.get("telemetry", {})
    pred = packet.get("ai_prediction", {})
    alarm = packet.get("trigger_alarm", False)

    state = pred.get("state", "UNKNOWN")
    health = pred.get("health_score", 100.0)
    code = pred.get("subsystem_error_code", "SYS_NOMINAL")

    state_color = {
        "NOMINAL": "\033[92m",          # Green
        "PREDICTIVE_WARN": "\033[93m",  # Yellow
        "CRITICAL_ANOMALY": "\033[91m"  # Red
    }.get(state, "\033[0m")
    reset = "\033[0m"

    alarm_str = "\033[91m[!] ALARM\033[0m" if alarm else "\033[90mOFF\033[0m"

    timestamp_display = tel.get("Timestamp", "")[11:19] or "--:--:--"

    return (
        f"[{timestamp_display}] "
        f"Health: {state_color}{health:5.1f}%{reset} | "
        f"State: {state_color}{state:<16}{reset} | "
        f"DTC: \033[96m{code:<20}\033[0m | "
        f"RPM: {tel.get('Engine_RPM', 0.0):4.0f} | "
        f"Temp: {tel.get('Engine_Temp', 0.0):5.1f}°C | "
        f"Brake: {tel.get('Brake_Pressure', 0.0):4.1f} bar ({tel.get('Brake_Status', 0)}) | "
        f"Torque: {tel.get('Steering_Torque', 0.0):4.1f} Nm | "
        f"Alarm: {alarm_str}"
    )


async def check_server_online(client: httpx.AsyncClient) -> bool:
    """Probe /api/health to verify server responsiveness."""
    try:
        res = await client.get(f"{SERVER_URL}/api/health", timeout=1.5)
        return res.status_code == 200
    except Exception:
        return False


def start_server_subprocess() -> subprocess.Popen:
    """Spawn python main.py as a background process."""
    main_script = os.path.join(os.path.dirname(__file__), "main.py")
    print(f"[INFO] Launching background server: {sys.executable} {main_script}")
    
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(
        [sys.executable, main_script],
        creationflags=flags
    )
    return proc


async def run_in_process_fallback():
    """Fallback demonstration if HTTP server cannot be contacted."""
    print("\n[INFO] Running in-process demonstration mode...\n")
    from main import VehicleBusSimulator, PredictiveHealthEngine, ConsoleAlarmManager

    sim = VehicleBusSimulator()
    engine = PredictiveHealthEngine()
    engine.train_nominal_baseline(n_samples=2500)
    alarm_mgr = ConsoleAlarmManager(alert_cooldown_seconds=1.0)

    print("\n--- Phase 1: Nominal Telemetry (3 seconds) ---")
    for _ in range(12):
        pkt = await sim.next_telemetry_packet()
        pred = engine.evaluate_telemetry(pkt)
        alarm = alarm_mgr.trigger_if_critical(pkt, pred, sim.active_faults)
        frame = {
            "telemetry": pkt.model_dump(),
            "ai_prediction": pred.model_dump(),
            "trigger_alarm": alarm,
            "active_faults": sim.active_faults
        }
        print(format_status(frame))
        await asyncio.sleep(0.25)

    print("\n--- Phase 2: Injecting Engine Overheat Defect (5 seconds) ---")
    await sim.set_faults(engine=True)
    for _ in range(20):
        pkt = await sim.next_telemetry_packet()
        pred = engine.evaluate_telemetry(pkt)
        alarm = alarm_mgr.trigger_if_critical(pkt, pred, sim.active_faults)
        frame = {
            "telemetry": pkt.model_dump(),
            "ai_prediction": pred.model_dump(),
            "trigger_alarm": alarm,
            "active_faults": sim.active_faults
        }
        print(format_status(frame))
        await asyncio.sleep(0.25)

    print("\n--- Phase 3: Clearing Engine Overheat -> Injecting Brake Leak (5 seconds) ---")
    await sim.reset_all_faults()
    await sim.set_faults(brake=True)
    for _ in range(20):
        pkt = await sim.next_telemetry_packet()
        pred = engine.evaluate_telemetry(pkt)
        alarm = alarm_mgr.trigger_if_critical(pkt, pred, sim.active_faults)
        frame = {
            "telemetry": pkt.model_dump(),
            "ai_prediction": pred.model_dump(),
            "trigger_alarm": alarm,
            "active_faults": sim.active_faults
        }
        print(format_status(frame))
        await asyncio.sleep(0.25)

    print("\n--- Phase 4: Clearing Brake Leak -> Injecting Steering Assist Failure (5 seconds) ---")
    await sim.reset_all_faults()
    await sim.set_faults(steering=True)
    for _ in range(20):
        pkt = await sim.next_telemetry_packet()
        pred = engine.evaluate_telemetry(pkt)
        alarm = alarm_mgr.trigger_if_critical(pkt, pred, sim.active_faults)
        frame = {
            "telemetry": pkt.model_dump(),
            "ai_prediction": pred.model_dump(),
            "trigger_alarm": alarm,
            "active_faults": sim.active_faults
        }
        print(format_status(frame))
        await asyncio.sleep(0.25)

    await sim.reset_all_faults()
    print("\n[OK] In-process demonstration completed.")


async def run_demo():
    print("=" * 100)
    print("AUTOPULSE PREDICTIVE ANALYTICS ENGINE - LIVE STREAM CONSUMER")
    print("Target Server:", SERVER_URL)
    print("=" * 100)

    server_proc = None

    async with httpx.AsyncClient(timeout=10.0) as client:
        # 1. Check if server is already running
        is_online = await check_server_online(client)
        
        if not is_online:
            print(f"[WARN] AutoPulse server is not currently reachable at {SERVER_URL}.")
            print(f"[INFO] Auto-starting 'python main.py' in the background...")
            try:
                server_proc = start_server_subprocess()
                # Wait up to 6 seconds for server startup & model training
                for attempt in range(20):
                    await asyncio.sleep(0.3)
                    if await check_server_online(client):
                        is_online = True
                        print(f"[OK] Server is now ONLINE on http://localhost:8000 (PID: {server_proc.pid})")
                        break
            except Exception as exc:
                print(f"[ERROR] Failed to auto-start server subprocess: {exc}")

        if not is_online:
            print("[INFO] Falling back to in-process demonstration...")
            await run_in_process_fallback()
            return

        # 2. Reset any active faults on server
        await client.post(f"{SERVER_URL}/api/fault/reset")
        print("[OK] Connected to live server. Reset faults to NOMINAL.")
        print(f"[TIP] Open {SERVER_URL} in your browser to view the interactive web dashboard!")

        # 3. Asynchronous scenario orchestrator
        async def scenario_orchestrator():
            await asyncio.sleep(3.0)
            print("\n>>> [DEMO STEP 1] Injecting ENGINE OVERHEAT Defect...")
            await client.post(f"{SERVER_URL}/api/fault/inject", json={"engine": True})
            
            await asyncio.sleep(6.0)
            print("\n>>> [DEMO STEP 2] Clearing Engine Overheat (Cooling down)...")
            await client.post(f"{SERVER_URL}/api/fault/reset")
            
            await asyncio.sleep(4.0)
            print("\n>>> [DEMO STEP 3] Injecting BRAKE HYDRAULIC LEAK Defect...")
            await client.post(f"{SERVER_URL}/api/fault/inject", json={"brake": True})
            
            await asyncio.sleep(6.0)
            print("\n>>> [DEMO STEP 4] Clearing Brake Hydraulic Leak...")
            await client.post(f"{SERVER_URL}/api/fault/reset")

            await asyncio.sleep(4.0)
            print("\n>>> [DEMO STEP 5] Injecting STEERING ASSIST FAILURE Defect...")
            await client.post(f"{SERVER_URL}/api/fault/inject", json={"steering": True})

            await asyncio.sleep(6.0)
            print("\n>>> [DEMO STEP 6] Clearing All Defects (Restoring Nominal)...")
            await client.post(f"{SERVER_URL}/api/fault/reset")

            await asyncio.sleep(3.0)
            print("\n>>> Demonstration sequence completed successfully.")

        orchestrator_task = asyncio.create_task(scenario_orchestrator())

        # 4. Stream consumer
        print("\nStreaming live telemetry from /api/telemetry/stream...\n")
        try:
            async with client.stream("GET", f"{SERVER_URL}/api/telemetry/stream") as stream:
                async for line in stream.aiter_lines():
                    if line.startswith("data: "):
                        data_json = line[6:].strip()
                        try:
                            packet = json.loads(data_json)
                            print(format_status(packet))
                        except Exception:
                            pass
                    if orchestrator_task.done():
                        break
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[STREAM INFO] Stream finished or disconnected: {e}")

        await orchestrator_task

    print("\nDemonstration complete. Server remains active on http://localhost:8000.")


if __name__ == "__main__":
    try:
        asyncio.run(run_demo())
    except KeyboardInterrupt:
        print("\nExiting demonstration.")
