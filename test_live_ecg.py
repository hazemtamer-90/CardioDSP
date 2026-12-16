
import numpy as np

from core.acquisition.live_ecg import LiveECG


def main():
    ecg = LiveECG(
        port="/dev/cu.usbmodem1101",
        sampling_rate=360
    )

    try:
        print("Connecting to Arduino UNO R3...")

        ecg.connect()

        print("Collecting samples...")

        samples = ecg.get_signal(duration=2)
        status = ecg.get_status()

        print("\n========== CARDIODSP LIVE ECG ==========")
        print(f"Samples: {len(samples)}")
        print(f"Minimum ADC: {np.min(samples):.2f}")
        print(f"Maximum ADC: {np.max(samples):.2f}")
        print(f"Mean ADC: {np.mean(samples):.2f}")

        print("\n--- Serial Statistics ---")
        print(f"Received: {status['received']}")
        print(f"Missing: {status['missing']}")
        print(f"Invalid: {status['invalid']}")

        print("\n--- Lead-Off Detection ---")
        print(f"LO+: {status['lo_plus']}")
        print(f"LO-: {status['lo_minus']}")
        print(f"Lead-Off Samples: {status['lead_off_count']}")

        print("\n--- Connection ---")
        print(f"Port: {status['port']}")
        print(f"Connected: {status['connected']}")

        print("========================================")

    except Exception as error:
        print(f"ERROR: {error}")

    finally:
        ecg.disconnect()
        print("Disconnected.")


if __name__ == "__main__":
    main()
