
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

OPTIONS = {
    "1": ("Face and Eye Detection", ROOT / "src" / "01_face_detect.py"),
    "2": ("Color Object Tracking", ROOT / "src" / "02_color_detect.py"),
    "3": ("YOLO Object Detection", ROOT / "src" / "03_yolo_detect.py"),
}


def main():
    while True:
        print("\n" + "=" * 45)
        print(" REAL-TIME COMPUTER VISION TOOLKIT")
        print("=" * 45)

        for key, (label, _) in OPTIONS.items():
            print(f"{key}. {label}")

        print("0. Exit")

        choice = input("\nChoose a demo (0-3): ").strip()

        if choice == "0":
            print("Goodbye!")
            break

        if choice not in OPTIONS:
            print("Invalid choice. Try again.")
            continue

        label, script = OPTIONS[choice]

        print(f"\nStarting {label}...")

        if not script.exists():
            print(f"File not found: {script}")
            continue

        subprocess.run([sys.executable, str(script)])

        input("\nPress Enter to return to menu...")


if __name__ == "__main__":
    main()
