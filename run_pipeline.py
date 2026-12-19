import subprocess
import sys

def run_step(script_name):
    print(f"\n--- Running {script_name} ---")
    result = subprocess.run([sys.executable, script_name], check=True)
    return result

if __name__ == "__main__":

    run_step("clean_data.py")
    run_step("eda_charts.py")
    print("\npipeline complete! Cleaned data, logs, and all 11 charts are updated.")