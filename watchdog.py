import subprocess
import os
import time
from datetime import datetime, timedelta
import re
import asyncio
from telegram import Bot

# --- Configuration ---
SCAN_DIR = "/home/admin/scans"
CHECK_INTERVAL = 10  # seconds between directory checks
REBOOT_THRESHOLD = 20  # seconds delay allowed before rebooting

BOT_TOKEN = '7535905628:AAH3X2_8X1tUlSvqfvSc-KUj9kEqNdMh_mw'
TARGET_CHAT_ID = 5642006266

async def notify_user(text: str) -> None:
    bot = Bot(token=BOT_TOKEN)
    await bot.send_message(chat_id=TARGET_CHAT_ID, text=text)

# --- Helper Function ---
def extract_timestamp_from_filename(filename):
    """
    Extracts and converts the timestamp from the filename.
    Expects the filename to start with a timestamp of the form:
    YYYY-MM-DD_HH.MM.SS.x (where x can be one or more digits for fractional seconds)
    """
    # Look for a pattern matching: 2025-02-11_11.15.19.5
    match = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}\.\d{2}\.\d{2}\.\d+)", filename)
    if match:
        timestamp_str = match.group(1)
        # Split to isolate fractional seconds
        try:
            date_part, hour, minute, second_fraction = re.split(r'[_\.]', timestamp_str, maxsplit=3)
            # The remaining part (second_fraction) contains seconds and fractional part, e.g., "19.5"
            # Instead, we split once more on '.' to get seconds and fraction separately.
            seconds_split = second_fraction.split('.')
            if len(seconds_split) == 2:
                seconds, fraction = seconds_split
                # Pad fraction to 6 digits for microseconds
                fraction_padded = (fraction + "000000")[:6]
                # Reconstruct the timestamp string to be parsed
                new_timestamp_str = f"{date_part}_{hour}.{minute}.{seconds}.{fraction_padded}"
                return datetime.strptime(new_timestamp_str, "%Y-%m-%d_%H.%M.%S.%f")
            else:
                # If no fraction splitting is needed, try to parse directly
                return datetime.strptime(timestamp_str, "%Y-%m-%d_%H.%M.%S.%f")
        except Exception:
            return None
    return None

# --- Main ---
if __name__ == "__main__":
    start_time = datetime.now()
    fileRecordingStarted = False

    # Start as a background process
    process = subprocess.Popen(["python3", "gr-radio_astro/examples/DSPIRA/DSPIRA_Spectrometer.py"])
    asyncio.run(notify_user("DSPIRA_Spectrometer.py process started."))
    print("DSPIRA_Spectrometer.py process started.")

    try:
        while True:
            time.sleep(CHECK_INTERVAL)
            all_times = []

            # Look for all files in the SCAN_DIR and extract the timestamps
            for fname in os.listdir(SCAN_DIR):
                ftime = extract_timestamp_from_filename(fname)
                if ftime:
                    all_times.append(ftime)

            if not all_times:
                print("No valid files found in the scans directory.")
                continue

            latest_time = max(all_times)
            print(f"Latest timestamp found: {latest_time}")

            # Set fileRecordingStarted to True when a file with a timestamp later than the start time is found
            if latest_time > start_time:
                if not fileRecordingStarted:
                    print("File recording has started.")
                    # Notify the user via Telegram about the start of file recording
                    now = datetime.now()
                    asyncio.run(notify_user(f"File recording has started. Latest file timestamp: {latest_time}\nCurrent system date time: {now}"))

                fileRecordingStarted = True

            if fileRecordingStarted:
                now = datetime.now()
                delay = (now - latest_time).total_seconds()
                print(f"Time delay from the latest file: {delay} seconds")
                # If the latest timestamp is greater than REBOOT_THRESHOLD seconds behind current time, reboot
                if delay > REBOOT_THRESHOLD:
                    print("Latest file is too old. Rebooting the system...")
                    # Notify the user via Telegram about latest file timestamp and system date time
                    asyncio.run(notify_user(f"Latest file timestamp: {latest_time}\nCurrent system date time: {now}"))
                    asyncio.run(notify_user(f"Time delay from the latest file: {delay} seconds"))
                    asyncio.run(notify_user(f"Rebooting system."))
                    
                    subprocess.run(["sudo", "reboot"])
                    break

    except KeyboardInterrupt:
        print("Script interrupted. Terminating DSPIRA_Spectrometer.py process...")
        process.terminate()
        process.wait()

        
