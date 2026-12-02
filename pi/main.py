import serial # pip install pyserial
import time

# Change this port to match your OS ('COM3' on Windows, '/dev/cu.usbmodem...' on Mac, '/dev/ttyACM0' on Pi)
PORT = 'COM3'  
BAUD = 115200

# Opening the serial port resets the Arduino Mega!
ser = serial.Serial(PORT, BAUD, timeout=2)
time.sleep(2)  # Wait 2 seconds for the Mega bootloader to finish resetting

# Read the startup message ("MEGA_READY")
startup = ser.readline().decode('utf-8').strip()
print(f"Arduino says: {startup}")

def send_command(cmd):
    print(f"Sending: {cmd}")
    ser.write((cmd + '\n').encode('utf-8'))
    response = ser.readline().decode('utf-8').strip()
    print(f"Received: {response}\n")
    return response

# Test sequence
send_command("PING")
send_command("MOVE X100 Y50 F1200")
send_command("MOVE X0 Y0 F1200")

ser.close()