void setup() {
  Serial.begin(115200);
  // Wait for serial port to connect (useful for native USB boards)
  while (!Serial) { ; }
  Serial.println("MEGA_READY");
}

void loop() {
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim(); // Remove any \r or whitespace

    if (cmd.length() > 0) {
      // Simulate processing a gantry move command
      if (cmd.startsWith("MOVE")) {
        Serial.println("OK: " + cmd);
        // Put stepper logic here later
        delay(200); // Simulate short movement time
      }
      else if (cmd == "PING") {
        Serial.println("PONG");
      }
      else {
        Serial.println("ERR: UNKNOWN_CMD");
      }
    }
  }
}