const int RELAY_PIN = 8;

// Set to true for most active-LOW modules (LOW = ON, HIGH = OFF)
// Set to false for active-HIGH modules (HIGH = ON, LOW = OFF)
const bool ACTIVE_LOW = false;

void setRelay(bool turnOn) {
  if (ACTIVE_LOW) {
    digitalWrite(RELAY_PIN, turnOn ? LOW : HIGH);
  } else {
    digitalWrite(RELAY_PIN, turnOn ? HIGH : LOW);
  }
}

void setup() {
  pinMode(RELAY_PIN, OUTPUT);
  setRelay(false); // Start safely in the OFF state

  Serial.begin(9600);
  Serial.println("Relay Serial Test Ready.");
  Serial.println("Send '1' or 'on' to turn ON; send '0' or 'off' to turn OFF.");
}

void loop() {
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    cmd.toLowerCase();

    if (cmd == "1" || cmd == "on") {
      setRelay(true);
      Serial.println("Relay: ON (click)");
    } else if (cmd == "0" || cmd == "off") {
      setRelay(false);
      Serial.println("Relay: OFF (click)");
    } else if (cmd.length() > 0) {
      Serial.print("Unknown command: ");
      Serial.println(cmd);
      Serial.println("Use '1'/'on' or '0'/'off'.");
    }
  }
}