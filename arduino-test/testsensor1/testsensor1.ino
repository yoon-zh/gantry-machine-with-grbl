const int SENSOR_PIN = 12;
int lastState = -1;

void setup() {
  Serial.begin(115200);
  // NPN Normally-Open sinks to GND when triggered, so INPUT_PULLUP reads HIGH when idle
  pinMode(SENSOR_PIN, INPUT_PULLUP);
  Serial.println("SN04-N Sensor Test on Pin 12 started...");
}

void loop() {
  int currentState = digitalRead(SENSOR_PIN);

  if (currentState != lastState) {
    if (currentState == LOW) {
      Serial.println("State: METAL DETECTED (Pin 12 = LOW)");
    } else {
      Serial.println("State: NO METAL / CLEAR (Pin 12 = HIGH)");
    }
    lastState = currentState;
  }

  delay(50);
}