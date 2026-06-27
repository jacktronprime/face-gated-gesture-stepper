/*
  Arduino Uno + DM556 Stepper Driver Test

  SAFETY:
  - Never power the stepper motor directly from the Arduino.
  - Power the motor from its external motor power supply through the DM556.
  - Turn off motor power before changing any wiring.
  - This sketch assumes common-anode control wiring: PUL+ and DIR+ go to 5V,
    while Arduino pins D2 and D3 connect to PUL- and DIR-.
*/

// Arduino pins connected to the driver's negative signal inputs.
const int stepPin = 2;
const int dirPin = 3;

// A typical 1.8-degree stepper has 200 full steps per revolution.
// Increase this value if the DM556 is configured for microstepping.
long stepsPerRev = 200;

// Delay between step pulses. A larger value makes the motor move more slowly.
unsigned long stepDelayUs = 3000;

// 's' means stopped. It changes to 'f' or 'b' for continuous motion.
char motionCommand = 's';


void printInstructions() {
  Serial.println();
  Serial.println("DM556 stepper motor test");
  Serial.println("Enter one of these commands:");
  Serial.println("  f = rotate forward continuously");
  Serial.println("  b = rotate backward continuously");
  Serial.println("  s = stop");
  Serial.println("  h = rotate 180 degrees forward, then return home");
  Serial.println();
}


void setDirection(bool forward) {
  // Change HIGH and LOW around if your motor's directions appear reversed.
  digitalWrite(dirPin, forward ? HIGH : LOW);

  // Give the driver a moment to recognize the new direction.
  delayMicroseconds(20);
}


void takeOneStep() {
  // With common-anode wiring, pulling PUL- LOW creates the step pulse.
  digitalWrite(stepPin, LOW);
  delayMicroseconds(10);
  digitalWrite(stepPin, HIGH);

  // This delay controls how quickly the next step occurs.
  delayMicroseconds(stepDelayUs);
}


bool moveNumberOfSteps(long numberOfSteps, bool forward) {
  setDirection(forward);

  for (long stepNumber = 0; stepNumber < numberOfSteps; stepNumber++) {
    // Allow the s command to interrupt the automatic 180-degree test.
    if (Serial.available() > 0) {
      char command = tolower(Serial.read());

      if (command == 's') {
        digitalWrite(stepPin, HIGH);
        Serial.println("Automatic move stopped.");
        return false;
      }
    }

    takeOneStep();
  }

  return true;
}


void runHomeTest() {
  // Half a revolution is half of the configured steps per revolution.
  long halfTurnSteps = stepsPerRev / 2;

  motionCommand = 's';
  Serial.println("Moving 180 degrees forward...");

  if (!moveNumberOfSteps(halfTurnSteps, true)) {
    return;
  }

  // Pause while stopped before reversing direction.
  delay(500);
  Serial.println("Returning 180 degrees backward...");

  if (!moveNumberOfSteps(halfTurnSteps, false)) {
    return;
  }

  digitalWrite(stepPin, HIGH);
  Serial.println("Home test complete.");
}


void setup() {
  pinMode(stepPin, OUTPUT);
  pinMode(dirPin, OUTPUT);

  // HIGH is the idle state for PUL- with common-anode wiring.
  digitalWrite(stepPin, HIGH);
  digitalWrite(dirPin, HIGH);

  Serial.begin(9600);
  printInstructions();
}


void loop() {
  // Read a command when one is waiting in the Serial Monitor.
  if (Serial.available() > 0) {
    char command = tolower(Serial.read());

    if (command == 'f') {
      motionCommand = 'f';
      setDirection(true);
      Serial.println("Rotating forward. Send s to stop.");
    } else if (command == 'b') {
      motionCommand = 'b';
      setDirection(false);
      Serial.println("Rotating backward. Send s to stop.");
    } else if (command == 's') {
      motionCommand = 's';
      digitalWrite(stepPin, HIGH);
      Serial.println("Stopped.");
    } else if (command == 'h') {
      runHomeTest();
    } else if (command != '\n' && command != '\r') {
      Serial.println("Unknown command. Use f, b, s, or h.");
    }
  }

  // Continuous movement sends one step each time through loop().
  if (motionCommand == 'f' || motionCommand == 'b') {
    takeOneStep();
  }
}
