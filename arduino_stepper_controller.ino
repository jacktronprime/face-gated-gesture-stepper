/*
  Arduino Uno + DM556 Stepper Driver Controller

  SAFETY:
  - Never power the stepper motor directly from the Arduino.
  - Power the motor from its external motor power supply through the DM556.
  - Turn off motor power before changing any wiring.
  - This sketch assumes common-anode control wiring: PUL+ and DIR+ go to 5V,
    while Arduino pins D2 and D3 connect to PUL- and DIR-.

  Serial commands:
  - f = rotate forward continuously
  - b = rotate backward continuously
  - s = stop
  - h = rotate 180 degrees forward, then return home
*/

const int stepPin = 2;
const int dirPin = 3;

long stepsPerRev = 200;
unsigned long stepDelayUs = 3000;
char motionCommand = 's';


void printInstructions() {
  Serial.println();
  Serial.println("DM556 stepper motor controller");
  Serial.println("Enter one of these commands:");
  Serial.println("  f = rotate forward continuously");
  Serial.println("  b = rotate backward continuously");
  Serial.println("  s = stop");
  Serial.println("  h = rotate 180 degrees forward, then return home");
  Serial.println();
}


void setDirection(bool forward) {
  digitalWrite(dirPin, forward ? HIGH : LOW);
  delayMicroseconds(20);
}


void takeOneStep() {
  digitalWrite(stepPin, LOW);
  delayMicroseconds(10);
  digitalWrite(stepPin, HIGH);
  delayMicroseconds(stepDelayUs);
}


bool moveNumberOfSteps(long numberOfSteps, bool forward) {
  setDirection(forward);

  for (long stepNumber = 0; stepNumber < numberOfSteps; stepNumber++) {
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
  long halfTurnSteps = stepsPerRev / 2;

  motionCommand = 's';
  Serial.println("Moving 180 degrees forward...");

  if (!moveNumberOfSteps(halfTurnSteps, true)) {
    return;
  }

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

  digitalWrite(stepPin, HIGH);
  digitalWrite(dirPin, HIGH);

  Serial.begin(9600);
  printInstructions();
}


void loop() {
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

  if (motionCommand == 'f' || motionCommand == 'b') {
    takeOneStep();
  }
}
