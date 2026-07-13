/*
===========================================
PainSight Syringe Infusion Pump Controller
===========================================

Receives commands from Python

0 -> No Pain -> Pump ON
1 -> Pain -> Pump OFF

Board : Arduino UNO
Driver: A4988
Motor : NEMA17
===========================================
*/

#define STEP_PIN 3
#define DIR_PIN 2
#define ENABLE_PIN 5

const int STEP_DELAY = 800;

bool pumpRunning = false;

void startPump()
{
  digitalWrite(ENABLE_PIN, LOW);
  pumpRunning = true;
}

void stopPump()
{
  digitalWrite(ENABLE_PIN, HIGH);
  pumpRunning = false;
}

void setup()
{
  Serial.begin(9600);

  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  pinMode(ENABLE_PIN, OUTPUT);

  digitalWrite(DIR_PIN, HIGH);

  stopPump();

  Serial.println("PainSight Pump Ready");
}

void loop()
{
  if (Serial.available())
  {
    char command = Serial.read();

    if (command == '0')
    {
      startPump();
    }

    else if (command == '1')
    {
      stopPump();
    }
  }

  if (pumpRunning)
  {
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(5);

    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(STEP_DELAY);
  }
}