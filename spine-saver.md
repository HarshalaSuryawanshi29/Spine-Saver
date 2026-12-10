```cpp
#include <ESP8266WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <MPU6050.h>

const char* ssid = "YOUR_WIFI_SSID";
const char* pass = "idkbutily";

IPAddress host(10, 59, 132, 249);
const int  port = 5005;

WiFiUDP udp;
MPU6050 mpu;

int16_t ax, ay, az, gx, gy, gz;
float pitch = 0, roll = 0;

const float ALPHA      = 0.98;
const float GYRO_SCALE = 131.0;

unsigned long lastTime = 0;

void setup() {
  Serial.begin(9600);

  Wire.begin(D2, D1);
  Wire.setClock(400000);
  mpu.initialize();
  Serial.println(mpu.testConnection() ? "MPU OK" : "MPU FAIL");

  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, HIGH);

  WiFi.mode(WIFI_STA);
  WiFi.setSleepMode(WIFI_NONE_SLEEP);
  WiFi.begin(ssid, pass);
  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
    Serial.print('.');
  }

  digitalWrite(LED_BUILTIN, LOW);
  Serial.println();
  Serial.println(WiFi.localIP());

  udp.begin(port);

  lastTime = millis();
  Serial.println("ax,ay,az,gx,gy,gz,pitch,roll");
}

void loop() {
  unsigned long now = millis();
  float dt = (now - lastTime) / 1000.0;
  lastTime = now;

  mpu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);

  // Complementary filter
  float aPitch = atan2((float)ay,  (float)az) * 180.0 / PI;
  float aRoll  = atan2((float)-ax, (float)az) * 180.0 / PI;
  pitch = ALPHA * (pitch + (gx / GYRO_SCALE) * dt) + (1 - ALPHA) * aPitch;
  roll  = ALPHA * (roll  + (gy / GYRO_SCALE) * dt) + (1 - ALPHA) * aRoll;

  char buf[64];
  snprintf(buf, sizeof(buf), "%d,%d,%d,%d,%d,%d,%.1f,%.1f",
           ax, ay, az, gx, gy, gz, pitch, roll);

  udp.beginPacket(host, port);
  udp.write(buf);
  udp.endPacket();

  Serial.println(buf);

  delay(50); // 20Hz
}
```

PC receiver unchanged, just prints all 8 values:

```python
import socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))
print("ax,ay,az,gx,gy,gz,pitch,roll")

while True:
    data, addr = sock.recvfrom(64)
    print(data.decode())
```

---

Notes
-----

- This file provides a minimal ESP8266 sketch example and a simple Python UDP receiver snippet for local testing.
- For full firmware and wiring details see [Dashboard/hardware.md](Dashboard/hardware.md) and `Spine-Saver-ML/spine_saver_esp8266.ino`.