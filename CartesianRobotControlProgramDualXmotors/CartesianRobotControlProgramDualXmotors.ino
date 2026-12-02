#include <AccelStepper.h>

#define limitSwitchX 9    // X-axis limit switches
#define limitSwitchY 10   // Y-axis limit switches
#define limitSwitchZ 11   // Z-axis limit switches
const int enablePin = 8;  // Enable signal output terminal

// Define the stepper motors and the pins they will use
// Two motors to drive x-axis
AccelStepper stepper1(1, 2, 5); // (Type:driver, STEP, DIR)
AccelStepper stepper2(1, 3, 6); // (Type:driver, STEP, DIR)
// One motor to drive y-axis
AccelStepper stepper3(1, 4, 7); // (Type:driver, STEP, DIR)
// One motor to drive z-axis
AccelStepper stepper4(1, 12, 13); // (Type:driver, STEP, DIR)

char cmd;        //For motor control commands, e.g. enable, start, stop, etc.
int data;        //For motor control parameters, e.g. displacement, speed, etc. 
                 //type in commands in serial monitor
int start_key;
float coordX[3] = {2000, 3000, 4000};
float coordY[3] = {2000, 4000, 2000};
//float pointX[4] = {8000, -8000,-8000,8000};
//float pointY[4] = {0, -8000,8000,0};
float tAccMain = 1.0;

void setup() {
  // put your setup code here, to run once:
  //Initialize the IO terminals, to define them as input/output
  pinMode(enablePin,OUTPUT);// pin 8
  pinMode(limitSwitchX, INPUT_PULLUP); //pin 9
  pinMode(limitSwitchY, INPUT_PULLUP); //pin 10
  pinMode(limitSwitchZ, INPUT_PULLUP); //pin 11
  //Initialize the Enable terminal
  digitalWrite(enablePin,HIGH); // Logic High as disabled

  
  // Set initial speed/acceleration values for all stepper motors
  stepper1.setMaxSpeed(2000);
  stepper1.setSpeed(200);
  stepper1.setAcceleration(3000);

  stepper2.setMaxSpeed(2000);
  stepper2.setSpeed(200);
  stepper2.setAcceleration(3000);

  stepper3.setMaxSpeed(2000);
  stepper3.setSpeed(200);
  stepper3.setAcceleration(3000);

  stepper4.setMaxSpeed(2000);
  stepper4.setSpeed(200);
  stepper4.setAcceleration(3000);

  start_key = 0;

  Serial.begin(9600); //set up the serial communication with the frequency at 9600 bit rate
  Serial.println(F("Please input motor command:"));

}

void loop() {
  // put your main code here, to run repeatedly:
  // limit switch npn type promixity sensor, once triggered, it send out a logic zero
  // During  operation of the machine, when the limit switches are triggered, disable all motors immediately
  while (digitalRead(limitSwitchX) == 0 || digitalRead(limitSwitchY) == 0 || digitalRead(limitSwitchZ) == 0){
    delay(1000);
    digitalWrite(enablePin,HIGH);
    }

  if (Serial.available()) {     // 检查串口缓存是否有数据等待传输 Wait for the user to input commands+parameters
                                //  e.g. v1000, move the motor for a displacement of 1000 pulse (units)
                                //  "v" is the control command for "moveTo", 
                                //  "1000" is the parameter for a displacement of 1000 pulse (units)
    cmd = Serial.read();        // 获取电机指令中指令信息  Character "cmd" stores the control command, e.g. "v"  
    Serial.print(F("cmd = "));
    Serial.print(cmd);    
    Serial.print(F(" , ")); 

    data = Serial.parseInt();   // 获取电机指令中参数信息  Integer "data" store the control parameters
    Serial.print(F("data = "));
    Serial.print(data);   
    Serial.println(F("")); 

    runUsrCmd(); // control programme defining the available taskes that are designed for the robot

  }

  //These commands make the stepper motors to be in action
  stepper1.run();
  stepper2.run();
  stepper3.run();
  stepper4.run();

}

//A subroutine defining the control sequence of a Cartesian robot, any CNC machines
void runUsrCmd(){
  switch(cmd){
    case 'e':  //Enable all motors before action
      digitalWrite(enablePin,LOW); // Set the enable pin to be "low" to enable motors
      Serial.print(F("Motors Enabled")); // Print out information indicating the motors are ready
      break;

    case 'h':  //Home action for all axes of the robot, to let them to go back to Origin of the machine
               // before you do a new task
      Serial.print(F("Homing Executing: "));
      homeAction();
      Serial.print(F("Homing Executed "));
      break;
    
    case 'o': //Use currentPosition, to show the current position of every of the 3 axis after an operation
      Serial.print(F("stepper1 Position: ")); 
      Serial.println(stepper1.currentPosition());
      Serial.print(F("stepper2 Position: ")); 
      Serial.println(stepper2.currentPosition()); 
      Serial.print(F("stepper3 Position: ")); 
      Serial.println(stepper3.currentPosition());
      break;

    case 'v': //利用moveTo函数使电机运行到用户指定坐标位置，moveTo函数不会“block”程序。
              //For absolute motion of each axis
      Serial.print(F("Motors 'moveTo' "));  Serial.println(data); 
      stepper1.moveTo(data);  // x-axis motor 1
      stepper2.moveTo(data);  // x-axis motor 2
      stepper3.moveTo(data);  // y-axis motor
      stepper4.moveTo(data);  // z-axis motor
      break;
    case 'b':
      Serial.print(F("MotorX 'moveTo' "));  Serial.println(data); 
      stepper1.moveTo(data);
      break;
    case 'c':
      Serial.print(F("MotorY 'moveTo' "));  Serial.println(data); 
      stepper2.moveTo(data);
      break;
    case 'z':
      Serial.print(F("MotorZ 'moveTo' "));  Serial.println(data); 
      stepper3.moveTo(data);
      break;


    case 'm': //For relative motion
      Serial.print(F("Motors 'move'  "));  Serial.println(data); 
      stepper1.move(data); 
      stepper2.move(data);
      stepper3.move(data);
      stepper4.move(data);
      break;

    case 'j'://DO NOT TRY FOR THE TIME BEING
      //Serial.print(F("Jog motion in process"));  Serial.println(data); 

      if (data == 0){
        stepper1.stop();
        Serial.print(F("Motor1 Jog stop "));
        break;
      }else{
        if (data > 0){
          Serial.print(F("Motor1 Jog positive "));
          Serial.println(data);
          stepper1.moveTo(data);
        }else if (data < 0){
          Serial.print(F("Motor1 Jog negative "));
          Serial.println(data);
          stepper1.moveTo(data);
        }
      }
      
      break;
    

    case 's':   //利用setCurrentPosition函数设置当前位置为用户指定位置值。
                // Use this command to set the current position to desired value
                // DO NOT TRY RIGHT NOW
                
      Serial.print(F("Set stepper1 Current Position to "));
      Serial.println(data);
      stepper1.setCurrentPosition(data);
      stepper2.setCurrentPosition(data);
      stepper3.setCurrentPosition(data);
      stepper4.setCurrentPosition(data);

      break;

    case 'a':  //利用setAcceleration函数设置加速度 //a2000
               // Set the acceleration of all motors
      Serial.print(F("Motors 'setAcceleration' "));
      Serial.println(data);
      stepper1.setAcceleration(data); 
      stepper2.setAcceleration(data); 
      stepper3.setAcceleration(data);
      stepper4.setAcceleration(data);
      break;

    case 'x':  //利用setMaxSpeed函数设置最大速度   // x3200
               // Set the maximum speed of all motors
      Serial.print(F("Motors 'setMaxSpeed' "));
      Serial.println(data);
      stepper1.setMaxSpeed(data);
      stepper2.setMaxSpeed(data);
      stepper3.setMaxSpeed(data);
      stepper4.setMaxSpeed(data);
      break;

    case 'p': //linear interpolation
              // Coordinated motion
              //Need motion planning
      
      //linearInterpolation(coordX, coordY, 2, 2, 1);
      //triangle();
      linearInterpolation2(coordX, coordY, 3, tAccMain);
      break;

    case 't':
      stepper1.stop();
      stepper2.stop();
      stepper3.stop();
      stepper4.stop();
      Serial.print(F("Motor stopped "));
      break;

    case 'd':  //Disable all axes
      digitalWrite(enablePin,HIGH);
      Serial.print(F("Motor disabled"));   
      break;

    default:  // Unknown commands
      Serial.println(F("Unknown Command"));
 
  }
  
}

void homeAction(){
  // Move the X-axis to the initial position - homing
  while (digitalRead(limitSwitchX) != 0) { //Homing of x-axis
    stepper1.setSpeed(1600);
    stepper2.setSpeed(1600);
    stepper1.runSpeed();
    stepper2.runSpeed();
  }
  stepper1.setCurrentPosition(0);
  stepper2.setCurrentPosition(0);
  delay(20);
  // Move 16000 steps/pulses/units back from the limit switch
  while (stepper1.currentPosition() != -16000) {
    stepper1.setSpeed(-1600);
    stepper2.setSpeed(-1600);
    stepper1.run();
    stepper2.run();
  }
  stepper1.setCurrentPosition(0);
  stepper2.setCurrentPosition(0);

  // Move the Y-axis to the initial position - homing
  while (digitalRead(limitSwitchY) != 0) {
    stepper3.setSpeed(1600);
    stepper3.runSpeed();
  }
  stepper3.setCurrentPosition(0);
  delay(20);
  // Move 16000 steps back from the limit switch
  while (stepper3.currentPosition() != -16000) {
    stepper3.setSpeed(-1600);
    stepper3.run();
  }
  stepper3.setCurrentPosition(0);

  
  // Move the Z-axis to the initial position - homing
  while (digitalRead(limitSwitchZ) != 0) {
    stepper4.setSpeed(-1600);
    stepper4.runSpeed();
  }
  stepper4.setCurrentPosition(0);
  delay(20);
  // Move 8000 steps back from the limit switch
  while (stepper4.currentPosition() != 8000) {
    stepper4.setSpeed(1600);
    stepper4.run();
  }
  stepper4.setCurrentPosition(0);
}

/*void triangle(){
  int newpointX,newpointY;
  float xOld=0, yOld=0;
  float delx,dely;
  float speedx,speedy;
  newpointX=pointX[0];
  newpointY=pointY[0];
  while (stepper1.currentPosition() != newpointX && stepper2.currentPosition() != newpointY) {
        stepper1.setSpeed(1600);
        stepper1.run();
  }
  delay(2000);
 while (stepper3.currentPosition() != 1000) {
    stepper3.setSpeed(1600);
    stepper3.run();
  }
  

}*/
  // Move 200 steps back from the limit switch

void square(){
  // Move the slider to the initial position - homing
  while ((stepper1.currentPosition() != -8000)&&(stepper2.currentPosition() != -8000)) {
    stepper1.setSpeed(-2000);
    stepper1.run();
    stepper2.setSpeed(-1000);
    stepper2.run();
  }
  delay(1000);
   while (stepper3.currentPosition() != 2000) {
    stepper3.setSpeed(1600);
    stepper3.run();
  }

  delay(1000);
  while ((stepper2.currentPosition() != 8000)) {
    stepper2.setSpeed(2000);
    stepper2.run();
  }
  delay(1000);
  while ((stepper1.currentPosition() != 8000)&&(stepper2.currentPosition() != 0)) {
    stepper1.setSpeed(2000);
    stepper1.run();
    stepper2.setSpeed(-1000);
    stepper2.run();
  }
  delay(1000);
  while (stepper3.currentPosition() != -2000) {
    stepper3.setSpeed(-1600);
    stepper3.run();
  }
  
}

void linearInterpolation(float *xData, float *yData, int nX, int nY, float tAcc){

  float velX, accX;
  float velY, accY;
  float tMoveX, tMoveY;

  for (int i = 0; i < nX; i++){
    for (int j = 0; j < nY; j++){
      if(*xData < *yData){
        velY = 2000;
        accY = 2000;
        tMoveY = *yData/velY - tAcc;
        tMoveX = tMoveY;
        velX = *xData/(tMoveX + tAcc);
        accX = velX/tAcc;
      
      }else if(*xData > *yData){
        velX = 2000;
        accX = 2000;
        tMoveX = *xData/velX - tAcc;
        tMoveY = tMoveX;
        velY = *yData/(tMoveY + tAcc);
        accY = velY/tAcc;
      }else{
        velX = 2000; accX = 2000;
        velY = 2000; accY = 2000;
      }
      while (stepper1.currentPosition() != *xData && stepper2.currentPosition() != *yData) {
        stepper1.setSpeed(velX);
        stepper1.setAcceleration(accX);
        stepper1.run();
        stepper2.setSpeed(velY);
        stepper2.setAcceleration(accY);
        stepper2.run();
      }
        delay(2000);
      while (stepper3.currentPosition() != 4000) {
        stepper3.setSpeed(2000);
        stepper3.run();
      }

      Serial.print(F("stepper1 Position: ")); 
      Serial.println(stepper1.currentPosition());
      Serial.print(F("stepper2 Position: ")); 
      Serial.println(stepper2.currentPosition()); 
      Serial.print(F("stepper3 Position: ")); 
      Serial.println(stepper3.currentPosition());
      delay(3000);

      while (stepper3.currentPosition() != 0){
        stepper3.setSpeed(-1000);
        //stepper3.moveTo(0);
        stepper3.run();
      }
      delay(1000);
      while (stepper1.currentPosition() != 0 && stepper2.currentPosition() != 0) {
        stepper1.setSpeed(-velX);
        stepper1.run();
        stepper2.setSpeed(-velY);
        stepper2.run();
      }
      Serial.print(F("stepper1 Position: ")); 
      Serial.println(stepper1.currentPosition());
      Serial.print(F("stepper2 Position: ")); 
      Serial.println(stepper2.currentPosition()); 
      Serial.print(F("stepper3 Position: ")); 
      Serial.println(stepper3.currentPosition());
      delay(1000);
    

      *yData++;
    }
    *xData++;
    }
  
}





void linearInterpolation2(float *xData, float *yData, int nXY, float tAccSublinearInter2){

  

  float velX, accX;
  float velY, accY;
  //float tMoveX, tMoveY;

  float xOld = 0;
  float yOld = 0;

  float xFirst = 0;
  float yFirst = 0;

  float deltaX = 0;
  float deltaY = 0;

  for (int i = 0; i < nXY; i++){

    if(i == 0){
      xFirst = *xData;
      yFirst = *yData;
    }

    Serial.println(xFirst);
    Serial.println(yFirst);
    

    deltaX = *xData - xOld;
    deltaY = *yData - yOld;

    float* motionPara = new float[4];
    calculateMotionPara1(motionPara, abs(deltaX), abs(deltaY), tAccSublinearInter2);
    

  
      /*if(abs(deltaX) < abs(deltaY)){
        velY = 2000;
        accY = 2000;
        tMoveY = abs(deltaY)/velY - tAcc;
        tMoveX = tMoveY;
        velX = abs(deltaX)/(tMoveX + tAcc);
        accX = velX/tAcc;
      
      }else if(abs(deltaX) > abs(deltaY)){
        velX = 2000;
        accX = 2000;
        tMoveX = abs(deltaX)/velX - tAcc;
        tMoveY = tMoveX;
        velY = abs(deltaY)/(tMoveY + tAcc);
        accY = velY/tAcc;
      }else{
        velX = 2000; accX = 2000;
        velY = 2000; accY = 2000;
      }*/

      velX = motionPara[0];
      accX = motionPara[1];
      velY = motionPara[2];
      accY = motionPara[3];

      delete[] motionPara;
      

      int situ = 0;

      if(deltaX >= 0 && deltaY >= 0){
        situ = 1;
      }else if(deltaX >= 0 && deltaY < 0){
        situ = 2;
      }else if(deltaX < 0 && deltaY >= 0){
        situ = 3;
      }else{
        situ = 4;
      }

      switch(situ){
        case 1:
          while (stepper1.currentPosition() != *xData && stepper2.currentPosition() != *yData) {
            stepper1.setSpeed(velX);
            stepper1.setAcceleration(accX);
            stepper1.run();
            stepper2.setSpeed(velY);
            stepper2.setAcceleration(accY);
            stepper2.run(); 
          }
          break;

        case 2:
          while (stepper1.currentPosition() != *xData && stepper2.currentPosition() != *yData) {
            stepper1.setSpeed(velX);
            stepper1.setAcceleration(accX);
            stepper1.run();
            stepper2.setSpeed(-velY);
            stepper2.setAcceleration(-accY);
            stepper2.run(); 
          }
          break;

        case 3:
          while (stepper1.currentPosition() != *xData && stepper2.currentPosition() != *yData) {
            stepper1.setSpeed(-velX);
            stepper1.setAcceleration(-accX);
            stepper1.run();
            stepper2.setSpeed(velY);
            stepper2.setAcceleration(accY);
            stepper2.run(); 
          }
          break;

        case 4:
          while (stepper1.currentPosition() != *xData && stepper2.currentPosition() != *yData) {
            stepper1.setSpeed(-velX);
            stepper1.setAcceleration(-accX);
            stepper1.run();
            stepper2.setSpeed(-velY);
            stepper2.setAcceleration(-accY);
            stepper2.run(); 
          }
          break;
      }
           
     /* while (stepper1.currentPosition() != *xData && stepper2.currentPosition() != *yData) {
        stepper1.setSpeed(velX);
        stepper1.setAcceleration(accX);
        stepper1.run();
        stepper2.setSpeed(velY);
        stepper2.setAcceleration(accY);
        stepper2.run();
      }*/
        delay(2000);


      if(i == 0){
        while (stepper3.currentPosition() != 6300) {
          stepper3.setSpeed(2000);
          stepper3.run();
          }

  //delay(2000);
      }

      Serial.println(i);  

      Serial.print(F("stepper1 Position: ")); 
      Serial.println(stepper1.currentPosition());
      Serial.print(F("stepper2 Position: ")); 
      Serial.println(stepper2.currentPosition()); 
      Serial.print(F("stepper3 Position: ")); 
      Serial.println(stepper3.currentPosition());

      Serial.print(F("DeltaX ")); 
      Serial.println(deltaX);
      Serial.print(F("DeltaY ")); 
      Serial.println(deltaY); 

      Serial.print(F("VelX ")); 
      Serial.println(velX);
      Serial.print(F("VelY ")); 
      Serial.println(velY); 


      
      delay(2000);

      


      xOld = *xData;
      yOld = *yData;



      if(i < 2){
        *yData++;
        *xData++;  
      }

    float xxx = *xData;
    float yyy = *yData;

    Serial.println(xxx);
    Serial.println(yyy);
    }

    float dxBack = *xData - xFirst;
    float dyBack = *yData - yFirst;

    float* motionPara = new float[4];
    calculateMotionPara1(motionPara, dxBack, dyBack, tAccSublinearInter2);
    velX = motionPara[0];
    accX = motionPara[1];
    velY = motionPara[2];
    accY = motionPara[3];

    delete[] motionPara;

    

    /*if(dxBack < dyBack){
        velY = 2000;
        accY = 2000;
        tMoveY = dyBack/velY - tAcc;
        tMoveX = tMoveY;
        velX = dxBack/(tMoveX + tAcc);
        accX = velX/tAcc;
      
      }else if(dxBack > dyBack){
        velX = 2000;
        accX = 2000;
        tMoveX = dxBack/velX - tAcc;
        tMoveY = tMoveX;
        velY = dyBack/(tMoveY + tAcc);
        accY = velY/tAcc;
      }else{
        velX = 2000; accX = 2000;
        velY = 2000; accY = 2000;
      }*/

      /*while (stepper1.currentPosition() != xFirst && stepper2.currentPosition() != yFirst) {
        stepper1.setSpeed(-velX);
        stepper1.setAcceleration(-accX);
        stepper1.run();
        stepper2.setSpeed(-velY);
        stepper2.setAcceleration(-accY);
        stepper2.run();
      }*/

      while (stepper1.currentPosition() != xFirst) {
        stepper1.setSpeed(-velX);
        stepper1.setAcceleration(-accX);
        stepper1.run();
      }

      
      Serial.print(F("Back motion: ")); 

      Serial.print(F("stepper1 Position: ")); 
      Serial.println(stepper1.currentPosition());
      Serial.print(F("stepper2 Position: ")); 
      Serial.println(stepper2.currentPosition()); 
      Serial.print(F("stepper3 Position: ")); 
      Serial.println(stepper3.currentPosition());

      Serial.print(F("DeltaX ")); 
      Serial.println(dxBack);
      Serial.print(F("DeltaY ")); 
      Serial.println(dyBack); 

      Serial.print(F("VelX ")); 
      Serial.println(velX);
      Serial.print(F("VelY ")); 
      Serial.println(velY); 

      delay(2000);

      while (stepper3.currentPosition() != 0) {
        stepper3.setSpeed(-2000);
        stepper3.run();
      }

      delay(2000);


      

      float dxZero = xFirst;
      float dyZero = yFirst;

      //float* motionPara = new float[4];
      calculateMotionPara1(motionPara, dxZero, dyZero, tAccSublinearInter2);
      velX = motionPara[0];
      accX = motionPara[1];
      velY = motionPara[2];
      accY = motionPara[3];

      delete[] motionPara;

      while (stepper1.currentPosition() != 0 && stepper2.currentPosition() != 0) {
        stepper1.setSpeed(-velX);
        stepper1.setAcceleration(-accX);
        stepper1.run();
        stepper2.setSpeed(-velY);
        stepper2.setAcceleration(-accY);
        stepper2.run();
      }

      Serial.print(F("Back zero motion: ")); 

      Serial.print(F("stepper1 Position: ")); 
      Serial.println(stepper1.currentPosition());
      Serial.print(F("stepper2 Position: ")); 
      Serial.println(stepper2.currentPosition()); 
      Serial.print(F("stepper3 Position: ")); 
      Serial.println(stepper3.currentPosition());

      Serial.print(F("DeltaX ")); 
      Serial.println(dxBack);
      Serial.print(F("DeltaY ")); 
      Serial.println(dyBack); 

      Serial.print(F("VelX ")); 
      Serial.println(velX);
      Serial.print(F("VelY ")); 
      Serial.println(velY); 

      

      

}



void calculateMotionPara1(float *motionPara, float dxIncrement, float dyIncrement, float tAcc){
  float tMoveX, tMoveY;
  
  if(dxIncrement < dyIncrement){
        motionPara[2] = 2000;  //VelY
        motionPara[3] = 2000;  //AccY
        tMoveY = dyIncrement/motionPara[2] - tAcc;
        tMoveX = tMoveY;
        motionPara[0] = dxIncrement/(tMoveX + tAcc);  //VelX
        motionPara[1] = motionPara[0]/tAcc;           //AccX
      
      }else if(dxIncrement > dyIncrement){
        motionPara[0] = 2000;
        motionPara[1] = 2000;
        tMoveX = dxIncrement/motionPara[0] - tAcc;
        tMoveY = tMoveX;
        motionPara[2] = dyIncrement/(tMoveY + tAcc);
        motionPara[3] = motionPara[2]/tAcc;
      }else{
        motionPara[0] = 2000; motionPara[1] = 2000;
        motionPara[2] = 2000; motionPara[3] = 2000;
      }
}
