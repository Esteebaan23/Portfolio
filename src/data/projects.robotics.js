import robotYoloImg from "../assets/robot-yolo.png"; 
import armImg from "../assets/Ensamble_Brazo.png"; 
import correcaminos from "../assets/correcaminos.jpeg"; 
import seguidor from "../assets/seguidor.png"; 
import legoRobotImg from "../assets/lego-robot.png";
import ping_pong from "../assets/ping_pong.JPG";
import cnc from "../assets/CNC.png";
const ROBOTICS_PROJECTS = [
  {
    title: "Autonomous Mobile Robot with Vision-Based Safety (YOLOv5)",
    meta: "Arduino, Raspberry Pi 4, embedded control, CV integration",
    image: robotYoloImg,
    alt: "YOLOv5 robot preview",
    bullets: [
      "Built an autonomous mobile robot integrating mechanical, electronic, and software components for real-world navigation tasks.",
      "Implemented embedded control and communication pipelines using Arduino and Raspberry Pi 4 to support autonomous operation and system coordination.",
      "Developed a YOLOv5-based vision module to detect restricted-area signs and prevent unauthorized crossings, achieving high-confidence detections in testing."
    ],
    links: [
    
      { label: "YouTube Demo", href: "https://www.youtube.com/watch?v=JE850tpixUE" },
      { label: "IEEE Publication", href: "https://ieeexplore.ieee.org/document/10405395" },
    ],
  },
  {
    title: "3DOF Pneumatic Robotic Arm (Remote Control)",
    meta: "Pneumatics, mechatronics integration, remote actuation",
    image: armImg,
    alt: "3DOF pneumatic arm preview",
    bullets: [
      "Designed and assembled a 3DOF pneumatic robotic arm for object manipulation experiments.",
      "Integrated remote-control actuation and safety constraints for controlled motion and repeatable demonstrations.",
      "Validated pick-and-place style movements with stable response under pneumatic variability."
    ],
    links: [
      { label: "Demo", href: "https://drive.google.com/file/d/1mFvxiLtvQBqPpHgAmyEeQpwFE3kc33B0/view?usp=sharing"}
    ],
  },

  {
  title: "Animatronic RoadRunner",
  meta: "Mechatronics design, 3D printing, embedded control, Robotics",
  image: correcaminos,
  alt: "Animatronic RoadRunner robot preview",
  bullets: [
    "Designed and fabricated a custom animatronic robot using 3D-printed structural components and a mechatronic actuation system.",
    "Implemented embedded control logic to synchronize locomotion with dynamic LED eye activation during movement.",
    "Integrated a rear proximity sensor to detect obstacles and trigger adaptive behavior, including characteristic RoadRunner sound effects."
  ],
  links: [
    { 
      label: "Demo", 
      href: "https://drive.google.com/file/d/1t7BcBDLSeZAXKizEwEwvnbP3v93noS8g/view?usp=sharing"
    }
  ],
},
  {
    title: "Three-Axis CNC Mill for PCB Manufacturing",
    meta: "Arduino, G-code, stepper motors, PCB milling",
    image: cnc,
    bullets: [
      "Designed and built a three-axis mill to engrave circuit patterns on printed circuit boards.",
      "Used an Arduino to interpret G-code and coordinate the X, Y, and Z stepper motors.",
      "Built the frame from MDF and 3D-printed parts, using guide rails, bearings, and lead screws for linear travel.",
      "Calibrated the axes and verified the machine by engraving consistent circuit patterns."
    ],
    links: [{ label: "Demo", href: "https://lnkd.in/p/eynYG8c2" }],
  },
  {
    title: "Programmable Table Tennis Ball Launcher",
    meta: "SolidWorks, mechanism design, RF control, CAD simulation",
    image: ping_pong,
    bullets: [
      "Designed a rotating base for side-to-side shots and a worm gear to adjust the launch angle.",
      "Paired a crank-slider ball feeder with a brushless motor and friction wheel for propulsion.",
      "Designed a handheld RF controller for adjusting speed, angle, and shot frequency, and validated the mechanical design in SolidWorks simulation."
    ],
    links: [{ label: "Demo", href: "https://lnkd.in/p/e2QzHXtc" }],
  },
  {
    title: "Line-Following Robot",
    meta: "Mobile robotics, line tracking, steering control",
    image: seguidor,
    bullets: [
      "Built a mobile robot that uses a marked line as its navigation reference.",
      "Demonstrated how the robot adjusts its heading to follow the course."
    ],
    links: [{ label: "Demo", href: "https://drive.google.com/file/d/1gYHVQdas5CebJsELUcegQLyIKs30Q6-O/view?usp=sharing" }],
  },
  {
    title: "LEGO Mobile Robot",
    meta: "LEGO robotics, wheeled platform, mechanical assembly",
    image: legoRobotImg,
    alt: "Turquoise and white LEGO robot with a humanoid upper body on a four-wheel base",
    bullets: [
      "Assembled a four-wheel LEGO base to support an upright humanoid figure.",
      "Used beams, plates, and pin joints to shape the torso and arms, with a two-eye face above the shoulders."
    ],
    links: [{ label: "Demo", href: "https://drive.google.com/file/d/1UISQ1907g6I2C5AqaS3MD2BSZ-iLNI7y/view?usp=sharing" }],
  },
];

export default ROBOTICS_PROJECTS;
