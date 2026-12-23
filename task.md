The following are topics I want to cover in this review / studying session (note: I got these from online and it's likely not all these will mater. The interview is for a control / planning engineer from the software direction)

The goal is to generate a self-contained script that the student (I) can 1) look at the code to gain high level understanding of what's happening and 2) run to see things in action 

1. Spatial Representation & Kinematics
    • Coordinate Transformations: Representing position and orientation in 2D and 3D using rotation matrices, Euler angles, quaternions, and homogeneous transformation matrices (SE(2) and SE(3)). (I remember learning this)
    • Forward Kinematics: Calculating where a robot's end-effector (hand or tool) is in space given its joint angles, often using Denavit-Hartenberg (DH) parameters or product of exponentials. (I remember learning this)
    • Inverse Kinematics (IK): Determining the joint angles required to reach a specific target position and orientation, covering both analytical solutions and numerical methods (like Jacobian-based solvers). (I remember learning this)
    • Differential Kinematics & Jacobians: Mapping joint velocities to end-effector linear and angular velocities, and identifying singularities (configurations where the robot loses degrees of freedom). (I remember taking classes in these but no detail at all)

2. Robot Dynamics
    • Equations of Motion: Modeling how forces and torques cause acceleration using the Euler-Lagrange or Newton-Euler formulations. (no idea what this is either)
    • Mobile Robot Models: Understanding non-holonomic constraints (like a car that cannot move sideways) using kinematic bicycle or unicycle models. (no idea what this is either)

3. Low-Level Feedback Control
    • PID Control: Implementing Proportional-Integral-Derivative controllers to drive joint angles or wheel velocities to a desired setpoint. (sort of remember this; is there something about relation between having each gain to high and behavior? or something about frequency and amplitude of oscillation to the gains or something? )
    • Trajectory Tracking: Using feedforward control alongside feedback (such as computed torque control) to follow a moving target smoothly. (no idea what this is)
    • State-Space & Optimal Control Basics: Introducing linear quadratic regulators (LQR) for stabilizing systems like inverted pendulums or quadrotors. (no idea what this is)

4. Motion & Path Planning
    • Configuration Space (C-space): Translating physical obstacles into the robot's joint or state space so the robot can be treated as a single point. (this is where we use the Minkowski sum?)
    • Graph-Based Search: Finding shortest paths on discretized grids or graphs using Dijkstra’s algorithm and \(A^{*}\) (A-star). (graph algorithms are familiar for CS background but I don't remember exactly how we use them in robotics context)
    • Sampling-Based Planning: Navigating high-dimensional spaces (like 6-DOF robot arms) using Rapidly-exploring Random Trees (RRT, RRT*) and Probabilistic Roadmaps (PRM). (vague impression of how these work from the class.)
    • Potential Fields & Reactive Avoidance: Using artificial attractive and repulsive forces to steer toward goals while avoiding obstacles in real time. (nope no idea what this is either )

5. Trajectory Generation
    • Path Smoothing: Converting jagged waypoint paths into smooth, continuous curves using cubic splines, quintic polynomials, or Bézier curves. (no idea what this is)
    • Time Parameterization: Assigning velocity and acceleration profiles (like trapezoidal velocity profiles) so the robot respects its motor limits. (no idea what this is)
