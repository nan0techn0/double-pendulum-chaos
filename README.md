# Double Pendulum Chaos

Two double pendulums start from rest with the same lower-arm angle and a difference of just 0.001 radians (about 0.057 degrees) in their upper-arm angles. Watch their paths diverge and see how the distance between their lower masses changes over time.

## Run in VS Code on Windows

Open this folder in VS Code and run these commands in the integrated terminal with Python 3 installed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe double_pendulum.py
```

The script opens two Matplotlib windows on a desktop with a graphical backend. One overlays the pendulums and draws trails for their lower masses. The other plots the distance between those masses over the full 30-second simulation.

## How it works

Each pendulum has two 1 kg point masses on 1 m rigid, massless rods. The model uses gravity of 9.81 m/s² and omits friction and air resistance. Angles are measured from the downward vertical.

NumPy solves the coupled equations for the angular accelerations. SciPy integrates the motion with the DOP853 solver and samples the result every 0.02 seconds. Matplotlib uses the resulting Cartesian coordinates to draw the animation and separation plot.

Change the offset added to `initial_b[0]` in `double_pendulum.py` and rerun to explore sensitivity to initial conditions. For an MP4, install FFmpeg, make it available on your PATH, and uncomment the `ani.save(...)` line.
