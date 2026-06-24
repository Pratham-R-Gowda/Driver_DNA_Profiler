# 🧬 F1 Driver DNA Profiler: Unsupervised Machine Learning

## 👋 The Hook: Is it the Car or the Driver?

If you watch Formula 1, you have probably had this debate: _Does Max Verstappen actually drive differently than Lewis Hamilton, or is the Red Bull just built differently?_

Most Data Science projects in sports stop at predicting _who_ will win. I wanted to build a mathematical engine that explains _how_ they drive.

This project uses **Unsupervised Machine Learning** to look completely past raw lap times. By extracting high-frequency micro-telemetry (throttle application, braking pressure, coasting, and cornering speeds) from Qualifying sessions, this pipeline mathematically clusters the F1 grid into distinct "Tribes" of driving styles.

There are no labels here. I didn't tell the algorithm who is aggressive and who is smooth—I just fed it the physics, and let the math discover the patterns itself.

## 🧠 The Engineering Philosophy

To build this, I couldn't just feed millions of raw telemetry rows into a clustering algorithm. I had to engineer specific "DNA" features that represent a driver's behavioral signature over a single lap:

1. **Throttle Aggression:** What percentage of the lap is spent completely flat-out at 100% throttle?
2. **Braking Intensity:** What percentage of the lap is spent actively smashing the brake pedal?
3. **Coasting %:** The "lift and coast" phase. How much time does the driver spend with _neither_ pedal engaged?
4. **Momentum Carried (Speed):** The average speed through the slowest 15% of the lap (the apex of the corners).

Using **K-Means Clustering**, the grid is grouped into 3 distinct styles based on these features. Because human eyes can't read a 4-Dimensional graph, I used **PCA (Principal Component Analysis)** to compress the 4D math down into a 2D scatter plot, preserving the variance while making the relationships visible.

## 🏎️ The Discovered "DNA" Tribes (And Why They Are Named That Way)

When we map the clustered data onto Radar Charts, three distinct driving styles emerge from the math. Here is the intuition behind what the algorithm found:

### 1. 🏎️ The "Point-and-Squirt" Aggressors (Cluster 0)

- **The Math:** Massive spikes in _Braking Intensity_ and _Throttle Aggression_. Near-zero _Coasting_.
- **Why the name?** In motorsport engineering, "point-and-squirt" means driving a corner in a "V-shape". These drivers brake incredibly late (heavy intensity), rotate the car sharply at the apex (pointing it), and immediately smash the gas pedal (squirting the throttle) to rocket down the next straight. They rely on the car's mechanical grip rather than aerodynamics.
- **The Usual Suspects:** Max Verstappen, Fernando Alonso.

### 2. 🌊 The "Smooth Operators" (Cluster 1)

- **The Math:** Huge spikes in _Coasting %_ and _Minimum Cornering Speed_. Low braking intensity.
- **Why the name?** Aside from the famous Carlos Sainz radio meme, these drivers drive in a smooth "U-shape". Instead of violent, late braking, they lift off the throttle early, let the car naturally roll (coast) into the corner, and carry massive momentum through the apex. They rarely fight the steering wheel, relying heavily on the car's aerodynamic downforce.
- **The Usual Suspects:** Carlos Sainz, Lando Norris, Jenson Button (historically).

### 3. ⚖️ The "Adaptables" (Cluster 2)

- **The Math:** Sits perfectly balanced right in the middle of the radar web. No extreme spikes in any direction.
- **Why the name?** The math shows that these drivers do not force a single driving style onto the car. They don't over-rely on late braking, nor do they exclusively coast. They dynamically adapt their pedal inputs based on exactly what that specific corner requires. It is the hardest style to master, requiring immense feeling of the car's balance.
- **The Usual Suspects:** Lewis Hamilton, Charles Leclerc.

## 🛠️ The Tech Stack

- **Data Engineering:** `FastF1`, `Pandas`, `NumPy`
- **Machine Learning:** `Scikit-Learn` (K-Means Clustering, PCA Dimensionality Reduction, StandardScaler)
- **Visualization/UI:** `Matplotlib`, `Seaborn`, `Streamlit`

## 🚀 Run it yourself!

Want to see how the drivers change their style from Monaco (tight and slow) to Monza (the temple of speed)? Run this interactive dashboard locally on your machine.

**1. Clone this repository:**

```bash
git clone https://github.com/Pratham-R-Gowda/Driver_DNA_Profiler.git
cd driver-dna-profiler
```
